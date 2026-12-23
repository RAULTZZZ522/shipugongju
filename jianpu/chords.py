"""Choose one guitar accompaniment chord for each measure."""

from __future__ import annotations

import logging
from collections.abc import Callable
from math import ceil, floor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage, signal

from .notation import MAJOR_NAMES, MINOR_NAMES, measure_spans
from .pipeline import SAMPLE_RATE, TranscriptionError
from .rhythm import Rhythm, anchored_time
from .stems import saved_excerpt_bounds


CHORD_STEP = SAMPLE_RATE // 20
CHORD_ALGORITHM_VERSION = "guitar-bars-v4"
RATE = SAMPLE_RATE // 2
HOP = 512
KINDS = ("", "m", "7", "m7", "maj7", "sus4", "sus2")
INTERVALS = ((0, 4, 7), (0, 3, 7), (0, 4, 7, 10), (0, 3, 7, 10), (0, 4, 7, 11), (0, 5, 7), (0, 2, 7))
PITCHES = tuple(tuple((root + interval) % 12 for interval in intervals)
                for root in range(12) for intervals in INTERVALS)
NAMES = tuple((MINOR_NAMES if kind in ("m", "m7") else MAJOR_NAMES)[root] + kind
              for root in range(12) for kind in KINDS)
TRIADS = np.array([pitches[:3] for pitches in PITCHES])
KINDS_BY_CHORD = np.tile(KINDS, 12)
SEVENTHS = (TRIADS[:, 0] + np.where(KINDS_BY_CHORD == "maj7", 11, 10)) % 12
IS_SEVENTH = np.isin(KINDS_BY_CHORD, ("7", "m7", "maj7"))
IS_SUSPENDED = np.isin(KINDS_BY_CHORD, ("sus4", "sus2"))
MASKS = np.array([[pitch in chord for pitch in range(12)] for chord in PITCHES], dtype=float)
LOGGER = logging.getLogger(__name__)


class ChordError(ValueError):
    """The accompaniment could not be analyzed."""


class ChordProfiles(NamedTuple):
    chroma: np.ndarray
    bass: np.ndarray
    other_tonal_rms: np.ndarray
    bass_tonal_rms: np.ndarray
    interference_rms: np.ndarray


def chord_edges(first: int, last: int) -> np.ndarray:
    inner = np.arange((first // CHORD_STEP + 1) * CHORD_STEP, last, CHORD_STEP)
    return np.r_[first, inner, last]


def normalize(profiles: np.ndarray) -> np.ndarray:
    return profiles / np.maximum(profiles.sum(axis=1, keepdims=True), 1e-8)


def stem_rms(stem: np.ndarray, edges: np.ndarray) -> np.ndarray:
    first, last = edges[0], edges[-1]
    power = (stem[first:last] ** 2).mean(axis=1)
    return np.sqrt(np.add.reduceat(power, edges[:-1] - first) / np.diff(edges))


def suppress_vocal_bleed(wave: np.ndarray, voice: np.ndarray, centers: np.ndarray):
    """Attenuate bins that are both voice-dominated and coherent with the vocal stem."""
    _, _, music = signal.stft(wave, nperseg=1024, noverlap=768)
    _, _, vocal = signal.stft(voice, nperseg=1024, noverlap=768)

    def local_mean(values):
        return ndimage.uniform_filter1d(values, 21, axis=-1, mode="nearest")

    energy = local_mean(np.abs(music) ** 2).clip(0)
    voice_energy = local_mean(np.abs(vocal) ** 2).clip(0)
    cross = local_mean(music * vocal.conj())
    coherence = (np.abs(cross) ** 2 / np.maximum(energy * voice_energy, 1e-20)).clip(0, 1)
    dominance = ((voice_energy / np.maximum(energy, 1e-12) - 2) / 8).clip(0, 1)
    gain = 1 - 0.98 * dominance * ((coherence - 0.45) / 0.50).clip(0, 1)
    clean = music * gain
    _, restored = signal.istft(clean, nperseg=1024, noverlap=768)
    keep = np.sqrt((energy * gain ** 2).sum(axis=0) / np.maximum(energy.sum(axis=0), 1e-12))
    return restored[:len(wave)], np.interp(centers / (2 * 256), np.arange(len(keep)), keep)


def spectral_octaves(stem: np.ndarray, centers: np.ndarray, octaves: int, *, vocals: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    wave = stem.mean(axis=1)
    powers = np.mean(stem ** 2, axis=0)
    channel = None
    if np.mean(wave ** 2) < 0.12 * powers.max():
        channel = powers.argmax()
        wave = stem[:, channel]
    if np.max(np.abs(wave)) < 1e-5:
        return np.zeros((octaves, 12, len(centers))), np.zeros(len(centers))

    # Work on the cleaned instrument stem at half rate.
    wave = signal.resample_poly(wave, 1, 2)
    wave = np.pad(wave, (0, max(0, 2 * RATE - len(wave))))
    retained = 1.0
    if vocals is not None and np.max(np.abs(vocals)) > 1e-4:
        voice = vocals.mean(axis=1) if channel is None else vocals[:, channel]
        voice = signal.resample_poly(voice, 1, 2)
        wave, retained = suppress_vocal_bleed(wave, np.pad(voice, (0, len(wave) - len(voice))), centers)
    resolved, tonal_fraction = resolved_strings(wave, centers, octaves)
    # Constant-Q bands retain quieter, overlapping strings that can be absent from the resolved peak set.
    bands = np.abs(librosa.cqt(wave, sr=RATE, hop_length=HOP, fmin=librosa.midi_to_hz(24),
                               n_bins=36 * octaves, bins_per_octave=36, tuning=0.0, filter_scale=0.8))
    sustained, _ = librosa.decompose.hpss(bands, kernel_size=(11, 9), margin=1.4)
    band_peaks = ndimage.maximum_filter1d(sustained, 3, axis=0, mode="nearest")[::3]
    band_notes = ndimage.uniform_filter1d(band_peaks, 3, axis=-1, mode="nearest").clip(0)
    frames = np.minimum(np.rint(centers / (2 * HOP)).astype(int), band_notes.shape[-1] - 1)
    band_notes = band_notes[:, frames]
    # A loud string spills into adjacent constant-Q bins, especially in the low register.
    padded = np.pad(band_notes, ((1, 1), (0, 0)))
    neighbors = np.maximum(padded[:-2], padded[2:])
    band_notes = np.maximum(0, band_notes - 0.55 * neighbors)
    notes = (band_notes / np.maximum(band_notes.sum(axis=0), 1e-8)
             + resolved / np.maximum(resolved.sum(axis=0), 1e-8))
    return notes.reshape(octaves, 12, -1), tonal_fraction * retained


def resolved_strings(wave: np.ndarray, centers: np.ndarray, octaves: int) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    fft = 8192
    spectrum = np.abs(librosa.stft(wave, n_fft=fft, win_length=4096 if octaves > 3 else fft, hop_length=HOP))
    limit = min(len(spectrum), ceil(fft * librosa.midi_to_hz(24 + 12 * octaves) / RATE) + 2)
    spectrum = spectrum[:limit]
    harmonic, _ = librosa.decompose.hpss(spectrum, kernel_size=(7, 13), margin=1.2)
    frames = np.minimum(np.rint(centers / (2 * HOP)).astype(int), spectrum.shape[-1] - 1)
    frame_peak = harmonic.max(axis=0)
    bins, columns = np.nonzero((harmonic[1:-1] > harmonic[:-2]) & (harmonic[1:-1] >= harmonic[2:])
                               & (harmonic[1:-1] > 0.033 * frame_peak))
    bins += 1
    # Locate individual string peaks between FFT bins so neighboring semitones do not inherit the same energy.
    a, b, c = np.log(np.maximum(harmonic[bins[None, :] + np.array([[-1], [0], [1]]), columns], 1e-12))
    shift = (0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6)).clip(-0.5, 0.5)
    pitch = librosa.hz_to_midi((bins + shift) * RATE / fft)
    strength = harmonic[bins, columns]
    stable = (pitch >= 40) & (strength > 0.15 * frame_peak[columns])
    circular = np.sum(strength[stable] * np.exp(2j * np.pi * pitch[stable]))
    tuning = np.angle(circular) / (2 * np.pi) if abs(circular) > 0.35 * strength[stable].sum() else 0.0
    notes = np.rint(pitch - tuning).astype(int) - 24
    usable = (notes >= 0) & (notes < octaves * 12)
    salience = np.zeros((12 * octaves, harmonic.shape[1]), dtype=np.float32)
    np.maximum.at(salience, (notes[usable], columns[usable]), strength[usable])
    salience[19:] = np.maximum(salience[19:] - 0.22 * salience[:-19], 0.3 * salience[19:])
    smoothed = ndimage.uniform_filter1d(salience, 3, axis=-1, mode="nearest").clip(0) ** 0.8
    tonal_power = (harmonic ** 2).sum(axis=0)
    total_power = (spectrum ** 2).sum(axis=0)
    fraction = tonal_power / np.maximum(total_power, 1e-12)
    tonal_fraction = np.sqrt(ndimage.uniform_filter1d(fraction, 5, mode="nearest")[frames].clip(0, 1))
    return smoothed[:, frames], tonal_fraction


def accompaniment_profiles(
    vocals: np.ndarray, bass: np.ndarray, other: np.ndarray, drums: np.ndarray,
    first: int, last: int,
) -> ChordProfiles:
    edges = chord_edges(first, last)
    centers = (edges[:-1] + edges[1:]) / 2
    instruments, other_fraction = spectral_octaves(other, centers, 6, vocals=vocals)
    low_end, bass_fraction = spectral_octaves(bass, centers, 3)
    chroma = normalize(np.einsum("o,opt->tp", (0.26, 0.85, 1.0, 0.9, 0.6, 0.3), instruments))
    bass_weights = (1.0, 0.72, 0.16)
    bass_profile = normalize(np.einsum("o,opt->tp", bass_weights, low_end))
    # A guitar voicing can have a louder fifth than root. Use the lowest clearly sounding string.
    notes = instruments.reshape(72, -1)
    register = notes[14:38]
    sounding = register > 0.19 * instruments.max(axis=(0, 1))
    sounding &= (register >= notes[13:37]) & (register >= notes[15:39])
    lowest = np.argmax(sounding, axis=0) + 14
    low_register = normalize(np.einsum("o,opt->tp", bass_weights, instruments[:3]))
    instrument_low = (0.5 * np.eye(12)[lowest % 12] * sounding.any(axis=0)[:, None] + 0.5 * low_register)
    other_rms = stem_rms(other, edges) * other_fraction
    bass_rms = stem_rms(bass, edges) * bass_fraction
    bass_weight = np.minimum(1.0, bass_rms / np.maximum(0.0004, 0.25 * other_rms))[:, None]
    low = bass_weight * bass_profile + 0.62 * (1 - bass_weight) * instrument_low
    # A loud vocal or drum stem can also leave a nearly inaudible tonal residue.
    vocal_rms = stem_rms(vocals, edges)
    interference = np.maximum(vocal_rms, stem_rms(drums, edges))
    return ChordProfiles(chroma.astype("float32"), low.astype("float32"), other_rms, bass_rms, interference)


def audio_fit(chroma: np.ndarray, bass: np.ndarray) -> np.ndarray:
    root, color, fifth = TRIADS.T
    # The third (or suspended note) distinguishes shapes sharing the same bass and fifth.
    tones = np.maximum(chroma, 0.20 * bass)
    support = np.minimum(tones[:, TRIADS] / 0.14, 1.0).mean(axis=2)
    score = (1.55 * (chroma[:, root] + chroma[:, color] + chroma[:, fifth]) + 0.32 * support
             + 0.32 * bass[:, root] + 0.045 * (bass[:, root] + bass[:, color] + bass[:, fifth]))
    # Only reward an extension above the local noise floor, with independent evidence for the third.
    floor = np.median(chroma, axis=1, keepdims=True)
    adjacent = np.maximum(chroma[:, (SEVENTHS - 1) % 12], chroma[:, (SEVENTHS + 1) % 12])
    seventh = chroma[:, SEVENTHS] - 0.33 * floor
    score += IS_SEVENTH * (1.55 * seventh - 0.083 - 0.22 * adjacent - 0.60 * np.maximum(0, 0.07 - chroma[:, color]))
    third = np.maximum(chroma[:, (root + 3) % 12], chroma[:, (root + 4) % 12])
    score -= IS_SUSPENDED * (0.19 + 0.55 * third)
    # Extensions can distinguish voicings of the same root. Cap their influence on the root itself.
    by_root = score.reshape(-1, 12, len(KINDS))
    basic = by_root[:, :, :3].max(axis=2, keepdims=True)
    by_root -= 0.85 * (by_root.max(axis=2, keepdims=True) - basic)
    return score


class BarGrid(NamedTuple):
    measures: list[dict]
    time_at_tick: Callable[[int], float]

    @classmethod
    def from_score(cls, score: dict) -> BarGrid:
        grid, meter = score["grid"], score["meter"]
        pulse = grid.get("pulse_ticks", grid["ticks_per_quarter"] * (3 if meter["denominator"] == 8 else 2) // 2)

        def time_at_tick(tick: int) -> float:
            if len(grid.get("beat_times_s", ())) >= 2:
                return anchored_time(tick, grid["beat_times_s"], grid["first_beat_tick"], pulse)
            return meter["downbeat_origin_s"] + tick * grid["seconds_per_tick"]

        return cls(score["measures"], time_at_tick)

    @classmethod
    def from_rhythm(cls, rhythm: Rhythm, duration: float) -> BarGrid:
        first = floor(rhythm.tick_position(0) + 1e-6)
        last = max(first + 1, ceil(rhythm.tick_position(duration) - 1e-6))
        return cls(measure_spans(rhythm, first, last, duration), rhythm.time_at_tick)


def measure_chord(measure: dict) -> str:
    """Read a bar label, retaining the longer chord when opening an old two-chord bar."""
    chords = measure["chords"]
    split = measure.get("chord_change_tick")
    if len(chords) == 2 and split is not None and "start_tick" in measure and "end_tick" in measure:
        start, end = measure["start_tick"], measure["end_tick"]
        if start < split < end and split - start < end - split:
            return chords[1]
    return chords[0]


def replace_chord(chart: dict, number: int, symbol: str) -> dict:
    """Change just the harmony, keeping printed bars and recorded times intact."""
    if not isinstance(symbol, str) or symbol not in NAMES:
        raise ChordError("请从列表中选择一个和弦。")
    bars = chart["measures"].copy()
    if type(number) is not int or not 1 <= number <= len(bars) or bars[number - 1]["number"] != number:
        raise ChordError("找不到这个小节，请重新打开谱面。")
    index = number - 1
    bar = bars[index]
    current = measure_chord(bar)
    if current == symbol:
        return chart
    updated = {**bar, "chords": [symbol]}
    original = updated.pop("detected_chord", current)
    if symbol != original:
        updated["detected_chord"] = original
    bars[index] = updated
    result = {**chart, "measures": bars}
    if "strums" in chart:
        spans = chart["strums"].copy()
        if len(spans) != len(bars) or spans[index][0] != current:
            raise ChordError("小节与伴奏不一致，请重新打开练习。")
        spans[index] = [symbol, *spans[index][1:]]
        result["strums"] = spans
    return result


def measure_strums(measure: dict, frame_at_tick: Callable[[int], int]) -> list[tuple[str, int, int]]:
    """Use the same chord for the entire (possibly partial) measure."""
    left, right = (frame_at_tick(measure[key]) for key in ("start_tick", "end_tick"))
    return [(measure_chord(measure), left, right)] if right > left else []


def chart_with_strums(chart: dict, grid: BarGrid, frames: int) -> dict:
    def frame_at_tick(tick: int) -> int:
        return max(0, min(frames, round(grid.time_at_tick(tick) * SAMPLE_RATE)))

    entries = chart["measures"]
    if len(entries) == len(grid.measures):
        spans = [span for bar, entry in zip(grid.measures, entries, strict=True)
                 for span in measure_strums({**bar, **entry}, frame_at_tick)]
        return {**chart, "strums": spans}
    # Old chord-only records have no bar boundaries. Keep their labels if the excerpt's new beat map differs.
    spans = []
    for index, entry in enumerate(entries):
        left, right = (round(i * frames / len(entries)) for i in (index, index + 1))
        spans.extend(measure_strums({"start_tick": left, "end_tick": right, "chords": entry["chords"]}, int))
    return {**chart, "strums": spans, "estimated_bar_timing": True}


def saved_bar_chart(chart: dict, frames: int) -> dict:
    """Recover one chord per bar from saved labels when the source cannot be analyzed."""
    measures = chart["measures"]
    old_spans = chart.get("strums") or []
    labels = [symbol for bar in measures for symbol in bar["chords"]]
    timed = bool(old_spans) and [span[0] for span in old_spans] == labels
    symbols, strums = [], []
    offset = 0
    for index, bar in enumerate(measures):
        if timed:
            group = old_spans[offset:offset + len(bar["chords"])]
            offset += len(group)
            symbol = max(group, key=lambda span: span[2] - span[1])[0]
            left, right = group[0][1], group[-1][2]
        else:
            symbol = measure_chord(bar)
            left, right = (round(i * frames / len(measures)) for i in (index, index + 1))
        symbols.append(symbol)
        if right > left:
            strums.append((symbol, left, right))
    result = chord_chart(measures, symbols, chart.get("basis", "accompaniment"))
    if not timed or chart.get("estimated_bar_timing"):
        result["estimated_bar_timing"] = True
    return {**result, "strums": strums}


def melody_chords(score: dict) -> list[str]:
    """Supply a playable harmony when the entire excerpt lacks backing evidence."""
    key = score["key"]
    do = key["do_midi"] % 12
    prior = np.zeros(len(NAMES))
    for interval, kind in ((0, 0), (2, 1), (4, 1), (5, 0), (7, 0), (9, 1)):
        prior[((do + interval) % 12) * len(KINDS) + kind] = 0.18
    tonic = do * len(KINDS) if key["mode"] == "major" else ((do + 9) % 12) * len(KINDS) + 1
    prior[tonic] += 0.10
    notes = [event for event in score["events"] if event["kind"] == "note"]
    previous = int(prior.argmax())
    result = []
    note_index = 0
    for bar in score["measures"]:
        start, end = bar["start_tick"], bar["end_tick"]
        pitches = np.zeros(12)
        while note_index < len(notes):
            note = notes[note_index]
            left = note["start_tick"]
            right = left + note["duration_ticks"]
            if left >= end:
                break
            pitches[note["midi"] % 12] += max(0, min(end, right) - max(start, left))
            if right > end:
                break
            note_index += 1
        if pitches.sum():
            scores = MASKS @ (pitches / pitches.sum()) + prior - 0.28 * IS_SEVENTH
            scores[IS_SUSPENDED | np.isin(KINDS_BY_CHORD, ("m7", "maj7"))] = -np.inf
            scores[previous] += 0.06
            previous = int(scores.argmax())
        result.append(NAMES[previous])
    return result


def decode_measures(profiles: ChordProfiles, edges: np.ndarray, grid: BarGrid, score: dict | None) -> dict:
    chroma, bass, other_rms, bass_rms, interference = profiles
    # Integrate upper-instrument pitch classes and supporting bass over actual beat durations.
    # Quiet guitar under a loud voice still contributes; isolated bass and vocal residue contribute little.
    weight = np.clip(other_rms / np.maximum(0.00035, 0.05 * interference), 0, 1)
    weight *= np.clip(other_rms / np.maximum(0.0001, 0.16 * bass_rms), 0, 1)
    weight[other_rms < 0.00012] = 0
    persistent = ndimage.median_filter(bass, size=(7, 1), mode="nearest")
    low = np.minimum(bass, persistent) + 0.24 * np.maximum(0, bass - persistent)
    density = np.column_stack((weight, weight[:, None] * chroma, weight[:, None] * low))
    cumulative = np.vstack((np.zeros(density.shape[1]), np.cumsum(density * np.diff(edges)[:, None], axis=0)))
    average = cumulative[-1, 1:] / max(cumulative[-1, 0], 1e-12)
    prior = 0.045 * audio_fit(average[None, :12], average[None, 12:])[0]
    # Only the observed part of a pickup or trailing bar contributes to its chord.
    boundaries = [edges[0], *(grid.time_at_tick(bar["start_tick"]) for bar in grid.measures[1:]), edges[-1]]
    times = np.clip(boundaries, edges[0], edges[-1])
    frames = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, len(density) - 1)
    integrals = cumulative[frames] + density[frames] * (times - edges[frames])[:, None]
    totals = np.diff(integrals, axis=0)
    mass = totals[:, 0]
    pitches = totals[:, 1:] / np.maximum(mass[:, None], 1e-12)
    upper, low = pitches[:, :12], pitches[:, 12:]
    second = np.partition(upper, -2, axis=1)[:, -2]
    concentration = (upper @ MASKS[~IS_SEVENTH].T).max(axis=1)
    supported = ((mass > np.maximum(1e-8, 0.14 * np.diff(times))) & (second >= 0.085) & (concentration >= 0.35))
    anchors = np.flatnonzero(supported)
    if not len(anchors):
        if score is None:
            raise ChordError("这段音频缺少可辨认的伴奏音高。")
        return chord_chart(grid.measures, melody_chords(score), "melody")

    # Short windows of about 450 ms distinguish sustained chord tones from a
    # passing note that happens to complete a different chord in the bar average.
    smooth = ndimage.uniform_filter1d(density, 9, axis=0, mode="nearest")
    local = smooth[:, 1:] / np.maximum(smooth[:, :1], 1e-9)
    ranks = audio_fit(upper, low) + prior
    for index in anchors:
        left, right = times[index:index + 2]
        first, last = frames[index:index + 2]
        part = slice(first, last + 1)
        durations = np.minimum(right, edges[first + 1:last + 2]) - np.maximum(left, edges[part])
        local_ranks = audio_fit(local[part, :12], local[part, 12:])
        votes = np.exp((local_ranks - local_ranks.max(axis=1, keepdims=True)) / 0.12)
        votes /= votes.sum(axis=1, keepdims=True)
        ranks[index] += 1.4 * ((durations * weight[part]) @ votes) / mass[index]
    winners = ranks.argmax(axis=1)
    for index in np.flatnonzero(~supported):
        pos = np.searchsorted(anchors, index)
        nearest = min(anchors[max(0, pos - 1):pos + 1], key=lambda other: abs(other - index))
        winners[index] = winners[nearest]
    return chord_chart(grid.measures, [NAMES[i] for i in winners], "accompaniment")


def chord_chart(measures: list[dict], symbols: list[str], basis: str) -> dict:
    entries = [{"number": bar["number"], "chords": [symbol]} for bar, symbol in zip(measures, symbols, strict=True)]
    return {"algorithm_version": CHORD_ALGORITHM_VERSION, "basis": basis, "measures": entries}


def score_harmony(score: dict, original: Path | None, analyze: Callable[[dict], dict] | None = None) -> dict:
    from .analysis import SongAnalysis

    try:
        if analyze is not None:
            return analyze(score)
        if original is not None:
            segment = score["segment"]
            frames, last = saved_excerpt_bounds(original, segment["start_s"], segment["end_s"])
            return SongAnalysis(original, frames).chords(0, last, score=score)
    except (TranscriptionError, ChordError):
        LOGGER.warning("伴奏音频不可用，按谱面配和弦。", exc_info=True)
    return chord_chart(score["measures"], melody_chords(score), "melody")


def with_harmony(score: dict, chart: dict) -> dict:
    measures = [{**{k: v for k, v in bar.items() if k != "chord_change_tick"}, **entry}
                for bar, entry in zip(score["measures"], chart["measures"], strict=True)]
    if "drum_plan" in chart:
        score = {**score, "drum_plan": chart["drum_plan"]}
    return {**score, "measures": measures, "chord_algorithm_version": chart["algorithm_version"],
            "chord_basis": chart["basis"]}
