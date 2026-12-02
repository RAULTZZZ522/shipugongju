"""Decode accompaniment harmony on the recording's time axis."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage, signal

from .notation import MAJOR_NAMES, MINOR_NAMES
from .pipeline import SAMPLE_RATE, TranscriptionError
from .rhythm import anchored_tick
from .stems import saved_excerpt_bounds


CHORD_STEP = SAMPLE_RATE // 20
CHORD_ALGORITHM_VERSION = "accompaniment-v2"
RATE = SAMPLE_RATE // 2
HOP = 512
KINDS = ("", "m", "7")
INTERVALS = ((0, 4, 7), (0, 3, 7), (0, 4, 7, 10))
PITCHES = tuple(tuple((root + interval) % 12 for interval in intervals)
                for root in range(12) for intervals in INTERVALS)
NAMES = tuple((MINOR_NAMES if kind == "m" else MAJOR_NAMES)[root] + kind
              for root in range(12) for kind in KINDS)
TRIADS = np.array([pitches[:3] for pitches in PITCHES])
SEVENTHS = (TRIADS[:, 0] + 10) % 12
IS_SEVENTH = np.array([len(pitches) == 4 for pitches in PITCHES])
MASKS = np.array([[pitch in chord for pitch in range(12)] for chord in PITCHES], dtype=float)
NO_CHORD = len(NAMES)
UNCLEAR = NO_CHORD + 1


class ChordError(ValueError):
    """The accompaniment could not be analyzed."""


class ChordProfiles(NamedTuple):
    chroma: np.ndarray
    bass: np.ndarray
    other_tonal_rms: np.ndarray
    bass_tonal_rms: np.ndarray
    interference_rms: np.ndarray
    vocal_rms: np.ndarray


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

    # Three bins per semitone keep nearby pitches distinct while allowing small tuning offsets.
    wave = signal.resample_poly(wave, 1, 2)
    wave = np.pad(wave, (0, max(0, 2 * RATE - len(wave))))
    retained = 1.0
    if vocals is not None and np.max(np.abs(vocals)) > 1e-4:
        voice = vocals.mean(axis=1) if channel is None else vocals[:, channel]
        voice = signal.resample_poly(voice, 1, 2)
        wave, retained = suppress_vocal_bleed(wave, np.pad(voice, (0, len(wave) - len(voice))), centers)
    spectrum = np.abs(librosa.cqt(
        wave, sr=RATE, hop_length=HOP, fmin=librosa.midi_to_hz(24), n_bins=36 * octaves,
        bins_per_octave=36, tuning=0.0, filter_scale=0.8,
    ))
    harmonic, _ = librosa.decompose.hpss(spectrum, kernel_size=(11, 9), margin=1.4)
    frames = np.minimum(np.rint(centers / (2 * HOP)).astype(int), spectrum.shape[-1] - 1)
    peaks = ndimage.maximum_filter1d(harmonic, 3, axis=0, mode="nearest")[::3]
    smoothed = ndimage.uniform_filter1d(peaks, 3, axis=-1, mode="nearest")
    tonal_power = (harmonic ** 2).sum(axis=0)
    total_power = (spectrum ** 2).sum(axis=0)
    fraction = tonal_power / np.maximum(total_power, 1e-12)
    tonal_fraction = np.sqrt(ndimage.uniform_filter1d(fraction, 5, mode="nearest")[frames].clip(0, 1))
    return smoothed[:, frames].reshape(octaves, 12, -1), tonal_fraction * retained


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
    instrument_low = normalize(np.einsum("o,opt->tp", bass_weights, instruments[:3]))
    other_rms = stem_rms(other, edges) * other_fraction
    bass_rms = stem_rms(bass, edges) * bass_fraction
    bass_weight = np.minimum(1.0, bass_rms / np.maximum(0.0004, 0.25 * other_rms))[:, None]
    low = bass_weight * bass_profile + 0.42 * (1 - bass_weight) * instrument_low
    # A loud vocal or drum stem can also leave a nearly inaudible tonal residue.
    vocal_rms = stem_rms(vocals, edges)
    interference = np.maximum(vocal_rms, stem_rms(drums, edges))
    return ChordProfiles(chroma.astype("float32"), low.astype("float32"), other_rms, bass_rms, interference, vocal_rms)


def audio_fit(chroma: np.ndarray, bass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tones = np.maximum(chroma, 0.20 * bass)
    support = np.minimum(tones[:, TRIADS] / 0.14, 1.0).mean(axis=2)
    coverage = chroma @ MASKS.T
    # A dominant seventh needs evidence for both the major third and the seventh.
    seventh_cost = IS_SEVENTH * (0.115 + np.maximum(0, 0.09 - chroma[:, SEVENTHS])
                                 + np.maximum(0, 0.09 - chroma[:, TRIADS[:, 1]]))
    ranks = (1.55 * coverage + 0.32 * support + 0.18 * bass[:, TRIADS[:, 0]]
             + 0.05 * (bass @ MASKS.T) - seventh_cost)
    return ranks, tones


def best_sequence(scores: np.ndarray, change_cost: np.ndarray) -> np.ndarray:
    choices = np.arange(scores.shape[1])
    changing = choices[:, None] != choices
    history = np.empty(scores.shape, dtype=np.int16)
    current = scores[0]
    for index in range(1, len(scores)):
        choices_at_frame = current[:, None] - change_cost[index] * changing
        previous = choices_at_frame.argmax(axis=0)
        current = scores[index] + choices_at_frame[previous, choices]
        history[index] = previous
    sequence = np.empty(len(scores), dtype=np.int16)
    sequence[-1] = current.argmax()
    for index in range(len(scores) - 1, 0, -1):
        sequence[index - 1] = history[index, sequence[index]]
    return sequence


def decode_chords(profiles: ChordProfiles, edges: np.ndarray) -> dict:
    chroma, bass, other_rms, bass_rms, interference, vocal_rms = profiles
    # Compare upper instruments on either side of a potential change, independently of the bass.
    width = 3
    padded = np.pad(chroma, ((width, width), (0, 0)), mode="edge")
    cumulative = np.vstack((np.zeros(12), np.cumsum(padded, axis=0, dtype=float)))
    at = np.arange(len(chroma)) + width
    contrast = np.abs(cumulative[at + width] - 2 * cumulative[at] + cumulative[at - width]).sum(axis=1) / width
    change = np.clip((contrast - 0.16) / 0.58, 0, 1)
    persistent = ndimage.median_filter(bass, size=(11, 1), mode="nearest")
    transient = np.maximum(0, bass - persistent)
    # Keep a fresh bass attack when upper harmony changes with it, even between beats.
    harmonic_attack = ndimage.maximum_filter1d(change, 5, mode="nearest")
    root = bass.argmax(axis=1)
    frames = np.arange(len(bass))
    root_strength = bass[frames, root]
    passing = (
        (root != persistent.argmax(axis=1))
        & (transient[frames, root] > np.maximum(0.025, 0.18 * root_strength))
        & (harmonic_attack < 0.5)
        & (bass_rms >= np.maximum(0.00025, 0.12 * other_rms))
    )
    passing = ndimage.binary_opening(passing, structure=np.ones(2, dtype=bool))
    bass = np.minimum(bass, persistent) + (0.16 + 0.84 * harmonic_attack[:, None]) * transient
    ranks, tones = audio_fit(chroma, bass)
    level = np.hypot(other_rms, bass_rms)
    second_pitch = np.partition(chroma, -2, axis=1)[:, -2]
    polyphonic = (second_pitch >= 0.105) & (other_rms >= 0.30 * level)
    triad_support = np.min(tones[:, TRIADS], axis=2).max(axis=1)
    quiet_harmony = polyphonic & (triad_support >= 0.085)
    audible = (level >= 0.00025) & ((level >= 0.09 * interference)
                                   | (quiet_harmony & (level >= 0.022 * interference)))
    supported = audible & polyphonic

    change_cost = 1.0 - 0.72 * change
    scores = ranks - ranks.max(axis=1, keepdims=True)
    scores -= np.where(supported, 0.0, np.where(audible, 0.49, 1.07))[:, None]
    silence = np.where(audible, -0.92, 0.13)
    unclear = np.where(audible & ~polyphonic, 0.12, -0.65)
    scores = np.column_stack((scores, silence, unclear))
    weights = np.diff(edges)
    # Emissions integrate duration in units of 100 ms, including clipped end frames.
    sequence = best_sequence(scores * (weights / 0.1)[:, None], change_cost)

    changes = np.r_[0, np.flatnonzero(sequence[1:] != sequence[:-1]) + 1, len(sequence)]
    segments = []
    for first, last in zip(changes[:-1], changes[1:]):
        state = sequence[first]
        section = slice(first, last)
        local_weights = weights[section]
        alternatives = []
        if state == NO_CHORD:
            symbol, status = "N.C.", "none"
        elif state == UNCLEAR:
            symbol, status = None, "uncertain"
        else:
            symbol = NAMES[state]
            support = np.average(ranks[section], axis=0, weights=local_weights)
            notes = np.average(tones[section], axis=0, weights=local_weights)
            choices = [index for index in np.argsort(-support) if index != state]
            uncertain = (support[state] - support[choices[0]] < 0.09
                         or min(notes[list(PITCHES[state])]) < 0.06
                         or np.average(supported[section], weights=local_weights) < 0.60)
            status = "uncertain" if uncertain else "estimated"
            if uncertain:
                alternatives = [NAMES[index] for index in choices[:2]
                                if support[index] >= max(support[choices[0]] - 0.10, support[state] - 0.19)]
        cues = []
        if np.any(passing[section]):
            cues.append("贝斯短暂换音")
        if np.average(vocal_rms[section] > 3 * np.maximum(level[section], 0.00025), weights=local_weights) >= 0.4:
            cues.append("主唱较响")
        segments.append({
            "symbol": symbol, "status": status, "alternatives": alternatives,
            "review_cues": cues,
            "source_start_s": round(float(edges[first]), 6), "source_end_s": round(float(edges[last]), 6),
        })
    return {
        "method": "accompaniment", "alignment": "time",
        "algorithm_version": CHORD_ALGORITHM_VERSION, "segments": segments,
    }


def score_tick(score: dict, source_s: float) -> float:
    grid = score["grid"]
    time_s = source_s - score["segment"]["start_s"]
    times = grid.get("beat_times_s", ())
    if time_s <= 0.000001:
        return grid["start_tick"]
    if len(times) >= 2:
        tick = anchored_tick(time_s, times, grid["first_beat_tick"], grid["pulse_ticks"])
    else:
        tick = (time_s - score["meter"]["downbeat_origin_s"]) / grid["seconds_per_tick"]
    return round(min(grid["end_tick"] - 0.0001, max(grid["start_tick"], tick)), 4)


def chords_on_score(timeline: dict, score: dict) -> dict:
    grid = score["grid"]
    segments = []
    for index, item in enumerate(timeline["segments"]):
        tick = score_tick(score, item["source_start_s"])
        cues = list(item.get("review_cues", ()))
        previous = timeline["segments"][index - 1] if index else None
        if (previous and len(grid.get("beat_times_s", ())) >= 2 and not score["tempo"]["uncertain"]
                and item["symbol"] in NAMES and previous["symbol"] in NAMES and item["symbol"] != previous["symbol"]):
            beat = (tick - grid["first_beat_tick"]) / grid["pulse_ticks"]
            if abs(beat - round(beat)) >= 0.20:
                cues.append("拍内换点")
        segments.append({**item, "start_tick": tick, "review_cues": cues})
    return {**timeline, "segments": segments}


def estimate_chord_timeline(segment: dict, original: Path | None) -> dict:
    """Analyze the original clip retained with a saved practice."""
    from .analysis import SongAnalysis

    start = segment["start_s"]
    try:
        frames, last = saved_excerpt_bounds(original, start, segment["end_s"])
    except TranscriptionError as error:
        raise ChordError(str(error)) from error
    return SongAnalysis(original, frames).chords(0, last, source_offset_s=start)


def estimate_chords(score: dict, original: Path | None) -> dict:
    return chords_on_score(estimate_chord_timeline(score["segment"], original), score)
