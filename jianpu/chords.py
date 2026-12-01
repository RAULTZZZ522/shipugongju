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


CHORD_STEP = SAMPLE_RATE // 10
CHORD_ALGORITHM_VERSION = "accompaniment-v1"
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


def chord_edges(first: int, last: int) -> np.ndarray:
    inner = np.arange((first // CHORD_STEP + 1) * CHORD_STEP, last, CHORD_STEP)
    return np.r_[first, inner, last]


def normalize(profiles: np.ndarray) -> np.ndarray:
    return profiles / np.maximum(profiles.sum(axis=1, keepdims=True), 1e-8)


def stem_rms(stem: np.ndarray, edges: np.ndarray) -> np.ndarray:
    first, last = edges[0], edges[-1]
    power = (stem[first:last] ** 2).mean(axis=1)
    return np.sqrt(np.add.reduceat(power, edges[:-1] - first) / np.diff(edges))


def spectral_octaves(stem: np.ndarray, centers: np.ndarray, octaves: int) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    wave = stem.mean(axis=1)
    powers = np.mean(stem ** 2, axis=0)
    if np.mean(wave ** 2) < 0.12 * powers.max():
        wave = stem[:, powers.argmax()]
    if np.max(np.abs(wave)) < 1e-5:
        return np.zeros((octaves, 12, len(centers))), np.zeros(len(centers))

    # Three bins per semitone keep nearby pitches distinct while allowing small tuning offsets.
    wave = signal.resample_poly(wave, 1, 2)
    wave = np.pad(wave, (0, max(0, 2 * RATE - len(wave))))
    spectrum = np.abs(librosa.cqt(
        wave, sr=RATE, hop_length=HOP, fmin=librosa.midi_to_hz(24), n_bins=36 * octaves,
        bins_per_octave=36, tuning=0.0, filter_scale=0.8,
    ))
    harmonic, _ = librosa.decompose.hpss(spectrum, kernel_size=(11, 9), margin=1.4)
    frames = np.minimum(np.rint(centers / (2 * HOP)).astype(int), spectrum.shape[-1] - 1)
    peaks = ndimage.maximum_filter1d(harmonic, 3, axis=0, mode="nearest")[::3]
    smoothed = ndimage.uniform_filter1d(peaks, 7, axis=-1, mode="nearest")
    tonal_power = (harmonic ** 2).sum(axis=0)
    total_power = (spectrum ** 2).sum(axis=0)
    fraction = tonal_power / np.maximum(total_power, 1e-12)
    tonal_fraction = np.sqrt(ndimage.uniform_filter1d(fraction, 5, mode="nearest")[frames].clip(0, 1))
    return smoothed[:, frames].reshape(octaves, 12, -1), tonal_fraction


def accompaniment_profiles(
    vocals: np.ndarray, bass: np.ndarray, other: np.ndarray, drums: np.ndarray,
    first: int, last: int,
) -> ChordProfiles:
    edges = chord_edges(first, last)
    centers = (edges[:-1] + edges[1:]) / 2
    instruments, other_fraction = spectral_octaves(other, centers, 6)
    low_end, bass_fraction = spectral_octaves(bass, centers, 3)
    chroma = normalize(np.einsum("o,opt->tp", (0.26, 0.85, 1.0, 0.9, 0.6, 0.3), instruments))
    bass_weights = (1.0, 0.72, 0.16)
    bass_profile = normalize(np.einsum("o,opt->tp", bass_weights, low_end))
    instrument_low = normalize(np.einsum("o,opt->tp", bass_weights, instruments[:3]))
    other_rms = stem_rms(other, edges) * other_fraction
    bass_rms = stem_rms(bass, edges) * bass_fraction
    bass_weight = np.minimum(1.0, bass_rms / np.maximum(0.0004, 0.25 * other_rms))[:, None]
    low = bass_weight * bass_profile + 0.42 * (1 - bass_weight) * instrument_low
    # Vocals and drums only provide a level reference for detecting quiet separation bleed.
    interference = np.maximum(stem_rms(vocals, edges), stem_rms(drums, edges))
    return ChordProfiles(chroma.astype("float32"), low.astype("float32"), other_rms, bass_rms, interference)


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


def best_sequence(scores: np.ndarray, change_cost: float) -> np.ndarray:
    choices = np.arange(scores.shape[1])
    cost = change_cost * (choices[:, None] != choices)
    history = np.empty(scores.shape, dtype=np.int16)
    current = scores[0]
    for index in range(1, len(scores)):
        choices_at_frame = current[:, None] - cost
        previous = choices_at_frame.argmax(axis=0)
        current = scores[index] + choices_at_frame[previous, choices]
        history[index] = previous
    sequence = np.empty(len(scores), dtype=np.int16)
    sequence[-1] = current.argmax()
    for index in range(len(scores) - 1, 0, -1):
        sequence[index - 1] = history[index, sequence[index]]
    return sequence


def decode_chords(profiles: ChordProfiles, edges: np.ndarray) -> dict:
    chroma, bass, other_rms, bass_rms, interference = profiles
    ranks, tones = audio_fit(chroma, bass)
    level = np.hypot(other_rms, bass_rms)
    second_pitch = np.partition(chroma, -2, axis=1)[:, -2]
    polyphonic = (second_pitch >= 0.105) & (other_rms >= 0.30 * level)
    triad_support = np.min(tones[:, TRIADS], axis=2).max(axis=1)
    quiet_harmony = polyphonic & (triad_support >= 0.085)
    audible = (level >= 0.00025) & ((level >= 0.09 * interference)
                                   | (quiet_harmony & (level >= 0.022 * interference)))
    supported = audible & polyphonic

    # Compare harmonies about every 100 ms, including between beats. A transition has
    # to outweigh the cost of leaving a sustained chord for a passing bass note.
    scores = ranks - ranks.max(axis=1, keepdims=True)
    scores -= np.where(supported, 0.0, np.where(audible, 0.49, 1.07))[:, None]
    silence = np.where(audible, -0.92, 0.13)
    unclear = np.where(audible & ~polyphonic, 0.12, -0.65)
    scores = np.column_stack((scores, silence, unclear))
    weights = np.diff(edges)
    sequence = best_sequence(scores * (weights * SAMPLE_RATE / CHORD_STEP)[:, None], 0.80)

    changes = np.r_[0, np.flatnonzero(sequence[1:] != sequence[:-1]) + 1, len(sequence)]
    segments = []
    for first, last in zip(changes[:-1], changes[1:]):
        state = sequence[first]
        alternatives = []
        if state == NO_CHORD:
            symbol, status = "N.C.", "none"
        elif state == UNCLEAR:
            symbol, status = None, "uncertain"
        else:
            symbol = NAMES[state]
            section = slice(first, last)
            local_weights = weights[section]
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
        segments.append({
            "symbol": symbol, "status": status, "alternatives": alternatives,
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
    return {**timeline, "segments": [
        {**item, "start_tick": score_tick(score, item["source_start_s"])} for item in timeline["segments"]
    ]}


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
