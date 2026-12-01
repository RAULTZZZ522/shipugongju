"""Select a monophonic melody from note candidates and a continuous vocal pitch track."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import ndimage, signal

from .melody import Note


PITCH_RATE = 22050
HOP = 256
FRAME_S = HOP / PITCH_RATE


def vocal_track(vocals: np.ndarray):
    import librosa

    voice = signal.resample_poly(vocals.mean(axis=1), 1, 2)
    frequency, voiced, probability = librosa.pyin(
        voice, fmin=65, fmax=1300, sr=PITCH_RATE, frame_length=1536, hop_length=HOP,
        n_thresholds=40, resolution=0.2,
    )
    midi = np.where(voiced & np.isfinite(frequency), librosa.hz_to_midi(frequency), -100.0)
    rms = librosa.feature.rms(y=voice, frame_length=768, hop_length=HOP)[0]
    return midi, np.where(voiced, probability, 0.0), rms


def best_path(emission: np.ndarray, attacks: np.ndarray, pitches: np.ndarray) -> np.ndarray:
    # State zero is a rest. A fresh attack makes a note transition less costly.
    distance = np.abs(pitches[:, None] - pitches[None, :])
    transition = np.full((len(pitches) + 1, len(pitches) + 1), 1.9)
    transition[1:, 1:] = 2.1 + 0.06 * np.minimum(distance, 12) + 0.8 * (distance == 12)
    transition[:, 0] = 1.15
    np.fill_diagonal(transition, 0)
    changing = ~np.eye(len(transition), dtype=bool)
    history = np.empty(emission.shape, dtype=np.int16)
    value = emission[0] - transition[0]
    states = np.arange(len(value))
    for frame in range(1, len(emission)):
        choices = value[:, None] - transition + changing * attacks[frame]
        history[frame] = choices.argmax(axis=0)
        value = choices[history[frame], states] + emission[frame]
    path = np.empty(len(emission), dtype=np.int16)
    path[-1] = value.argmax()
    for frame in range(len(emission) - 1, 0, -1):
        path[frame - 1] = history[frame, path[frame]]
    return path


def split_repeated_note(start: int, end: int, pitch: int, events: list[Note], rms: np.ndarray) -> list[int]:
    cuts = [start]
    matching = [note for note in events if note.midi == pitch]
    for previous, current in zip(matching, matching[1:]):
        at = round(current.start_s / FRAME_S)
        if at - cuts[-1] < 6 or end - at < 5 or current.start_s - previous.end_s > 0.12:
            continue
        if previous.end_s > current.start_s + 0.045:
            continue
        before = rms[max(start, at - 9):at - 3]
        valley = rms[at - 3:at + 2]
        after = rms[at + 2:min(end, at + 9)]
        if len(after) and np.count_nonzero(valley < 0.43 * min(np.max(before), np.max(after))) >= 2:
            cuts.append(at - 3 + int(np.argmin(valley)))
    return cuts + [end]


def original_silence(audio: np.ndarray) -> np.ndarray:
    import librosa

    reduced = signal.resample_poly(audio, 1, 2, axis=0)
    rms = librosa.feature.rms(y=reduced.T, frame_length=768, hop_length=HOP).max(axis=(0, 1))
    silence_floor = min(0.00022, max(0.000004, 0.012 * float(np.percentile(rms, 95))))
    # A gap in the original can reveal a new attack blurred by source separation.
    return ndimage.binary_opening(rms < silence_floor, structure=np.ones(3, dtype=bool))


def refine_melody(events, vocals: np.ndarray, duration: float, original: np.ndarray) -> tuple[list[Note], list[dict]]:
    candidates = sorted((Note(max(0, float(start)), min(duration, float(end)), int(midi), float(strength))
                         for start, end, midi, strength, _ in events), key=lambda note: note.start_s)
    candidates = [note for note in candidates if note.end_s - note.start_s >= 0.053]
    if not candidates:
        return [], []
    continuous, probability, rms = vocal_track(vocals)
    silence = original_silence(original)
    frames = np.arange(len(continuous)) * FRAME_S
    pitches = np.arange(max(35, min(note.midi for note in candidates) - 12),
                        min(89, max(note.midi for note in candidates) + 12) + 1)
    support = np.zeros((len(frames), len(pitches)))
    attacks = np.zeros_like(support)
    for note in candidates:
        first, last = np.searchsorted(frames, (note.start_s, note.end_s))
        column = note.midi - pitches[0]
        support[first:last, column] = np.maximum(support[first:last, column], note.strength)
        attacks[max(0, first - 2):first + 3, column] = 0.85
        if duration - note.end_s < 0.11:
            steady = (np.abs(continuous[last:] - note.midi) < 0.65) & (probability[last:] >= 0.52)
            support[last:, column] = np.maximum(support[last:, column], steady * note.strength * 0.9)

    # Continuous pitch can nudge a candidate by a semitone, or disambiguate its octave.
    adjacent = ndimage.maximum_filter1d(support, size=3, axis=1, mode="constant")
    octave = np.zeros_like(support)
    octave[:, 12:] = support[:, :-12]
    octave[:, :-12] = np.maximum(octave[:, :-12], support[:, 12:])
    agreement = np.exp(-0.5 * ((continuous[:, None] - pitches) / 0.64) ** 2)
    trust = probability[:, None]
    correction = np.maximum(adjacent * 0.84, octave * 0.77) * (trust >= 0.68) * (agreement >= 0.71)
    active = np.maximum(support, correction)
    floor = max(0.0005, 0.056 * float(np.percentile(rms, 90)))
    quiet = np.clip(1 - rms / floor, 0, 1)
    pitch_score = (
        1.48 * active - 0.67 + trust * (1.58 * agreement - 0.73)
        - 0.19 * (trust < 0.16) - 0.57 * quiet[:, None]
    )
    pitch_score[active == 0] = -2.4
    pitch_score[silence] = -2.4
    emission = np.column_stack((np.zeros(len(frames)), pitch_score))
    # Add gentle evidence from the vocal envelope for note attacks even when Basic Pitch is late.
    increase = np.maximum(0, np.diff(rms, prepend=rms[0]))
    envelope_attack = 0.36 * np.minimum(1, increase / max(1e-5, 2 * np.quantile(increase, 0.9)))
    attacks = np.column_stack((np.zeros(len(frames)), attacks + envelope_attack[:, None]))
    path = best_path(emission, attacks, pitches)
    edges = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
    notes = []
    for left, right in zip(edges, edges[1:]):
        state = path[left]
        if state == 0:
            continue
        pitch = int(pitches[state - 1])
        cuts = split_repeated_note(left, right, pitch, candidates, rms)
        for first, last in zip(cuts, cuts[1:]):
            span = slice(first, last)
            pitch_fit = probability[span] * agreement[span, state - 1]
            direct = support[span, state - 1]
            strong = max(float(np.mean(direct)), float(np.mean(pitch_fit)))
            length = (last - first) * FRAME_S
            if length < 0.058 or (length < 0.10 and strong < 0.52):
                continue
            conflict = np.mean((probability[span] >= 0.54) & (agreement[span, state - 1] < 0.40))
            strength = min(1.0, 0.64 * float(np.mean(active[span, state - 1])) + 0.48 * float(np.mean(pitch_fit)))
            notes.append(Note(max(0, (first - 0.5) * FRAME_S), min(duration, (last - 0.5) * FRAME_S),
                              pitch, strength, bool(conflict > 0.24 or strong < 0.50)))

    # Brief turns of a sung vowel can interrupt a sustained note without a new attack.
    joined: list[Note] = []
    for note in notes:
        if joined and joined[-1].midi == note.midi and 0 < note.start_s - joined[-1].end_s <= 0.026:
            previous = joined[-1]
            first, last = np.searchsorted(frames, [previous.end_s, note.start_s])
            if not np.any(silence[first:last]):
                joined[-1] = replace(previous, end_s=note.end_s, uncertain=previous.uncertain or note.uncertain)
                continue
        joined.append(note)

    review = []
    for candidate in candidates:
        if candidate.strength < 0.40 or candidate.end_s - candidate.start_s < 0.09:
            continue
        if any(note.start_s < candidate.end_s and note.end_s > candidate.start_s for note in joined):
            continue
        first, last = np.searchsorted(frames, [candidate.start_s, candidate.end_s])
        if last > first and float(np.max(rms[first:last])) >= floor:
            review.append({"code": "possible_voice", "source_start_s": candidate.start_s,
                           "source_end_s": candidate.end_s, "message": "这处有候选音，发声证据较弱，暂留作休止。"})
    return joined, review
