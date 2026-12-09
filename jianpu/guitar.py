"""Synthesize strums using standard-tuning guitar voicings."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .chords import KINDS, NAMES, ChordError
from .pipeline import SAMPLE_RATE


CHORD_PREVIEW_SECONDS = 4.0
CHORD_TAIL_SECONDS = 0.8

OPEN_STRINGS = (40, 45, 50, 55, 59, 64)
OPEN_SHAPES = {
    "C": (None, 3, 2, 0, 1, 0),
    "D": (None, None, 0, 2, 3, 2),
    "G": (3, 2, 0, 0, 0, 3),
    "Dm": (None, None, 0, 2, 3, 1),
    "C7": (None, 3, 2, 3, 1, 0),
    "D7": (None, None, 0, 2, 1, 2),
    "G7": (3, 2, 0, 0, 0, 1),
    "B7": (None, 2, 1, 2, 0, 2),
}
E_SHAPES = ((0, 2, 2, 1, 0, 0), (0, 2, 2, 0, 0, 0), (0, 2, 0, 1, 0, 0),
            (0, 2, 0, 0, 0, 0), (0, 2, 1, 1, 0, 0), (0, 2, 2, 2, 0, 0), (0, 2, 4, 4, 0, 0))
A_SHAPES = ((None, 0, 2, 2, 2, 0), (None, 0, 2, 2, 1, 0), (None, 0, 2, 0, 2, 0),
            (None, 0, 2, 0, 1, 0), (None, 0, 2, 1, 2, 0), (None, 0, 2, 2, 3, 0), (None, 0, 2, 2, 0, 0))


def guitar_voicing(symbol: str) -> tuple[int, ...]:
    try:
        root, quality = divmod(NAMES.index(symbol), len(KINDS))
    except ValueError as error:
        raise ChordError("找不到这个和弦，请从谱面上选择。") from error

    if symbol in OPEN_SHAPES:
        shape = OPEN_SHAPES[symbol]
        fret = 0
    else:
        # Move the E or A shape along the neck, picking the lower position.
        e_fret, a_fret = ((root - string) % 12 for string in OPEN_STRINGS[:2])
        if e_fret <= a_fret:
            shape, fret = E_SHAPES[quality], e_fret
        else:
            shape, fret = A_SHAPES[quality], a_fret
    return tuple(string + tab + fret for string, tab in zip(OPEN_STRINGS, shape) if tab is not None)


def guitar_strum(symbol: str, frames: int) -> np.ndarray:
    audio = np.zeros(frames, dtype=np.float32)
    if frames == 0:
        return audio
    pitches = guitar_voicing(symbol)
    spacing = min(round(0.012 * SAMPLE_RATE), frames // (4 * len(pitches)))
    # The strum loses its bright attack quickly and the strings ring beneath it.
    for index, pitch in enumerate(pitches):
        start = index * spacing
        time = np.arange(frames - start) / SAMPLE_RATE
        phase = 2 * np.pi * (440 * 2 ** ((pitch - 69) / 12)) * time
        tone = np.zeros_like(time)
        for harmonic in range(1, 9):
            amplitude = np.sin(np.pi * harmonic * 0.19) / harmonic ** 1.28
            attack_decay = np.exp(-time * (1.9 + 0.75 * harmonic))
            sustain_decay = np.exp(-time * (0.35 + 0.22 * harmonic))
            tone += amplitude * np.sin(harmonic * phase) * (0.64 * attack_decay + 0.36 * sustain_decay)
        attack = np.minimum(time / 0.004, 1)
        release = np.minimum(time[::-1] / min(0.16, 0.24 * len(time) / SAMPLE_RATE), 1)
        audio[start:] += tone * attack * release * 0.89 ** index
    peak = np.max(np.abs(audio))
    return audio * (0.44 / max(float(peak), 0.8))


def guitar_accompaniment(spans: list, *, offset: int = 0) -> np.ndarray:
    """Strum each printed chord, releasing the final one after the bar line."""
    if not spans:
        return np.zeros(0, dtype=np.float32)
    tail = round(CHORD_TAIL_SECONDS * SAMPLE_RATE)
    audio = np.zeros(spans[-1][2] - offset + tail, dtype=np.float32)
    render = lru_cache(maxsize=16)(guitar_strum)
    for index, (symbol, start, end) in enumerate(spans):
        if index == len(spans) - 1:
            end += tail
        audio[start - offset:end - offset] = render(symbol, end - start)
    return audio


def mix_with_piano(piano: np.ndarray, guitar: np.ndarray) -> np.ndarray:
    mix = np.zeros(max(len(piano), len(guitar)), dtype=np.float32)
    mix[:len(piano)] = 0.70 * piano
    mix[:len(guitar)] += 0.64 * guitar
    return mix
