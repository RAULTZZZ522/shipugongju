"""Synthesize strums using standard-tuning guitar voicings."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .chords import KINDS, NAMES, ChordError
from .pipeline import SAMPLE_RATE


CHORD_PREVIEW_SECONDS = 4.0
CHORD_TAIL_SECONDS = 0.8

OPEN_STRINGS = (40, 45, 50, 55, 59, 64)
# Read each pattern from low E to high E. Each pair gives the frets
# (x = mute) and left-hand fingers (0 = no finger on this string).
OPEN_SHAPES = {
    "C":  ("x32010", "032010"),
    "D":  ("xx0232", "000132"),
    "G":  ("320003", "210003"),
    "Dm": ("xx0231", "000231"),
    "C7": ("x32310", "032410"),
    "D7": ("xx0212", "000213"),
    "G7": ("320001", "320001"),
    "B7": ("x21202", "021304"),
}
# For movable shapes the third column reserves finger 1 for the barre.
E_SHAPES = {
    "":     ("022100", "023100", "134211"),
    "m":    ("022000", "023000", "134111"),
    "7":    ("020100", "020100", "131211"),
    "m7":   ("020000", "020000", "131111"),
    "maj7": ("021100", "031200", "142311"),
    "sus4": ("022200", "012300", "123411"),
    "sus2": ("024400", "013400", "123411"),
}
A_SHAPES = {
    "":     ("x02220", "001230", "012341"),
    "m":    ("x02210", "002310", "013421"),
    "7":    ("x02020", "002030", "013141"),
    "m7":   ("x02010", "002010", "013121"),
    "maj7": ("x02120", "002130", "013241"),
    "sus4": ("x02230", "001240", "012341"),
    "sus2": ("x02200", "001200", "013411"),
}


class Fingering(NamedTuple):
    frets: tuple[int | None, ...]
    fingers: tuple[int, ...]


@lru_cache(maxsize=len(NAMES))
def guitar_fingering(symbol: str) -> Fingering:
    try:
        root, quality = divmod(NAMES.index(symbol), len(KINDS))
    except ValueError as error:
        raise ChordError("找不到这个和弦，请从谱面上选择。") from error

    offset = 0
    if symbol in OPEN_SHAPES:
        pattern, fingers = OPEN_SHAPES[symbol]
    else:
        e_fret, a_fret = ((root - string) % 12 for string in OPEN_STRINGS[:2])
        shapes, offset = (E_SHAPES, e_fret) if e_fret <= a_fret else (A_SHAPES, a_fret)
        pattern, open_hand, barre_hand = shapes[KINDS[quality]]
        fingers = barre_hand if offset else open_hand
    frets = tuple(None if tab == "x" else int(tab) + offset for tab in pattern)
    return Fingering(frets, tuple(map(int, fingers)))


def guitar_voicing(symbol: str) -> tuple[int, ...]:
    frets = guitar_fingering(symbol).frets
    return tuple(string + fret for string, fret in zip(OPEN_STRINGS, frets) if fret is not None)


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


def backing_drum_level(drums: np.ndarray) -> np.ndarray:
    frames = len(drums)
    if not frames:
        return drums
    # Keep quiet passages quiet and leave headroom alongside the guitar (peak 0.44).
    peak = float(np.max(np.abs(drums)))
    percussion = drums * min(0.65, 0.52 / max(peak, 1e-6))
    fade = min(round(0.005 * SAMPLE_RATE), frames // 2)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
        percussion[:fade] *= ramp
        percussion[-fade:] *= ramp[::-1]
    return percussion


def mix_with_drums(guitar: np.ndarray, drums: np.ndarray) -> np.ndarray:
    """Center the guitar over the excerpt's stereo drums. Let its final strum ring alone."""
    mix = np.repeat(guitar[:, None], 2, axis=1)
    frames = min(len(guitar), len(drums))
    mix[:frames] += backing_drum_level(drums[:frames])
    return mix


def mix_with_piano(piano: np.ndarray, guitar: np.ndarray) -> np.ndarray:
    mix = np.zeros(max(len(piano), len(guitar)), dtype=np.float32)
    mix[:len(piano)] = 0.70 * piano
    mix[:len(guitar)] += 0.64 * guitar
    return mix
