"""Reuse separated song windows within a bounded, process-local cache."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import soundfile as sf

from . import pipeline


STEM_CACHE_BYTES = 192 * 1024**2
SOURCES = ("vocals", "bass", "other", "drums")


def saved_excerpt_bounds(original: Path | None, start_s: float, end_s: float) -> tuple[int, int]:
    """Return available frames and the end of the requested local clip."""
    message = "无法读取练习保存的原音。请重新导入歌曲并选取这段音频。"
    if original is None:
        raise pipeline.TranscriptionError(message)
    try:
        info = sf.info(original)
    except (OSError, sf.LibsndfileError) as error:
        raise pipeline.TranscriptionError(message) from error
    duration = end_s - start_s
    last = min(info.frames, round(duration * pipeline.SAMPLE_RATE))
    if (info.samplerate != pipeline.SAMPLE_RATE or info.channels not in (1, 2)
            or last <= 0 or abs(info.duration - duration) > 0.05):
        raise pipeline.TranscriptionError(message)
    return info.frames, last


class Stems(NamedTuple):
    vocals: np.ndarray
    bass: np.ndarray
    other: np.ndarray
    drums: np.ndarray

    @property
    def nbytes(self) -> int:
        return sum(track.nbytes for track in self)


class StemCache:
    """Keep recently used windows. The workbench accesses this on its audio worker."""

    def __init__(self, max_bytes: int = STEM_CACHE_BYTES):
        self.max_bytes = max_bytes
        self.size_bytes = 0
        self.runs = 0
        self.hits = 0
        self.seconds = 0.0
        self.windows: OrderedDict[tuple[Path, int, int, str, str], Stems] = OrderedDict()

    @staticmethod
    def key(path: Path, first: int, last: int) -> tuple[Path, int, int, str, str]:
        return path, first, last, pipeline.DEMUCS_MODEL, pipeline.DEMUCS_MODEL_REVISION

    def touch(self, path: Path, first: int, last: int) -> None:
        key = self.key(path, first, last)
        if key in self.windows:
            self.windows.move_to_end(key)

    def load(self, path: Path, first: int, last: int, *, mix: np.ndarray | None = None, progress=None) -> Stems:
        key = self.key(path, first, last)
        if key in self.windows:
            self.windows.move_to_end(key)
            self.hits += 1
            return self.windows[key]

        if mix is None:
            mix, _ = sf.read(path, start=first, stop=last, dtype="float32", always_2d=True)
        started = perf_counter()
        self.runs += 1
        try:
            stems = Stems(*pipeline.separate_stems(mix, SOURCES, progress=progress))
        finally:
            self.seconds += perf_counter() - started
        for track in stems:
            track.setflags(write=False)
        size = stems.nbytes
        if size <= self.max_bytes:
            while self.size_bytes + size > self.max_bytes:
                _, oldest = self.windows.popitem(last=False)
                self.size_bytes -= oldest.nbytes
            self.windows[key] = stems
            self.size_bytes += size
        return stems
