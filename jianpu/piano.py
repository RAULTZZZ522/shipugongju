"""Play the bundled upright piano samples at the pitches in the score."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


# C and G from octaves 1 to 7, each occupying four seconds in the sample bank.
SAMPLE_PITCHES = (24, 31, 36, 43, 48, 55, 60, 67, 72, 79, 84, 91, 96, 103)
SAMPLE_SECONDS = 4


@lru_cache(maxsize=1)
def piano_bank() -> tuple[np.ndarray, int]:
    try:
        audio, rate = sf.read(Path(__file__).with_name("upright-piano.ogg"), dtype="float32")
    except (OSError, sf.LibsndfileError) as error:
        raise ValueError("无法读取钢琴音色文件，请检查程序目录中的 upright-piano.ogg。") from error
    frames = rate * SAMPLE_SECONDS
    if audio.shape != (frames * len(SAMPLE_PITCHES),):
        raise ValueError("钢琴音色文件不完整，请重新下载程序。")
    return audio.reshape(len(SAMPLE_PITCHES), frames), rate


@lru_cache(maxsize=32)
def piano_sample(midi: int, sample_rate: int) -> np.ndarray:
    bank, rate = piano_bank()
    index = min(range(len(SAMPLE_PITCHES)), key=lambda i: abs(SAMPLE_PITCHES[i] - midi))
    pitch_ratio = 2 ** ((midi - SAMPLE_PITCHES[index]) / 12)
    ratio = Fraction(sample_rate / (rate * pitch_ratio)).limit_denominator(256)
    return resample_poly(bank[index], ratio.numerator, ratio.denominator)
