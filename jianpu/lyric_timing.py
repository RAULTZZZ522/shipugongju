"""Get additional Mandarin onset evidence without replacing the lyric text."""

from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np


ASR_RATE = 16000
HAN = "\u3007\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f"
HAN_CHAR = re.compile(rf"[{HAN}]")
MODEL_NAME = "sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01"
TIMING_DIR = Path(__file__).resolve().parents[1] / ".cache" / "lyrics" / MODEL_NAME
TIMING_MODEL = "model.int8.onnx"
TIMING_TOKENS = "tokens.txt"
TIMING_FILES = {TIMING_MODEL: 26342340, TIMING_TOKENS: 13366}

# Icefall's byte-BPE alphabet keeps printable ASCII and encodes the other
# bytes as successive Latin Extended characters, excluding NFKC aliases.
_BYTE_SYMBOLS = [chr(code) for code in range(0x100, 0x1A7)
                 if code not in (0x132, 0x133, 0x13F, 0x140, 0x149, 0x17F)]
_TOKEN_BYTES = dict(zip(_BYTE_SYMBOLS, (*range(32), *range(127, 256)), strict=True))
_TOKEN_BYTES.update((chr(code), code) for code in range(32, 127))


def timing_ready() -> bool:
    try:
        return all((TIMING_DIR / name).stat().st_size == size for name, size in TIMING_FILES.items())
    except OSError:
        return False


@lru_cache(maxsize=1)
def load_timing_model():
    from sherpa_onnx import OnlineRecognizer

    return OnlineRecognizer.from_zipformer2_ctc(
        model=str(TIMING_DIR / TIMING_MODEL), tokens=str(TIMING_DIR / TIMING_TOKENS),
        num_threads=min(4, os.cpu_count() or 1),
    )


def timed_han(tokens: list[str], timestamps: list[float]) -> list[tuple[str, float]]:
    """Decode a character even when its UTF-8 bytes span several CTC tokens."""
    values = [(value, time) for token, time in zip(tokens, timestamps)
              for char in token if (value := _TOKEN_BYTES.get(char)) is not None]
    raw = bytes(value for value, _ in values)
    characters = []
    index = 0
    while index < len(raw):
        lead = raw[index]
        if 0xE0 <= lead <= 0xEF:
            width = 3
        elif 0xF0 <= lead <= 0xF4:
            width = 4
        else:
            index += 1
            continue
        try:
            character = raw[index:index + width].decode("utf-8")
        except UnicodeDecodeError:
            index += 1
            continue
        if HAN_CHAR.fullmatch(character):
            characters.append((character, values[index][1]))
        index += width
    return characters


def matched_onsets(recognizer, clip: np.ndarray, offset: float, words) -> dict[int, float]:
    stream = recognizer.create_stream()
    stream.accept_waveform(ASR_RATE, clip)
    stream.accept_waveform(ASR_RATE, np.zeros(ASR_RATE * 2 // 5, dtype=np.float32))
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    raw = recognizer.get_result_all(stream)
    evidence = timed_han(raw.tokens, raw.timestamps)
    matcher = SequenceMatcher(None, [word.text for word in words],
                             [char for char, _ in evidence], autojunk=False)
    onsets = {}
    for first, second, length in matcher.get_matching_blocks():
        for index in range(length):
            word = words[first + index]
            time = offset + evidence[second + index][1]
            if word.start_s - 0.25 <= time <= word.end_s + 0.24:
                # The streaming token often arrives just after the sung attack.
                onsets[first + index] = max(0.0, time - 0.065)
    return onsets
