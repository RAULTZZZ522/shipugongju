"""Recognize sung words locally and place them on the score's source timeline."""

from __future__ import annotations

import logging
import os
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.util import find_spec
from math import gcd, isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Callable, Iterable, Iterator

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .lyric_timing import ASR_RATE, HAN, load_timing_model, matched_onsets, timing_ready
from .pipeline import SAMPLE_RATE, separate_vocals


MODEL_DIR = Path(__file__).resolve().parents[1] / ".cache" / "lyrics" / "faster-whisper-small"
MODEL_REPO = "Systran/faster-whisper-small"
MODEL_REVISION = "536b0662742c02347bc0e980a01041f333bce120"
MODEL_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
MODEL_BYTES = 483546902
MANDARIN_DIR = MODEL_DIR.parent / "sherpa-onnx-funasr-nano-int8-2025-12-30"
MANDARIN_FILES = ("encoder_adaptor.int8.onnx", "llm.int8.onnx", "embedding.int8.onnx",
                  "Qwen3-0.6B/merges.txt", "Qwen3-0.6B/tokenizer.json", "Qwen3-0.6B/vocab.json")
CHINESE = {"zh", "yue"}
LYRICS_REVISION = 3
LYRIC_PART = re.compile(rf"[{HAN}]|[^\s{HAN}]+")
SUNG_UNIT = re.compile(rf"[{HAN}]|[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")
NEAR_NOTE_S = 0.24
RECOGNIZE_LOCK = Lock()
LOGGER = logging.getLogger(__name__)


class LyricsError(ValueError):
    """The selected vocal clip could not be transcribed."""


@dataclass(frozen=True)
class LyricWord:
    start_s: float
    end_s: float
    text: str
    confidence: float
    onset_s: float | None = None


def model_ready() -> bool:
    return all((MODEL_DIR / name).is_file() for name in MODEL_FILES) and (MODEL_DIR / "model.bin").stat().st_size == MODEL_BYTES


def mandarin_ready() -> bool:
    return find_spec("sherpa_onnx") is not None and all((MANDARIN_DIR / name).is_file() for name in MANDARIN_FILES)


def lyrics_need_update(lyrics: dict | None) -> bool:
    if not lyrics or lyrics.get("language") not in CHINESE:
        return False
    if lyrics.get("revision", 1) < LYRICS_REVISION:
        return True
    if lyrics.get("engine") == "whisper-zh":
        return mandarin_ready()
    return lyrics.get("alignment") != "zipformer" and timing_ready() and mandarin_ready()


@lru_cache(maxsize=1)
def load_model():
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise LyricsError("歌词识别还没准备好。请按使用说明安装歌词识别。") from error
    if not model_ready():
        raise LyricsError("歌词模型还没下载。请按使用说明准备歌词模型。")
    return WhisperModel(str(MODEL_DIR), device="cpu", compute_type="int8", local_files_only=True,
                        cpu_threads=min(6, os.cpu_count() or 1))


def read_voice(original: Path, read_vocals: Callable[[], np.ndarray] | None = None) -> np.ndarray:
    if read_vocals is None:
        mix, rate = sf.read(original, dtype="float32", always_2d=True)
        vocals = separate_vocals(mix)
    else:
        vocals = read_vocals()
        rate = SAMPLE_RATE
    mono = vocals.mean(axis=1)
    peak = float(np.max(np.abs(mono), initial=0))
    if peak < 1e-4:
        raise LyricsError("这段人声太轻，听不清歌词。可以换一段再试。")
    factor = gcd(rate, ASR_RATE)
    return resample_poly(mono * (0.9 / peak), ASR_RATE // factor, rate // factor)


@lru_cache(maxsize=1)
def load_mandarin_model():
    try:
        from sherpa_onnx import OfflineRecognizer

        return OfflineRecognizer.from_funasr_nano(
            encoder_adaptor=str(MANDARIN_DIR / "encoder_adaptor.int8.onnx"),
            llm=str(MANDARIN_DIR / "llm.int8.onnx"), embedding=str(MANDARIN_DIR / "embedding.int8.onnx"),
            tokenizer=str(MANDARIN_DIR / "Qwen3-0.6B"), num_threads=min(4, os.cpu_count() or 1),
            language="中文", itn=False, max_new_tokens=240, temperature=1e-6,
        )
    except (ImportError, OSError, RuntimeError) as error:
        raise LyricsError("中文歌词模型未能打开。请按使用说明重新准备歌词模型后再试。") from error


def singing_windows(score: dict) -> list[tuple[float, float]]:
    """Bound each acoustic alignment to at most 28 seconds, cutting in rests when possible."""
    origin = score["segment"]["start_s"]
    length = score["segment"]["duration_s"]
    notes = [(n["source_start_s"] - origin, n["source_end_s"] - origin)
             for n in score["events"] if n["kind"] == "note"]
    if not notes:
        return []
    gaps = [(left[1], right[0]) for left, right in zip(notes, notes[1:]) if right[0] > left[1]]
    # Keep breaths at the edges. A long instrumental break needs no lyrics.
    start = max(0.0, notes[0][0] - 0.55)
    passages = []
    for left, right in gaps:
        if right - left > 3.0:
            passages.append((start, left + 0.55))
            start = right - 0.55
    passages.append((start, min(length, notes[-1][1] + 0.55)))
    windows = []
    for start, end in passages:
        while end - start > 28:
            target = start + min(23, (end - start) / 2)
            cuts = [((a + b) / 2, b - a) for a, b in gaps if start + 12 <= (a + b) / 2 <= start + 26]
            cut = target
            if cuts:
                cut, _ = max(cuts, key=lambda c: min(c[1], 1.5) - 0.08 * abs(c[0] - target))
            windows.append((start, cut))
            start = cut
        if start < end:
            windows.append((start, end))
    return windows


def align_sung_text(whisper, tokenizer, clip: np.ndarray, text: str, offset: float) -> Iterator[LyricWord]:
    from faster_whisper.audio import pad_or_trim

    # Supply one token group per Han character, even when Whisper's vocabulary
    # contains a single token for two characters. Keep English words together.
    units = SUNG_UNIT.findall(text)
    groups = [tokenizer.encode(unit if re.fullmatch(rf"[{HAN}]", unit) else " " + unit) for unit in units]
    tokens = [token for group in groups for token in group]
    if not tokens or len(tokens) + len(tokenizer.sot_sequence) >= whisper.max_length:
        return
    features = whisper.feature_extractor(clip)
    frames = max(1, features.shape[-1] - 1)
    alignment = whisper.model.align(whisper.encode(pad_or_trim(features)), tokenizer.sot_sequence, [tokens], frames)[0]
    # The alignment path has repeated text indices while a syllable is held.
    if not alignment.alignments:
        return
    path = np.asarray(alignment.alignments)
    boundaries = path[np.r_[True, np.diff(path[:, 0]) != 0], 1] / whisper.tokens_per_second
    if len(boundaries) <= len(tokens):
        return
    cursor = 0
    for unit, group in zip(units, groups):
        limit = cursor + len(group)
        confidence = float(np.mean(alignment.text_token_probs[cursor:limit]))
        yield LyricWord(offset + float(boundaries[cursor]), offset + float(boundaries[limit]), unit, confidence)
        cursor = limit


def mandarin_words(whisper, audio: np.ndarray, windows: list[tuple[float, float]], timing=None) -> Iterator[LyricWord]:
    from faster_whisper.tokenizer import Tokenizer

    recognizer = load_mandarin_model()
    tokenizer = Tokenizer(whisper.hf_tokenizer, multilingual=True, task="transcribe", language="zh")
    for index, (start, end) in enumerate(windows):
        # Hear both sides of a cut inside continuous singing. Only the word's
        # owning window emits it, so context cannot add a second copy to the score.
        left_context = 0.6 if index and windows[index - 1][1] == start else 0.0
        right_context = 0.6 if index + 1 < len(windows) and windows[index + 1][0] == end else 0.0
        first, last = round((start - left_context) * ASR_RATE), round((end + right_context) * ASR_RATE)
        clip = audio[first:last]
        if len(clip) < 400 or np.max(np.abs(clip)) < 0.003:
            continue
        stream = recognizer.create_stream()
        stream.accept_waveform(ASR_RATE, clip)
        recognizer.decode_stream(stream)
        words = []
        for word in align_sung_text(whisper, tokenizer, clip, stream.result.text, first / ASR_RATE):
            midpoint = (word.start_s + word.end_s) / 2
            if (not left_context or midpoint >= start) and (not right_context or midpoint < end):
                words.append(word)
        onsets = {}
        if timing is not None and words:
            # Hear a little past the lyric window so the streaming model can
            # finish its final syllable. Keep the original window's transcript.
            listen_from = max(0, first - ASR_RATE // 10)
            listen_to = min(len(audio), last + ASR_RATE // 10)
            onsets = matched_onsets(timing, audio[listen_from:listen_to], listen_from / ASR_RATE, words)
        for index, word in enumerate(words):
            yield replace(word, onset_s=onsets[index]) if index in onsets else word


def lyric_units(words: Iterable[LyricWord], origin: float, length: float) -> Iterator[LyricWord]:
    for word in words:
        if not all(isfinite(value) for value in (word.start_s, word.end_s, word.confidence)):
            continue
        first = max(0.0, word.start_s)
        last = min(length, max(first + 0.05, word.end_s))
        if first >= last:
            continue
        text = re.sub(r"^[^\w]+|[^\w]+$", "", word.text.strip())
        parts = [part for part in LYRIC_PART.findall(text) if any(char.isalnum() for char in part)]
        if not parts:
            continue
        # A timed Chinese word can include several sung characters.
        step = (last - first) / len(parts)
        for index, part in enumerate(parts):
            onset = origin + max(0.0, word.onset_s) if len(parts) == 1 and word.onset_s is not None else None
            yield LyricWord(origin + first + index * step, origin + first + (index + 1) * step,
                            part, word.confidence, onset)


def same_note_text(previous: str, following: str) -> str:
    if re.fullmatch(rf"[{HAN}]", previous[-1]) and re.fullmatch(rf"[{HAN}]", following[0]):
        return previous + following
    return previous + " " + following


def placed_syllables(lyrics: dict):
    """IDs follow the transcript, even when a syllable moves past another one."""
    placements = lyrics.get("placements", {})
    index = 0
    for item in lyrics["items"]:
        syllables = item.get("syllables") or (
            {"text": part, "uncertain": item.get("uncertain", False)}
            for part in LYRIC_PART.findall(item["text"])
        )
        for syllable in syllables:
            original = item["note_id"]
            yield index, original, placements.get(str(index), original), syllable
            index += 1


def time_lyrics_on_note(syllables: list[dict], note: dict) -> None:
    """Map words onto the printed note while keeping their original vocal timestamps."""
    start, end = note["source_start_s"], note["source_end_s"]
    count = len(syllables)
    spacing = min(0.06, (end - start) / count)
    indices, times = [0], [start]
    for index, syllable in enumerate(syllables[1:], 1):
        onset = syllable.get("source_start_s")
        if not syllable["moved"] and onset is not None:
            earliest = times[-1] + (index - indices[-1]) * spacing
            latest = end - (count - index) * spacing
            times.append(min(latest, max(earliest, onset)))
            indices.append(index)
    boundaries = np.interp(np.arange(count), [*indices, count], [*times, end])
    for index, syllable in enumerate(syllables):
        syllable["note_fraction"] = float((boundaries[index] - start) / (end - start)) if end > start else index / count


def display_lyrics(lyrics: dict | None, score: dict) -> dict | None:
    if lyrics is None:
        return None
    items = {}
    corrections = lyrics.get("corrections", {})
    for index, original, note_id, syllable in placed_syllables(lyrics):
        # Keep the transcript intact. A replacement retains one ID and one timing interval.
        if str(index) in corrections:
            syllable = {**syllable, "original_text": syllable["text"],
                        "text": corrections[str(index)], "uncertain": False}
        item = items.setdefault(note_id, {"note_id": note_id, "text": "", "uncertain": False, "syllables": []})
        word = syllable["text"]
        item["text"] = same_note_text(item["text"], word) if item["text"] else word
        item["uncertain"] |= bool(syllable.get("uncertain"))
        item["syllables"].append({**syllable, "id": index, "moved": original != note_id})
    for note in score["events"]:
        item = items.get(note.get("id"))
        if item is None:
            continue
        time_lyrics_on_note(item["syllables"], note)
    return {**{key: value for key, value in lyrics.items() if key not in ("placements", "corrections")}, "items": list(items.values())}


def chinese_note_cost(word: LyricWord, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    shared = np.maximum(0, np.minimum(ends, word.end_s) - np.maximum(starts, word.start_s))
    span = np.maximum(0.05, np.minimum(word.end_s - word.start_s, ends - starts))
    gap = np.maximum(0, starts - word.end_s) + np.maximum(0, word.start_s - ends)
    return 2 * gap + 0.30 * np.abs(starts - word.start_s) + 0.24 * (1 - shared / span)


def mandarin_note_indices(
    words: list[LyricWord], starts: np.ndarray, ends: np.ndarray, *, allow_interval_fallback: bool = False,
) -> list[int | None]:
    # State zero has no previous note. Other states remember the last note
    # used, so a weak match never forces all following words one note forward.
    states = np.arange(len(starts) + 1)
    costs = np.full(len(states), np.inf)
    costs[0] = 0.0
    repeat_cost = 0.035 / np.maximum(1, (ends - starts) / 0.5)
    history = []
    for word in words:
        base = chinese_note_cost(word, starts, ends)
        nearby = (starts <= word.end_s + 0.12) & (ends >= word.start_s - NEAR_NOTE_S)
        match_cost = np.where(nearby, base, np.inf)
        onset = word.onset_s
        if onset is not None and np.any((starts <= onset + 0.19) & (ends >= onset - 0.13)):
            distance = np.abs(starts - onset)
            outside = np.maximum(0, starts - onset) + np.maximum(0, onset - ends)
            onset_cost = np.where(outside == 0, np.minimum(distance, 0.30 + 0.15 * distance),
                                  distance + outside)
            local = (distance <= 0.48) | (outside <= 0.10)
            fallback = match_cost + 0.10 if allow_interval_fallback else np.inf
            match_cost = np.where(local, 0.45 * base + 0.55 * onset_cost, fallback)

        # Either advance to a later note or keep this one when the singer
        # changes syllable on the same pitch. Skipping a word remains possible.
        best = np.minimum.accumulate(costs)
        earlier = np.maximum.accumulate(np.where(costs == best, states, 0))[:-1]
        repeat = costs[1:] + repeat_cost
        parent = np.where(repeat < best[:-1], states[1:], earlier)
        attach = np.minimum(repeat, best[:-1]) + match_cost
        costs += 0.85 if allow_interval_fallback else 0.58
        used = np.flatnonzero(attach < costs[1:])
        costs[used + 1] = attach[used]
        history.append({int(index + 1): int(parent[index]) for index in used})

    state = int(np.argmin(costs))
    result = []
    for links in reversed(history):
        if state in links:
            result.append(state - 1)
            state = links[state]
        else:
            result.append(None)
    return result[::-1]


def align_lyrics(score: dict, words: Iterable[LyricWord], language: str, *, forced_alignment: bool = False) -> dict:
    notes = [event for event in score["events"] if event["kind"] == "note"]
    starts = np.array([note["source_start_s"] for note in notes])
    ends = np.array([note["source_end_s"] for note in notes])
    segment = score["segment"]
    chinese = language in CHINESE
    units = list(lyric_units(words, segment["start_s"], segment["duration_s"]))
    positions = (mandarin_note_indices(units, starts, ends)
                 if chinese and any(word.onset_s is not None for word in units) else None)
    if positions is not None and None in positions:
        # A weak timing hint can mask a usable note. Try the wider interval
        # only when it recovers text that the onset-based path would omit.
        alternate = mandarin_note_indices(units, starts, ends, allow_interval_fallback=True)
        if alternate.count(None) < positions.count(None):
            positions = alternate
    items: list[dict] = []
    previous = 0
    previous_start = segment["start_s"]
    clip_end = previous_start + segment["duration_s"]
    dropped = 0
    for unit_index, word in enumerate(units):
        if word.confidence < 0.22 and not forced_alignment:
            dropped += 1
            continue
        if positions is not None:
            index = positions[unit_index]
            if index is None:
                dropped += 1
                continue
            error = chinese_note_cost(word, starts[index], ends[index])
        else:
            first = max(previous, bisect_left(ends, word.start_s - NEAR_NOTE_S))
            horizon = (word.end_s + 0.12 if chinese else min(word.start_s + NEAR_NOTE_S, word.end_s + 0.12))
            last = bisect_right(starts, horizon)
            if first >= last:
                dropped += 1
                continue
            if chinese:
                errors = chinese_note_cost(word, starts[first:last], ends[first:last])
            else:
                gap = np.maximum(0, np.maximum(starts[first:last] - word.start_s, word.start_s - ends[first:last]))
                errors = 1.5 * gap + 0.45 * np.abs(starts[first:last] - word.start_s)
            best = int(np.argmin(errors))
            index = first + best
            error = errors[best]

        note_id = notes[index]["id"]
        uncertain = bool(word.confidence < 0.5 or error > (0.23 if chinese else 0.12))
        if items and items[-1]["note_id"] == note_id:
            item = items[-1]
            item["text"] = same_note_text(item["text"], word.text)
            item["uncertain"] |= uncertain
        else:
            item = {"note_id": note_id, "text": word.text, "uncertain": uncertain}
            items.append(item)
        if chinese:
            onset = word.onset_s
            if onset is None or not starts[index] - 0.19 <= onset <= ends[index] + 0.13:
                onset = min(max(starts[index], word.start_s), ends[index])
            onset = min(clip_end, max(previous_start, onset))
            end = min(clip_end, max(onset + 0.06, word.end_s))
            item.setdefault("syllables", []).append({
                "text": word.text, "source_start_s": round(onset, 5),
                "source_end_s": round(end, 5), "uncertain": uncertain,
            })
            previous_start = onset
        previous = index

    return {"language": language, "items": items, "dropped": dropped}


def recognize_lyrics(
    score: dict, original: Path, *, chinese: bool = False, read_vocals: Callable[[], np.ndarray] | None = None,
) -> dict:
    with RECOGNIZE_LOCK:
        started = perf_counter()
        model = load_model()
        audio = read_voice(original, read_vocals)
        prepared = perf_counter()
        windows = singing_windows(score)
        if not windows:
            raise LyricsError("这段谱里没有能放歌词的音符。")
        language = "zh"
        if not chinese:
            start, end = max(windows, key=lambda window: window[1] - window[0])
            language, _, _ = model.detect_language(audio=audio[round(start * ASR_RATE):round(end * ASR_RATE)])
        if language in CHINESE and mandarin_ready():
            timing = load_timing_model() if timing_ready() else None
            words = mandarin_words(model, audio, windows, timing=timing)
            result = align_lyrics(score, words, language, forced_alignment=True)
            engine = "fun-asr-nano"
            alignment = "zipformer" if timing is not None else "whisper"
        else:
            segments, _ = model.transcribe(audio, language=language, task="transcribe", beam_size=5, temperature=0.0,
                                           initial_prompt="简体中文歌词。" if language in CHINESE else None,
                                           word_timestamps=True, condition_on_previous_text=False, vad_filter=False)
            words = (LyricWord(w.start, w.end, w.word, float(w.probability)) for s in segments for w in s.words or ())
            result = align_lyrics(score, words, language)
            engine = "whisper-zh" if language in CHINESE else "whisper"
            alignment = "whisper"
        LOGGER.info("识别歌词耗时 %.2f 秒，模型与音频准备 %.2f 秒。", perf_counter() - started, prepared - started)
    if not result["items"]:
        raise LyricsError("这段没听清歌词。选一段主唱更清楚的地方会更容易识别。")
    return {**result, "engine": engine, "alignment": alignment, "revision": LYRICS_REVISION}
