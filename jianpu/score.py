"""Generate a numbered score from a Stage 1 transcription."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import soundfile as sf

from .chords import measure_strums, score_harmony, with_harmony
from .guitar import guitar_accompaniment
from .melody import Note, synthesize
from .notation import build_score
from .pipeline import SAMPLE_RATE
from .rhythm import Rhythm, anchored_time
from .score_preview import render_preview


def load_transcription(result_path: Path) -> tuple[dict, dict, list[Note], Rhythm | None]:
    try:
        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError("无法读取识别结果。请选择阶段 1 输出的 result.json。") from error

    try:
        if result["schema_version"] != 1 or not isinstance(result["source"], str):
            raise ValueError("unsupported transcription")
        segment = {field: float(result["segment"][field]) for field in ("start_s", "end_s", "duration_s")}
        start, end, duration = (segment[field] for field in ("start_s", "end_s", "duration_s"))
        if not (
            all(math.isfinite(value) for value in (start, end, duration))
            and 0 <= start < end and duration > 0
            and math.isclose(end - start, duration, rel_tol=0, abs_tol=2e-6)
        ):
            raise ValueError("invalid segment")
        if not isinstance(result["notes"], list):
            raise ValueError("invalid notes")
        notes = []
        previous_end = 0.0
        for item in result["notes"]:
            note = Note(
                float(item["start_s"]), min(float(item["end_s"]), duration), item["midi"], float(item["strength"]),
                item.get("uncertain", False), item.get("continues_before", False), item.get("continues_after", False),
            )
            if not (
                previous_end <= note.start_s < note.end_s <= duration
                and float(item["end_s"]) <= duration + 0.00005
                and type(note.midi) is int and 0 <= note.midi <= 127 and 0 <= note.strength <= 1
            ):
                raise ValueError("invalid note")
            notes.append(note)
            previous_end = note.end_s
        rhythm = None
        if "rhythm" in result:
            raw = result["rhythm"]
            rhythm = Rhythm(**{field.name: raw[field.name] for field in fields(Rhythm)})
            times = rhythm.beat_times_s
            if not (len(times) >= 2 and all(math.isfinite(time) for time in times)
                    and all(a < b for a, b in zip(times, times[1:]))
                    and rhythm.pulse_s > 0 and rhythm.numerator in (2, 3, 4, 6)
                    and rhythm.denominator in (4, 8) and rhythm.ticks_per_quarter == 4):
                raise ValueError("invalid beat map")
    except (KeyError, OverflowError, TypeError, ValueError) as error:
        raise ValueError("识别结果中的选段或音符格式有误。请重新运行阶段 1。") from error
    return result, segment, notes, rhythm


def score_frame(score: dict, tick: int) -> int:
    grid = score["grid"]
    if "beat_times_s" in grid:
        time = anchored_time(tick, grid["beat_times_s"], grid["first_beat_tick"], grid["pulse_ticks"])
        return round(max(0, min(time, score["segment"]["duration_s"])) * SAMPLE_RATE)
    return round((tick - grid["start_tick"]) * grid["seconds_per_tick"] * SAMPLE_RATE)


def source_frames(score: dict, item: dict) -> tuple[int, int]:
    origin = score["segment"]["start_s"]
    return (round((item["source_start_s"] - origin) * SAMPLE_RATE),
            round((item["source_end_s"] - origin) * SAMPLE_RATE))


def score_strums(score: dict):
    return [span for bar in score["measures"] for span in measure_strums(bar, lambda tick: score_frame(score, tick))]


def score_guitar(score: dict):
    return guitar_accompaniment(score_strums(score))


def note_frames(score: dict, note: dict, mode: str) -> tuple[int, int]:
    if mode == "timing":
        return source_frames(score, note)
    start = note["start_tick"]
    return score_frame(score, start), score_frame(score, start + note["duration_ticks"])


def synthesize_score(score: dict, mode: str = "score", *, bounds: tuple[int, int] | None = None):
    grid = score["grid"]
    frame_count = (round(score["segment"]["duration_s"] * SAMPLE_RATE)
                   if mode == "timing" or "beat_times_s" in grid else score_frame(score, grid["end_tick"]))
    first, last = bounds if bounds is not None else (0, frame_count)
    first, last = max(0, first), min(last, frame_count)
    notes = []
    for event in score["events"]:
        if event["kind"] != "note":
            continue
        start, end = note_frames(score, event, mode)
        if end > first and start < last:
            # Keep the phase of notes already ringing where a clipped preview begins.
            notes.append(Note((start - first) / SAMPLE_RATE, (min(end, last) - first) / SAMPLE_RATE,
                              event["midi"], event["strength"]))
    return synthesize(notes, max(0, last - first), SAMPLE_RATE, ring_out=True)


def click_track(original, sample_rate: int, score: dict):
    import numpy as np

    mixed = original.copy() * 0.82
    start = score["segment"]["start_s"]
    downbeats = set(score["meter"].get("downbeat_times_source_s", []))
    for beat in score["tempo"].get("beat_times_source_s", []):
        first = max(0, round((beat - start) * sample_rate))
        length = min(round(sample_rate * 0.046), len(mixed) - first)
        if length <= 0:
            continue
        t = np.arange(length) / sample_rate
        accent = beat in downbeats
        tone = (0.25 if accent else 0.16) * np.sin(2 * np.pi * (1450 if accent else 850) * t)
        click = tone * np.minimum(1, t / 0.003) * np.exp(-t / 0.011) * np.minimum(1, t[::-1] / 0.006)
        mixed[first:first + length] += click[:, None] if original.ndim == 2 else click
    return np.clip(mixed, -1, 1)


def generate_score(
    result_path: Path, output_dir: Path, *, diagnostics: bool = False,
    analyze_accompaniment: Callable[[dict], dict] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    result, segment, notes, rhythm = load_transcription(result_path)
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise ValueError("结果目录已存在，请为这次生成简谱使用新目录名。")

    original = None
    original_rate = None
    original_path = result_path.with_name("original.wav")
    if original_path.is_file():
        try:
            original, original_rate = sf.read(original_path, dtype="float32", always_2d=True)
        except sf.LibsndfileError as error:
            raise ValueError("无法读取同目录的原音选段 original.wav。请检查识别输出文件。") from error
        if abs(len(original) / original_rate - segment["duration_s"]) > 0.03:
            raise ValueError("原音时长与识别结果不符。请使用同一次识别生成的 original.wav 和 result.json。")

    score = build_score(
        result["source"], segment, notes, original, original_rate, rhythm=rhythm,
        algorithm_version=result.get("algorithm_version"), melody_review=result.get("melody_review", ()),
        tempo_candidates=result.get("tempo_candidates_bpm", ()),
    )
    chart = score_harmony(score, original_path if original is not None else None, analyze_accompaniment)
    score = with_harmony(score, chart)
    if progress:
        progress("render")
    audition = synthesize_score(score)
    timing = synthesize_score(score, "timing") if rhythm else None
    guitar = score_guitar(score)
    preview = render_preview(score, audition, SAMPLE_RATE, original, original_rate, timing=timing, guitar=guitar)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".jianpu-score-", dir=output_dir.parent) as temp:
        stage = Path(temp) / "score"
        stage.mkdir()
        sf.write(stage / "score.wav", audition, SAMPLE_RATE, subtype="PCM_16")
        sf.write(stage / "guitar.wav", guitar, SAMPLE_RATE, subtype="PCM_16")
        if timing is not None:
            sf.write(stage / "timing.wav", timing, SAMPLE_RATE, subtype="PCM_16")
        if diagnostics and original is not None and rhythm:
            sf.write(stage / "beats.wav", click_track(original, original_rate, score), original_rate, subtype="PCM_16")
        (stage / "score.json").write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (stage / "score.html").write_text(preview, encoding="utf-8")
        stage.rename(output_dir)
    return score


def main() -> int:
    parser = argparse.ArgumentParser(description="把阶段 1 的识别结果生成数字简谱和试听。")
    parser.add_argument("result", type=Path, help="阶段 1 输出的 result.json")
    parser.add_argument("--out-dir", type=Path, required=True, metavar="目录", help="使用新目录名保存简谱")
    parser.add_argument("--diagnostics", action="store_true", help="额外导出叠加普通拍和小节首拍的原音")
    args = parser.parse_args()

    started = perf_counter()
    try:
        score = generate_score(args.result, args.out_dir, diagnostics=args.diagnostics)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"生成简谱失败。{error}", file=sys.stderr)
        return 1
    count = sum(event["kind"] == "note" for event in score["events"])
    print(f"已生成 {count} 个音符、{len(score['measures'])} 个小节，用时 {perf_counter() - started:.2f} 秒。")
    print(f"打开简谱 {args.out_dir.resolve() / 'score.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
