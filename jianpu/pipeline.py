from __future__ import annotations

import csv
import json
import math
import os
import subprocess
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Callable

from .melody import pick_melody, synthesize

if TYPE_CHECKING:
    import numpy as np
    from .analysis import SongAnalysis


SAMPLE_RATE = 44100
DEMUCS_MODEL = "htdemucs"
DEMUCS_MODEL_REVISION = "955717e8"
MODEL_CACHE = Path(__file__).resolve().parents[1] / ".cache" / "torch" / "hub"
SEPARATION_LOCK = Lock()


class TranscriptionError(Exception):
    """A problem the CLI can explain without printing a traceback."""


def decode_clip(
    source: Path, start_s: float, duration_s: float | None, target: Path, ffmpeg: Path | None,
    *, input_format: str | None = None,
):
    try:
        if ffmpeg is None:
            from imageio_ffmpeg import get_ffmpeg_exe

            executable = get_ffmpeg_exe()
        else:
            executable = str(ffmpeg.resolve())
    except (ImportError, RuntimeError, OSError) as error:
        raise TranscriptionError("无法启动 FFmpeg。请按 README 安装依赖，或用 --ffmpeg 指定路径。") from error

    command = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
        "-ss", f"{start_s:.9f}",
    ]
    if input_format is not None:
        command.extend(("-f", input_format, "-protocol_whitelist", "file,pipe"))
    command.extend(("-i", str(source)))
    if duration_s is not None:
        command.extend(("-t", f"{duration_s:.9f}"))
    command.extend(("-map", "0:a:0", "-ac", "2", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(target)))
    try:
        process = subprocess.run(command, capture_output=True, check=False)
    except OSError as error:
        raise TranscriptionError("无法运行 FFmpeg。请检查 --ffmpeg 路径或按 README 安装依赖。") from error
    if process.returncode:
        details = process.stderr.decode("utf-8", errors="replace").strip().splitlines()
        suffix = f" FFmpeg 提示 {details[-1]}" if details else ""
        raise TranscriptionError(f"无法读取该文件的音频。请检查文件是否能正常播放。{suffix}")


@lru_cache(maxsize=1)
def load_vocal_model():
    import torch
    from demucs.pretrained import get_model

    torch.hub.set_dir(str(MODEL_CACHE))
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = get_model(DEMUCS_MODEL).eval()
    if model.samplerate != SAMPLE_RATE:
        raise RuntimeError(f"模型要求 {model.samplerate} Hz 音频。")
    return model


def separate_stems(mix: np.ndarray, sources: tuple[str, ...], *,
                   progress: Callable[[float], None] | None = None) -> tuple[np.ndarray, ...]:
    import torch
    from demucs.apply import apply_model

    with SEPARATION_LOCK, torch.inference_mode():
        model = load_vocal_model()
        wave = torch.from_numpy(mix.T.copy())
        if wave.shape[0] == 1:
            wave = wave.repeat(model.audio_channels, 1)
        mono = wave.mean(dim=0)
        center = mono.mean()
        scale = mono.std(unbiased=False)
        if scale < 1e-7:
            scale = wave.std(unbiased=False).clamp_min(1e-7)
        normalized = (wave - center) / scale
        pool = None
        if progress:
            from demucs.utils import DummyPoolExecutor

            # Keep Demucs' serial inference. It submits every chunk before collecting
            # the results, so each completed chunk has a known fraction of its pass.
            class ProgressPool(DummyPoolExecutor):
                submitted = completed = passes = 0

                def submit(self, func, *args, **kwargs):
                    if self.completed and self.completed == self.submitted:
                        self.passes += 1
                        self.submitted = self.completed = 0
                    self.submitted += 1

                    def run():
                        result = func(*args, **kwargs)
                        self.completed += 1
                        progress((self.passes + self.completed / self.submitted) / model_count)
                        return result

                    return super().submit(run)

            model_count = len(getattr(model, "models", [model]))
            pool = ProgressPool()
        stems = apply_model(model, normalized[None], device="cpu", shifts=0, progress=False, pool=pool)[0]
        return tuple(
            (stems[model.sources.index(source)] * scale + (center if source == "vocals" else 0)).numpy().T
            for source in sources
        )


def separate_vocals(mix: np.ndarray) -> np.ndarray:
    vocals, = separate_stems(mix, ("vocals",))
    return vocals


def pitch_signal(stereo: np.ndarray) -> np.ndarray:
    """Keep vocals audible when the stereo channels cancel for part of a song."""
    import numpy as np

    if stereo.ndim == 1:
        return stereo
    if stereo.shape[1] == 1:
        return stereo[:, 0]
    mono = stereo.mean(axis=1)
    block = SAMPLE_RATE // 25
    starts = np.arange(0, len(stereo), block)
    energy = np.add.reduceat(stereo ** 2, starts, axis=0)
    combined = np.add.reduceat(mono ** 2, starts)
    lost = combined < 0.12 * energy.max(axis=1)
    if not lost.any():
        return mono
    # Hold one channel across the affected blocks to avoid polarity flips.
    side = int(energy[lost].sum(axis=0).argmax())
    amount = np.interp(np.arange(len(mono)), starts + block / 2, lost).astype(mono.dtype)
    return mono + amount * (stereo[:, side] - mono)


def pitch_model_path() -> Path:
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path

    return build_icassp_2022_model_path(FilenameSuffix.onnx)


@lru_cache(maxsize=1)
def load_pitch_model():
    from basic_pitch.inference import Model

    return Model(pitch_model_path())


def predict_candidates(vocals: Path, *, short_notes: bool = False):
    from basic_pitch.inference import predict

    options = {"minimum_note_length": 70} if short_notes else {}
    _, _, events = predict(vocals, load_pitch_model(), minimum_frequency=65, maximum_frequency=1300, **options)
    return events


def transcribe(
    source: Path, start_s: float, end_s: float, output_dir: Path, *, ffmpeg: Path | None = None,
    source_name: str | None = None, progress: Callable[[str], None] | None = None,
    analysis: SongAnalysis | None = None, stage6: bool = False, diagnostics: bool = True,
    window_progress: Callable[[str, int, int, float], None] | None = None,
) -> dict:
    started = perf_counter()
    if not math.isfinite(start_s) or not math.isfinite(end_s):
        raise TranscriptionError("开始和结束时间都应是有限的秒数。")
    if start_s < 0 or end_s <= start_s:
        raise TranscriptionError("开始时间须大于等于 0，结束时间须晚于开始时间。")
    if end_s - start_s < 1 / SAMPLE_RATE:
        raise TranscriptionError("选段太短，请选一段能听到主唱的音频。")
    source = source.resolve()
    if not source.is_file():
        raise TranscriptionError(f"找不到音频文件 {source}。请检查文件路径。")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise TranscriptionError(f"结果目录已存在 {output_dir}。请为这次识别使用新目录名。")

    try:
        import numpy as np
        import soundfile as sf
    except (ImportError, OSError) as error:
        raise TranscriptionError("音频依赖无法加载。请按 README 准备 .venv-audio 环境。") from error

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    notify = progress or (lambda _stage: None)
    with TemporaryDirectory(prefix=".jianpu-", dir=output_dir.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()

        notify("decode")
        step = perf_counter()
        requested_duration = end_s - start_s
        original = stage / "original.wav"
        try:
            if stage6:
                decode_clip(source, start_s, requested_duration, original, ffmpeg)
                mix, _ = sf.read(original, dtype="float32", always_2d=True)
            else:
                from .analysis import SongAnalysis

                if analysis is None:
                    decoded = Path(temp) / "song.wav"
                    decode_clip(source, 0, None, decoded, ffmpeg)
                    analysis = SongAnalysis(decoded, sf.info(decoded).frames)
                song_duration = analysis.frames / SAMPLE_RATE
                first = round(min(start_s, song_duration) * SAMPLE_RATE)
                last = round(min(end_s, song_duration) * SAMPLE_RATE)
                if last <= first:
                    raise TranscriptionError("所选时间没有音频。请检查开始时间是否在歌曲内。")
                start_s = first / SAMPLE_RATE
                mix = analysis.read(first, last)
                sf.write(original, mix, SAMPLE_RATE, subtype="PCM_16")
        except sf.LibsndfileError as error:
            raise TranscriptionError("无法读到可用音频。请确认选段在歌曲时长以内。") from error
        duration_s = len(mix) / SAMPLE_RATE
        if duration_s == 0:
            raise TranscriptionError("所选时间没有音频。请检查开始时间是否在歌曲内。")
        # Compressed audio can end a few samples before the requested endpoint.
        if duration_s < requested_duration - 0.02:
            raise TranscriptionError("结束时间超出音频范围。请缩短选段后重试。")
        if np.max(np.abs(mix)) < 1e-4:
            raise TranscriptionError("所选片段是静音或声音太小。请选择能听清主唱的部分。")
        timings["decode"] = perf_counter() - step

        step = perf_counter()
        if stage6:
            notify("separate")
            try:
                vocals = separate_vocals(mix)
            except Exception as error:
                raise TranscriptionError(f"人声分离失败（Demucs）。{error}") from error
            vocal_path = stage / "vocals.wav"
            peak = float(np.max(np.abs(vocals)))
            sf.write(vocal_path, vocals / max(1.0, peak), SAMPLE_RATE, subtype="PCM_16")
            timings["separate"] = perf_counter() - step
            notify("transcribe")
            step = perf_counter()
            try:
                events = predict_candidates(vocal_path)
            except Exception as error:
                raise TranscriptionError(f"旋律识别失败（Basic Pitch ONNX）。{error}") from error
            melody = pick_melody(events, duration_s)
            candidate_count, extras = len(events), {}
            timings["transcribe"] = perf_counter() - step
        else:
            from .analysis import ALGORITHM_VERSION

            if analysis is None:
                raise RuntimeError("missing song analysis")
            progress_times = {"separate": 0.0, "transcribe": 0.0}
            current_stage, last_mark = "separate", step
            announced = {current_stage}
            notify(current_stage)

            def mark(next_stage: str) -> None:
                nonlocal current_stage, last_mark
                now = perf_counter()
                progress_times[current_stage] += now - last_mark
                if not window_progress and next_stage not in announced:
                    announced.add(next_stage)
                    notify(next_stage)
                current_stage, last_mark = next_stage, now

            melody, vocals, candidate_count, review, window_info = analysis.melody(
                first, last, Path(temp), mark, diagnostics=diagnostics, progress=window_progress,
            )
            mark("transcribe")
            timings.update(progress_times)
            step = perf_counter()
            notify("rhythm")
            beat_map = analysis.beat_map()
            rhythm = beat_map.selection(start_s, start_s + duration_s)
            timings["rhythm"] = perf_counter() - step
            extras = {
                "algorithm_version": ALGORITHM_VERSION, "analysis": window_info, "melody_review": review,
                "rhythm": asdict(rhythm), "tempo_candidates_bpm": [round(bpm, 2) for bpm in beat_map.alternatives_bpm],
            }
            if vocals is not None:
                sf.write(stage / "vocals.wav", vocals, SAMPLE_RATE, subtype="PCM_16")
        if not melody:
            raise TranscriptionError("选段中找不到清晰的主唱音符。请换一段人声明显的部分。")

        step = perf_counter()
        notes = [note.record(4 if stage6 else 6) for note in melody]
        if diagnostics:
            sf.write(stage / "melody.wav", synthesize(melody, len(mix), SAMPLE_RATE), SAMPLE_RATE, subtype="PCM_16")
            with (stage / "notes.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for note in notes for key in note)))
                writer.writeheader()
                writer.writerows(notes)
        timings["render"] = perf_counter() - step
        timings["total"] = perf_counter() - started
        result = {
            "schema_version": 1,
            "source": source_name or source.name,
            "segment": {
                "start_s": start_s,
                "requested_end_s": end_s,
                "end_s": round(start_s + duration_s, 6),
                "duration_s": round(duration_s, 6),
            },
            "models": {"separation": "Demucs htdemucs (CPU)", "transcription": (
                "Basic Pitch ICASSP 2022 (ONNX CPU)" if stage6 else "Basic Pitch ICASSP 2022 (ONNX CPU) + pYIN"
            )},
            "timings_s": {name: round(seconds, 3) for name, seconds in timings.items()},
            "candidate_count": candidate_count,
            "notes": notes,
            **extras,
        }
        (stage / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(output_dir)

    return result
