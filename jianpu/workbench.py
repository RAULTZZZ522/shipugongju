"""Manage imported audio and background transcription jobs for the local app."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory, mkdtemp
from threading import Lock
from time import perf_counter
from typing import BinaryIO, Callable, TypeVar
from uuid import uuid4

import numpy as np
import soundfile as sf

from .analysis import ALGORITHM_VERSION, SeparatedTrack, SongAnalysis
from .chords import CHORD_ALGORITHM_VERSION, ChordError, chart_with_strums, measure_chord, replace_chord, saved_bar_chart
from .guitar import backing_drum_level, guitar_accompaniment, mix_with_drums
from .drums import PATTERNS, custom_plan, render_drums, score_beats, score_grid
from .history import HistoryConflict, HistoryError, PracticeHistory, SavedChordPractice
from .pipeline import SAMPLE_RATE, TranscriptionError, decode_clip, transcribe
from .practice import PracticeError, ScorePractice, cached_wav
from .score import generate_score, score_strums
from .stems import StemCache, saved_excerpt_bounds


SUPPORTED_FORMATS = {".wav": "wav", ".mp3": "mp3", ".m4a": "mov", ".flac": "flac", ".ogg": "ogg"}
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
LOGGER = logging.getLogger(__name__)
AudioResult = TypeVar("AudioResult")


class InputError(ValueError):
    """An input problem that can be corrected in the browser."""


@dataclass(frozen=True)
class Song:
    id: str
    name: str
    path: Path
    frames: int
    peaks: list[float]

    def response(self) -> dict:
        return {
            "id": self.id, "name": self.name, "duration_s": self.frames / SAMPLE_RATE,
            "peaks": self.peaks, "audio_url": f"/media/songs/{self.id}.wav",
        }


@dataclass(frozen=True)
class AudioExcerpt:
    path: Path
    frames: int
    first: int
    last: int


@dataclass(frozen=True)
class SelectionChords:
    song: Song
    first: int
    last: int
    chart: dict


@dataclass(frozen=True)
class ChordPractice:
    original: Path
    saved: SavedChordPractice

    def response(self, practice_id: str) -> dict:
        return {
            "id": practice_id,
            "song_name": self.saved.song_name,
            "selection": {"start_s": self.saved.start_s, "end_s": self.saved.end_s},
            "original_url": f"/media/selection/chords/{practice_id}.wav",
            "accompaniment_url": f"/media/selection/chords/{practice_id}/accompaniment.wav",
        }


@dataclass
class Job:
    id: str
    song: Song
    start_frame: int
    end_frame: int
    stages: list[str] = field(default_factory=lambda: ["queued"])
    error: str | None = None
    timings_s: dict | None = None
    instrumental: bool = False
    percent: int = 0
    window: tuple[int, int] | None = None

    def report(self, stage: str, index: int = 0, total: int = 1, fraction: float = 0) -> None:
        # Percent is a weighted share of completed work, never a wall-clock timer.
        # Vocal separation and pitch tracking alternate within each 32 s window.
        self.window = None
        if stage in ("separate", "transcribe"):
            part = 0.8 * fraction if stage == "separate" else 0.8
            value = 4 + 56 * (index + part) / total
            self.window = (index + 1, total)
        elif stage == "features":
            start = 4 if self.instrumental else 67
            value = start + (86 - start) * (index + fraction) / total
            self.window = (index + 1, total)
        else:
            value = {"decode": 2, "rhythm": 60, "score": 64, "chords": 86, "drums": 91,
                     "render": 95, "finalize": 98, "complete": 100}.get(stage, self.percent)
        self.percent = max(self.percent, int(value))
        if self.state != stage:
            self.stages.append(stage)

    @property
    def state(self) -> str:
        return self.stages[-1]

    @property
    def start_s(self) -> float:
        return self.start_frame / SAMPLE_RATE

    @property
    def end_s(self) -> float:
        return self.end_frame / SAMPLE_RATE

    def response(self) -> dict:
        return {
            "id": self.id, "song_id": self.song.id, "state": self.state, "stages": list(self.stages),
            "selection": {"start_s": self.start_s, "end_s": self.end_s},
            "error": self.error, "timings_s": self.timings_s, "instrumental": self.instrumental,
            "percent": 100 if self.state == "complete" else self.percent, "window": self.window,
        }


def waveform(path: Path, frames: int) -> list[float]:
    edges = np.linspace(0, frames, min(600, frames) + 1, dtype=int)
    peaks = []
    with sf.SoundFile(path) as sound:
        for left, right in zip(edges, edges[1:]):
            block = sound.read(int(right - left), dtype="float32")
            peaks.append(round(float(np.abs(block).max()), 4))
    return peaks


class Workbench:
    def __init__(self, directory: Path, history_directory: Path | None = None):
        self.root = directory
        self.history = PracticeHistory(history_directory or directory / "history")
        self.songs: dict[str, Song] = {}
        self.jobs: dict[str, Job] = {}
        self.practices: dict[str, ScorePractice | ChordPractice] = {}
        self.selection_chords: dict[str, SelectionChords] = {}
        self.analyses: OrderedDict[Path, SongAnalysis] = OrderedDict()
        self.stem_cache = StemCache()
        self.lock = Lock()
        self.selection_guitar_lock = Lock()
        self.drum_render_lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jianpu")
        (directory / "songs").mkdir()
        (directory / "jobs").mkdir()

    def close(self) -> None:
        self.worker.shutdown(wait=True, cancel_futures=True)

    def import_song(self, name: str, body: BinaryIO, size: int) -> Song:
        name = name.replace("\\", "/").rsplit("/", 1)[-1]
        extension = Path(name).suffix.lower()
        if extension not in SUPPORTED_FORMATS:
            raise InputError("请选择 WAV、MP3、M4A、FLAC 或 OGG 格式的音频。")
        if not 0 < size <= MAX_UPLOAD_BYTES:
            raise InputError("请选择大于 0 且不超过 256 MB 的音频文件。")

        fingerprint = hashlib.sha256(name.encode("utf-8") + b"\0")
        with TemporaryDirectory(prefix="import-", dir=self.root) as temp:
            source = Path(temp) / f"upload{extension}"
            remaining = size
            with source.open("wb") as file:
                while remaining:
                    chunk = body.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise InputError("歌曲传输中断。请重新选择文件。")
                    file.write(chunk)
                    fingerprint.update(chunk)
                    remaining -= len(chunk)
            song_id = fingerprint.hexdigest()
            cached = self.get_song(song_id)
            if cached is not None:
                return cached

            decoded = Path(temp) / "preview.wav"
            try:
                decode_clip(source, 0, None, decoded, None, input_format=SUPPORTED_FORMATS[extension])
                info = sf.info(decoded)
            except (TranscriptionError, sf.LibsndfileError) as error:
                raise InputError("无法读取这首歌。请确认文件能正常播放，或选择另一份音频。") from error
            if info.frames <= 0:
                raise InputError("这份文件没有可播放的音频。请选择另一首歌。")
            peaks = waveform(decoded, info.frames)
            destination = self.root / "songs" / f"{song_id}.wav"
            with self.lock:
                if song_id not in self.songs:
                    decoded.rename(destination)
                    self.songs[song_id] = Song(song_id, name, destination, info.frames, peaks)
                return self.songs[song_id]

    def get_song(self, song_id: str) -> Song | None:
        with self.lock:
            return self.songs.get(song_id)

    def selection_frames(self, song: Song, start_s, end_s) -> tuple[int, int]:
        if any(
            type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value))
            for value in (start_s, end_s)
        ):
            raise InputError("请输入有效的起点和终点。")
        duration = song.frames / SAMPLE_RATE
        if not (0 <= start_s <= duration and 0 <= end_s <= duration):
            raise InputError("起点和终点须在歌曲时长内。")
        start_frame, end_frame = round(start_s * SAMPLE_RATE), round(end_s * SAMPLE_RATE)
        if end_frame <= start_frame:
            raise InputError("选段为空。请把终点移到起点之后。")
        return start_frame, end_frame

    def submit(self, song: Song, start_s, end_s, *, instrumental: bool = False) -> dict:
        start_frame, end_frame = self.selection_frames(song, start_s, end_s)
        version = f"chords:{CHORD_ALGORITHM_VERSION}" if instrumental else ALGORITHM_VERSION
        identity = f"{song.id}:{start_frame}:{end_frame}:{version}"
        job_id = hashlib.sha256(identity.encode("ascii")).hexdigest()
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job.state == "failed":
                try:
                    saved = isinstance(self._open_practice(job_id), ChordPractice if instrumental else ScorePractice)
                except HistoryError:
                    LOGGER.warning("Could not look up a saved practice before transcription")
                    saved = False
                saved = saved or (instrumental and job_id in self.selection_chords)
                stages = ["complete"] if saved else ["queued"]
                job = Job(job_id, song, start_frame, end_frame, stages=stages, instrumental=instrumental)
                self.jobs[job_id] = job
                if not saved:
                    self.worker.submit(self.run_job, job)
            return job.response()

    def identify_selection_chords(self, song: Song, start_s, end_s) -> dict:
        first, last = self.selection_frames(song, start_s, end_s)
        identity = f"{song.id}:{first}:{last}:chords:{CHORD_ALGORITHM_VERSION}"
        practice_id = hashlib.sha256(identity.encode("ascii")).hexdigest()
        result = self.selection_result(practice_id)
        if result is not None:
            return result
        chart = self.chord_chart(AudioExcerpt(song.path, song.frames, first, last))
        with self.lock:
            self.selection_chords.setdefault(practice_id, SelectionChords(song, first, last, chart))
        return self.selection_result(practice_id)

    def selection_result(self, practice_id: str) -> dict | None:
        # Saved chord edits and drum settings take precedence over the original analysis.
        saved = self.chord_practice_response(practice_id)
        if saved is not None:
            return saved
        with self.lock:
            result = self.selection_chords.get(practice_id)
        if result is None:
            return None
        return {
            **result.chart, "id": practice_id,
            "accompaniment_url": f"/media/selection/chords/{practice_id}/accompaniment.wav",
        }

    def change_selection_chord(self, practice_id: str, number: int, symbol: str, expected: str, *, saved: bool) -> dict:
        if saved and self.chord_practice_response(practice_id) is None:
            raise InputError("找不到这条伴奏练习。")
        with self.lock:
            selection = self.selection_chords.get(practice_id)
            practice = self.practices.get(practice_id)
            if saved:
                if not isinstance(practice, ChordPractice):
                    raise InputError("找不到这条伴奏练习。")
                chart = practice.saved.chords
            elif selection is not None:
                chart = selection.chart
            else:
                raise InputError("请先生成伴奏。")
            updated = replace_chord(chart, number, symbol)
            if measure_chord(chart["measures"][number - 1]) != expected:
                raise HistoryConflict("这个小节已修改，请重新打开练习。")
            if saved:
                if not self.history.update_chord_chart(practice_id, updated):
                    raise HistoryConflict("这条伴奏练习已删除。")
                practice = ChordPractice(practice.original, replace(practice.saved, chords=updated))
                self.practices[practice_id] = practice
            if selection is not None:
                self.selection_chords[practice_id] = replace(selection, chart=updated)
            if saved:
                return {**practice.response(practice_id), "chords": updated}
            return {**updated, "id": practice_id}

    def save_selection_chords(self, practice_id: str, drum_settings: dict | None = None) -> None:
        with self.lock:
            result = self.selection_chords.get(practice_id)
        if result is None:
            raise InputError("请先识别这段伴奏和弦，再保存。")
        saved = SavedChordPractice(
            result.song.name, result.first / SAMPLE_RATE, result.last / SAMPLE_RATE, result.chart,
        )
        try:
            with TemporaryDirectory(prefix="chord-clip-", dir=self.root) as directory:
                original = Path(directory) / "original.wav"
                frames = result.last - result.first
                with sf.SoundFile(result.song.path) as source, sf.SoundFile(
                    original, "w", samplerate=SAMPLE_RATE, channels=source.channels, subtype="PCM_16",
                ) as target:
                    source.seek(result.first)
                    for block in source.blocks(blocksize=64 * 1024, frames=frames, dtype="int16"):
                        target.write(block)
                    if target.tell() != frames:
                        raise HistoryError("原音选段写入不完整，请重试。")
                with self.lock:
                    self.history.save_chord_practice(practice_id, saved, original, drum_settings)
                    existing = self.practices.get(practice_id)
                    if isinstance(existing, ChordPractice):
                        self.practices[practice_id] = ChordPractice(existing.original, saved)
        except (OSError, sf.LibsndfileError) as error:
            raise HistoryError("无法保存原音选段。") from error

    def get_chord_practice(self, practice_id: str) -> ChordPractice | None:
        with self.lock:
            if practice_id in self.jobs and not self.jobs[practice_id].instrumental:
                return None
            practice = self._open_practice(practice_id)
            return practice if isinstance(practice, ChordPractice) else None

    def chord_practice_response(self, practice_id: str, *, drums: bool = False, grid: bool = False) -> dict | None:
        practice = self.get_chord_practice(practice_id)
        if practice is None:
            return None
        saved = practice.saved
        current_chart = saved.chords.get("algorithm_version") == CHORD_ALGORITHM_VERSION
        chart = saved.chords
        if not (current_chart and chart.get("strums")):
            try:
                excerpt = self.practice_excerpt(practice_id, practice.original, saved.start_s, saved.end_s)
                if current_chart:
                    bars = self.audio_operation("恢复小节拍点", excerpt,
                                                lambda analysis: analysis.selection_bar_grid(excerpt.first, excerpt.last))
                    chart = chart_with_strums(chart, bars, excerpt.last - excerpt.first)
                else:
                    chart = self.chord_chart(excerpt)
            except (ChordError, PracticeError) as error:
                if not chart.get("measures"):
                    return {**practice.response(practice_id), "chords": None, "chord_error": str(error)}
                frames = round((saved.end_s - saved.start_s) * SAMPLE_RATE)
                chart = saved_bar_chart(chart, frames)

        # Upgrade the first time the listener requests drums. Simply opening a
        # saved chart or playing its dry guitar doesn't require percussion analysis.
        previous = chart.get("drum_plan", {})
        if chart.get("strums") and ((drums and not previous) or (grid and "grid" not in previous)):
            excerpt = self.practice_excerpt(practice_id, practice.original, saved.start_s, saved.end_s)
            plan = self.audio_operation("恢复选段鼓点", excerpt, lambda analysis: analysis.selection_drum_plan(
                excerpt.first, excerpt.last, chart["strums"],
            ))
            chart = {**chart, "drum_plan": {**plan, **previous}}
        if chart is saved.chords:
            return {**practice.response(practice_id), "chords": chart}
        with self.lock:
            current = self.practices.get(practice_id)
            if current is practice:
                if not self.history.update_chord_chart(practice_id, chart):
                    return None
                current = ChordPractice(practice.original, replace(saved, chords=chart))
                self.practices[practice_id] = current
            if isinstance(current, ChordPractice):
                return {**current.response(practice_id), "chords": current.saved.chords}
        return None

    def chord_chart(self, excerpt: AudioExcerpt, score: dict | None = None) -> dict:
        return self.audio_operation(
            "按小节识别吉他和弦", excerpt,
            lambda analysis: analysis.chords(excerpt.first, excerpt.last, score=score),
        )

    def practice_excerpt(self, practice_id: str, original: Path, start_s: float, end_s: float) -> AudioExcerpt:
        with self.lock:
            job = self.jobs.get(practice_id)
            selection = self.selection_chords.get(practice_id)
        if job is not None:
            return AudioExcerpt(job.song.path, job.song.frames, job.start_frame, job.end_frame)
        if selection is not None:
            return AudioExcerpt(selection.song.path, selection.song.frames, selection.first, selection.last)
        try:
            frames, last = saved_excerpt_bounds(original, start_s, end_s)
        except TranscriptionError as error:
            raise PracticeError(str(error)) from error
        return AudioExcerpt(original, frames, 0, last)

    def practice_chords(self, practice_id: str, original: Path, score: dict) -> dict:
        segment = score["segment"]
        try:
            excerpt = self.practice_excerpt(practice_id, original, segment["start_s"], segment["end_s"])
        except PracticeError as error:
            raise ChordError(str(error)) from error
        return self.chord_chart(excerpt, score)

    def practice_track(
        self, practice_id: str, original: Path, start_s: float, end_s: float, *, vocals: bool,
    ) -> np.ndarray:
        excerpt = self.practice_excerpt(practice_id, original, start_s, end_s)
        return self.separated_track(excerpt, source="vocals" if vocals else "accompaniment")

    def selection_guitar(self, practice_id: str, *, saved: bool, drums: bool = False) -> Path | None:
        if saved:
            response = self.chord_practice_response(practice_id, drums=drums)
            chart = response.get("chords") if response else None
        else:
            with self.lock:
                selection = self.selection_chords.get(practice_id)
                chart = selection.chart if selection else {}
        if not chart or not chart.get("strums"):
            return None
        spans = chart["strums"]
        digest = hashlib.sha256(json.dumps(spans).encode("ascii")).hexdigest()
        with self.selection_guitar_lock:
            guitar = cached_wav(self.root / f"guitar-{digest}.wav", lambda: guitar_accompaniment(spans))
        if not drums:
            return guitar
        # Identical chord spans can share the dry guitar, but each recording has its own drums.
        plan = chart.get("drum_plan")
        if plan and plan["mode"] == "quiet":
            return guitar
        arrangement = hashlib.sha256(json.dumps([practice_id, digest, plan]).encode("ascii")).hexdigest()
        path = self.root / f"guitar-drums-{arrangement}.wav"
        if path.is_file():
            return path
        excerpt = self.selection_excerpt(practice_id)
        if excerpt is None:
            return None

        def render(analysis: SongAnalysis) -> Path:
            def mix() -> np.ndarray:
                part = plan or analysis.selection_drum_plan(excerpt.first, excerpt.last, spans)
                if part["mode"] == "original":
                    drums_clip = analysis.separated_clip(excerpt.first, excerpt.last, source="drums")
                else:
                    drums_clip = render_drums(part, excerpt.last - excerpt.first)
                return mix_with_drums(sf.read(guitar, dtype="float32")[0], drums_clip)

            return cached_wav(path, mix)

        return self.audio_operation("准备吉他与架子鼓", excerpt, render)

    def selection_percussion(self, practice_id: str, choice: str, saved: bool) -> Path | None:
        if choice not in ("auto", "original", *PATTERNS):
            raise InputError("请选择可用的配鼓方式。")
        if choice == "original":
            excerpt = self.selection_excerpt(practice_id)
            return self.percussion(practice_id, excerpt, {}, choice) if excerpt else None
        if saved:
            response = self.chord_practice_response(practice_id, drums=True, grid=choice in PATTERNS)
            chart = response.get("chords") if response else None
        else:
            with self.lock:
                selection = self.selection_chords.get(practice_id)
                chart = selection.chart if selection else None
        if not chart or not chart.get("strums"):
            return None
        plan = chart["drum_plan"]
        excerpt = self.selection_excerpt(practice_id)
        if excerpt is None:
            return None
        return self.percussion(practice_id, excerpt, plan, choice)

    def score_drums(self, practice: ScorePractice, choice: str | None = None) -> dict | Path:
        if choice is not None and choice not in ("auto", "original", *PATTERNS):
            raise InputError("请选择可用的配鼓方式。")
        score = practice.score_with_chords().score
        segment = score["segment"]
        excerpt = self.practice_excerpt(practice.id, practice.original, segment["start_s"], segment["end_s"])
        if choice == "original":
            return self.percussion(practice.id, excerpt, {}, choice)
        plan = score.get("drum_plan")
        if not plan:
            spans = score_strums(score)
            grid = score_grid(score, spans)
            if choice in PATTERNS:
                plan = {"mode": "quiet", "grid": grid}
            else:
                with practice.drum_lock:
                    plan = practice.view().score.get("drum_plan")
                    if not plan:
                        plan = self.audio_operation("恢复简谱鼓点", excerpt, lambda analysis: analysis.selection_drum_plan(
                            excerpt.first, excerpt.last, spans, beats=score_beats(score, excerpt.first)))
                        plan["grid"] = grid
                        practice.update_drums(plan=plan)
        if choice is None:
            return plan
        return self.percussion(practice.id, excerpt, plan, choice)

    def percussion(self, practice_id: str, excerpt: AudioExcerpt, plan: dict, choice: str) -> Path:
        kind = plan["mode"] if choice == "auto" else choice
        # The automatic recommendation is not an availability check. Manual
        # playback can always request the isolated drum stem, including breaks.
        key = [practice_id, kind] if kind == "original" else [practice_id, kind, plan]
        digest = hashlib.sha256(json.dumps(key).encode("ascii")).hexdigest()
        path = self.root / f"drums-{digest}.wav"
        if path.is_file():
            return path

        if kind == "original":
            def render(analysis):
                return cached_wav(path, lambda: backing_drum_level(
                    analysis.separated_clip(excerpt.first, excerpt.last, source="drums")))
            try:
                return self.audio_operation("准备原鼓", excerpt, render)
            except (OSError, RuntimeError, ImportError, TranscriptionError) as error:
                LOGGER.warning("无法恢复原鼓", exc_info=True)
                raise PracticeError("无法提取原鼓，请检查原音和分轨模型，或切换到自选鼓型。") from error

        # Manual patterns need no separation. Keep them responsive during legacy analysis.
        with self.drum_render_lock:
            pattern = custom_plan(plan["grid"], kind) if kind in PATTERNS else plan
            return cached_wav(path, lambda: backing_drum_level(
                render_drums(pattern, excerpt.last - excerpt.first)))

    def selection_excerpt(self, practice_id: str) -> AudioExcerpt | None:
        with self.lock:
            selection = self.selection_chords.get(practice_id)
        if selection is not None:
            return AudioExcerpt(selection.song.path, selection.song.frames, selection.first, selection.last)
        practice = self.get_chord_practice(practice_id)
        if practice is None:
            return None
        saved = practice.saved
        return self.practice_excerpt(practice_id, practice.original, saved.start_s, saved.end_s)

    def selection_accompaniment(self, practice_id: str) -> np.ndarray | None:
        excerpt = self.selection_excerpt(practice_id)
        return self.separated_track(excerpt, source="accompaniment") if excerpt else None

    def separated_track(self, excerpt: AudioExcerpt, *, source: SeparatedTrack) -> np.ndarray:
        try:
            return self.audio_operation(
                "准备歌词音频" if source == "vocals" else "准备伴奏音频", excerpt,
                lambda analysis: analysis.separated_clip(excerpt.first, excerpt.last, source=source),
            )
        except Exception as error:
            LOGGER.warning("Could not prepare a separated audio track", exc_info=True)
            raise PracticeError("无法分离练习的音轨。请确认分轨模型可用后重试。") from error

    def audio_operation(
        self, label: str, excerpt: AudioExcerpt, operation: Callable[[SongAnalysis], AudioResult],
    ) -> AudioResult:
        def run() -> AudioResult:
            with self.measure_audio(label):
                return operation(self.audio_analysis(excerpt.path, excerpt.frames))

        return self.worker.submit(run).result()

    @contextmanager
    def measure_audio(self, label: str):
        cache = self.stem_cache
        runs, hits, seconds = cache.runs, cache.hits, cache.seconds
        started = perf_counter()
        try:
            yield
        finally:
            LOGGER.info(
                "%s耗时 %.2f 秒，分轨 %d 次（%.2f 秒），复用 %d 个窗口，分轨缓存 %.1f MiB。",
                label, perf_counter() - started, cache.runs - runs, cache.seconds - seconds,
                cache.hits - hits, cache.size_bytes / 1024**2,
            )

    def audio_analysis(self, path: Path, frames: int) -> SongAnalysis:
        # All uses of the song cache run on the same worker.
        analysis = self.analyses.get(path)
        if analysis is None:
            analysis = SongAnalysis(path, frames, stem_cache=self.stem_cache)
            self.analyses[path] = analysis
            if len(self.analyses) > 2:
                self.analyses.popitem(last=False)
        else:
            self.analyses.move_to_end(path)
        return analysis

    def job_response(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return job.response() if job is not None else None

    def completed_path(self, job_id: str) -> Path | None:
        with self.lock:
            job = self.jobs.get(job_id)
            practice = self.practices.get(job_id)
            if job is not None and job.state == "complete" and isinstance(practice, ScorePractice):
                return practice.score_dir.parent
            return None

    def get_practice(self, job_id: str) -> ScorePractice | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is not None and job.state not in ("complete", "failed"):
                return None
            practice = self._open_practice(job_id)
            return practice if isinstance(practice, ScorePractice) else None

    def delete_practice(self, job_id: str, saved_at: str) -> None:
        with self.lock:
            practice = self.practices.get(job_id)
            removed = (practice.delete_saved(saved_at) if isinstance(practice, ScorePractice)
                       else self.history.delete(job_id, saved_at))
            if removed or isinstance(practice, ChordPractice):
                self.practices.pop(job_id, None)
                self.jobs.pop(job_id, None)
                self.selection_chords.pop(job_id, None)

    def _open_practice(self, job_id: str) -> ScorePractice | ChordPractice | None:
        if job_id in self.practices:
            return self.practices[job_id]
        destination = Path(mkdtemp(prefix="practice-", dir=self.root / "jobs"))
        try:
            # Requests hold the workbench lock until the practice's audio is ready.
            source = destination / "recognition" / "original.wav"
            source.parent.mkdir(parents=True)
            saved = self.history.restore(job_id, source)
            if saved is None:
                return None
            if isinstance(saved, SavedChordPractice):
                practice = ChordPractice(source, saved)
            else:
                practice = ScorePractice(
                    destination, self.history, job_id, saved=saved,
                    analyze_accompaniment=lambda score: self.practice_chords(job_id, source, score),
                )
                practice.render_audio()
            self.practices[job_id] = practice
            return practice
        finally:
            if job_id not in self.practices:
                rmtree(destination)

    def advance(self, job: Job, stage: str, index: int = 0, total: int = 1, fraction: float = 0,
                *, error: str | None = None, timings_s: dict | None = None) -> None:
        with self.lock:
            job.error = error
            job.timings_s = timings_s
            job.report(stage, index, total, fraction)

    def run_job(self, job: Job) -> None:
        started = perf_counter()

        def report(stage, *args):
            self.advance(job, stage, *args)

        # An active audio response can still hold a file from a deleted practice.
        destination = self.root / "jobs" / uuid4().hex
        try:
            analysis = self.audio_analysis(job.song.path, job.song.frames)
            if job.instrumental:
                with self.measure_audio("生成伴奏"):
                    chart = analysis.chords(job.start_frame, job.end_frame, progress=report)
                with self.lock:
                    self.selection_chords.setdefault(job.id, SelectionChords(
                        job.song, job.start_frame, job.end_frame, chart))
                self.advance(job, "complete", timings_s={"total": round(perf_counter() - started, 3)})
                return
            with self.measure_audio("生成简谱"), TemporaryDirectory(prefix="working-", dir=destination.parent) as temp:
                transcription = Path(temp) / "transcription"
                staging = Path(temp) / "result"
                recognition = transcribe(
                    job.song.path, job.start_s, job.end_s, transcription,
                    source_name=job.song.name, progress=report, window_progress=report,
                    analysis=analysis, diagnostics=False,
                )
                self.advance(job, "score")
                score_started = perf_counter()
                generate_score(
                    transcription / "result.json", staging / "score",
                    analyze_accompaniment=lambda score: analysis.chords(
                        job.start_frame, job.end_frame, score=score, progress=report),
                    progress=report,
                )
                score_time = perf_counter() - score_started
                retained = staging / "recognition"
                retained.mkdir()
                for name in ("original.wav", "result.json"):
                    (transcription / name).rename(retained / name)
                staging.rename(destination)
            report("finalize")
            practice = ScorePractice(destination, self.history, job.id)
            with self.lock:
                if self.jobs.get(job.id) is not job:
                    return
                self.practices[job.id] = practice
            practice.save()
            timings = {
                **recognition["timings_s"], "score": round(score_time, 3),
                "total": round(perf_counter() - started, 3),
            }
            LOGGER.info("简谱各阶段耗时（秒） %s", timings)
            self.advance(job, "complete", timings_s=timings)
        except (TranscriptionError, ValueError) as error:
            self.advance(job, "failed", error=str(error))
        except Exception:
            LOGGER.exception("Unexpected error in local transcription")
            self.advance(job, "failed", error="本机生成谱面时出错。请查看启动窗口，或更换选段后重试。")
