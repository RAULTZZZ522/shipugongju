"""Manage imported audio and background transcription jobs for the local app."""

from __future__ import annotations

import hashlib
import logging
import math
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory, mkdtemp
from threading import Lock
from time import perf_counter
from typing import BinaryIO, Callable, TypeVar
from uuid import uuid4

import numpy as np
import soundfile as sf

from .analysis import ALGORITHM_VERSION, SongAnalysis
from .chords import CHORD_ALGORITHM_VERSION, ChordError
from .history import HistoryError, PracticeHistory, SavedChordPractice
from .pipeline import SAMPLE_RATE, TranscriptionError, decode_clip, transcribe
from .practice import PracticeError, ScorePractice, read_audio_slice, wav_stream
from .score import generate_score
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
    source_offset_s: float = 0.0


@dataclass(frozen=True)
class SelectionChords:
    song: Song
    first: int
    last: int
    timeline: dict


@dataclass(frozen=True)
class ChordPractice:
    original: Path
    saved: SavedChordPractice

    def response(self, practice_id: str) -> dict:
        return {
            "id": practice_id,
            "song_name": self.saved.song_name,
            "selection": {"start_s": self.saved.start_s, "end_s": self.saved.end_s},
            "chords": self.saved.chords,
            "original_url": f"/media/selection/chords/{practice_id}.wav",
            "accompaniment_url": f"/media/selection/chords/{practice_id}/accompaniment.wav",
            "chord_audio_url": f"/media/selection/chords/{practice_id}",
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
            "error": self.error, "timings_s": self.timings_s,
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

    def submit(self, song: Song, start_s, end_s) -> dict:
        start_frame, end_frame = self.selection_frames(song, start_s, end_s)
        identity = f"{song.id}:{start_frame}:{end_frame}:{ALGORITHM_VERSION}"
        job_id = hashlib.sha256(identity.encode("ascii")).hexdigest()
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job.state == "failed":
                try:
                    saved = isinstance(self._open_practice(job_id), ScorePractice)
                except HistoryError:
                    LOGGER.warning("Could not look up a saved practice before transcription")
                    saved = False
                stages = ["complete"] if saved else ["queued"]
                job = Job(job_id, song, start_frame, end_frame, stages=stages)
                self.jobs[job_id] = job
                if not saved:
                    self.worker.submit(self.run_job, job)
            return job.response()

    def identify_selection_chords(self, song: Song, start_s, end_s) -> dict:
        first, last = self.selection_frames(song, start_s, end_s)
        identity = f"{song.id}:{first}:{last}:chords:{CHORD_ALGORITHM_VERSION}"
        practice_id = hashlib.sha256(identity.encode("ascii")).hexdigest()
        with self.lock:
            result = self.selection_chords.get(practice_id)
        if result is None:
            timeline = self.song_chords(song, first, last)
            with self.lock:
                result = self.selection_chords.setdefault(practice_id, SelectionChords(song, first, last, timeline))
        return {
            **result.timeline, "id": practice_id,
            "accompaniment_url": f"/media/selection/chords/{practice_id}/accompaniment.wav",
            "chord_audio_url": f"/media/selection/chords/{practice_id}",
        }

    def save_selection_chords(self, practice_id: str) -> None:
        with self.lock:
            result = self.selection_chords.get(practice_id)
        if result is None:
            raise InputError("请先识别这段伴奏和弦，再保存。")
        saved = SavedChordPractice(
            result.song.name, result.first / SAMPLE_RATE, result.last / SAMPLE_RATE, result.timeline,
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
                    self.history.save_chord_practice(practice_id, saved, original)
                    existing = self.practices.get(practice_id)
                    if isinstance(existing, ChordPractice):
                        self.practices[practice_id] = ChordPractice(existing.original, saved)
        except (OSError, sf.LibsndfileError) as error:
            raise HistoryError("无法保存原音选段。") from error

    def get_chord_practice(self, practice_id: str) -> ChordPractice | None:
        with self.lock:
            if practice_id in self.jobs:
                return None
            practice = self._open_practice(practice_id)
            return practice if isinstance(practice, ChordPractice) else None

    def song_chords(self, song: Song, first: int, last: int) -> dict:
        return self.chord_timeline(AudioExcerpt(song.path, song.frames, first, last))

    def chord_timeline(self, excerpt: AudioExcerpt) -> dict:
        return self.audio_operation(
            "识别伴奏和弦", excerpt,
            lambda analysis: analysis.chords(excerpt.first, excerpt.last, source_offset_s=excerpt.source_offset_s),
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
        return AudioExcerpt(original, frames, 0, last, start_s)

    def practice_chords(self, practice_id: str, original: Path, start_s: float, end_s: float) -> dict:
        try:
            excerpt = self.practice_excerpt(practice_id, original, start_s, end_s)
        except PracticeError as error:
            raise ChordError(str(error)) from error
        return self.chord_timeline(excerpt)

    def practice_track(
        self, practice_id: str, original: Path, start_s: float, end_s: float, *, vocals: bool,
    ) -> np.ndarray:
        excerpt = self.practice_excerpt(practice_id, original, start_s, end_s)
        return self.separated_track(excerpt, vocals=vocals)

    def selection_chord_source(self, practice_id: str) -> tuple[AudioExcerpt, dict] | None:
        with self.lock:
            selection = self.selection_chords.get(practice_id)
        if selection is not None:
            excerpt = AudioExcerpt(selection.song.path, selection.song.frames, selection.first, selection.last)
            return excerpt, selection.timeline
        practice = self.get_chord_practice(practice_id)
        if practice is None:
            return None
        saved = practice.saved
        return self.practice_excerpt(practice_id, practice.original, saved.start_s, saved.end_s), saved.chords

    def selection_accompaniment(self, practice_id: str) -> np.ndarray | None:
        source = self.selection_chord_source(practice_id)
        return self.separated_track(source[0], vocals=False) if source is not None else None

    def score_chord_audio(self, practice: ScorePractice, index: int, mode: str, radius_ms: int = 0) -> BytesIO:
        snapshot = practice.view()
        if snapshot.chords is None:
            raise PracticeError("请先识别伴奏和弦。")
        segment = snapshot.score["segment"]
        excerpt = self.practice_excerpt(
            practice.id, practice.original, segment["start_s"], segment["end_s"],
        )
        return self.chord_audio(excerpt, snapshot.chords, index, mode, radius_ms)

    def chord_audio(self, excerpt: AudioExcerpt, timeline: dict, index: int, mode: str, radius_ms: int = 0) -> BytesIO:
        segments = timeline["segments"]
        if not 0 <= index < len(segments):
            raise PracticeError("找不到这段和弦，请重新打开练习。")
        segment = segments[index]
        start, end = (
            round((segment[f"source_{side}_s"] - excerpt.source_offset_s) * SAMPLE_RATE)
            for side in ("start", "end")
        )
        if radius_ms:
            radius = round(radius_ms * SAMPLE_RATE / 1000)
            start, end = start - radius, start + radius
        first, last = max(excerpt.first, start), min(excerpt.last, end)
        if last <= first:
            raise PracticeError("这段和弦没有可试听的声音。")
        if mode == "original":
            return read_audio_slice(excerpt.path, first, last)
        clip = replace(excerpt, first=first, last=last)
        return wav_stream(self.separated_track(clip, vocals=False))

    def separated_track(self, excerpt: AudioExcerpt, *, vocals: bool) -> np.ndarray:
        try:
            return self.audio_operation(
                "准备歌词音频" if vocals else "准备伴奏音频", excerpt,
                lambda analysis: analysis.separated_clip(excerpt.first, excerpt.last, vocals=vocals),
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
                start_s, end_s = (saved.score["segment"][key] for key in ("start_s", "end_s"))
                practice = ScorePractice(
                    destination, self.history, job_id, saved=saved,
                    analyze_accompaniment=lambda: self.practice_chords(job_id, source, start_s, end_s),
                )
                practice.render_audio()
            self.practices[job_id] = practice
            return practice
        finally:
            if job_id not in self.practices:
                rmtree(destination)

    def advance(self, job: Job, stage: str, *, error: str | None = None, timings_s: dict | None = None) -> None:
        with self.lock:
            job.error = error
            job.timings_s = timings_s
            job.stages.append(stage)

    def run_job(self, job: Job) -> None:
        started = perf_counter()
        # An active audio response can still hold a file from a deleted practice.
        destination = self.root / "jobs" / uuid4().hex
        try:
            analysis = self.audio_analysis(job.song.path, job.song.frames)
            with self.measure_audio("生成简谱"), TemporaryDirectory(prefix="working-", dir=destination.parent) as temp:
                transcription = Path(temp) / "transcription"
                staging = Path(temp) / "result"
                recognition = transcribe(
                    job.song.path, job.start_s, job.end_s, transcription,
                    source_name=job.song.name, progress=lambda stage: self.advance(job, stage),
                    analysis=analysis, diagnostics=False,
                )
                self.advance(job, "score")
                score_started = perf_counter()
                generate_score(transcription / "result.json", staging / "score")
                score_time = perf_counter() - score_started
                retained = staging / "recognition"
                retained.mkdir()
                for name in ("original.wav", "result.json"):
                    (transcription / name).rename(retained / name)
                staging.rename(destination)
            practice = ScorePractice(
                destination, self.history, job.id,
                analyze_accompaniment=lambda: self.song_chords(job.song, job.start_frame, job.end_frame),
            )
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
            self.advance(job, "failed", error="本机生成简谱时出错。请查看启动窗口，或更换选段后重试。")
