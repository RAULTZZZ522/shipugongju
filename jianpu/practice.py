"""Edit, audition, and save the current score."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Callable

import numpy as np
import soundfile as sf

from .history import HistoryConflict, HistoryError, PracticeHistory, SavedPractice
from .notation import numbered_pitch
from .pipeline import SAMPLE_RATE
from .score import score_frame, synthesize_score


LOGGER = logging.getLogger(__name__)


class PracticeError(ValueError):
    """An invalid selection or edit."""


class EditConflict(PracticeError):
    """Another request has already changed the score."""


class PracticeDeleted(PracticeError):
    """The saved practice was removed while a request was in progress."""


@dataclass(frozen=True)
class PracticeSnapshot:
    score: dict
    version: int
    can_undo: bool
    saved_version: int | None
    save_error: str | None
    lyrics: dict | None
    chords: dict | None
    save_revision: int

    @property
    def save_status(self) -> dict:
        return {
            "state": "saved" if self.saved_version == self.version and not self.save_error else "failed",
            "version": self.saved_version,
            "error": self.save_error,
            "revision": self.save_revision,
        }


class ScorePractice:
    def __init__(
        self, result_dir: Path, history: PracticeHistory, practice_id: str,
        *, saved: SavedPractice | None = None, analyze_accompaniment: Callable[[], dict] | None = None,
    ):
        self.score_dir = result_dir / "score"
        self.original = result_dir / "recognition" / "original.wav"
        self.history = history
        self.id = practice_id
        self.score = saved.score if saved else json.loads((self.score_dir / "score.json").read_text(encoding="utf-8"))
        self.version = saved.version if saved else 0
        self.undo_stack = saved.undo_stack if saved else []
        self.lyrics = saved.lyrics if saved else None
        self.lyrics_dirty = False
        self.chords = saved.chords if saved else None
        self.chords_dirty = False
        self.save_revision = 0
        self.saved_version = saved.version if saved else None
        self.save_error: str | None = None
        self.deleted = False
        self.lock = Lock()
        self.chord_lock = Lock()
        self.lyrics_lock = Lock()
        self.analyze_accompaniment = analyze_accompaniment

    def snapshot(self) -> PracticeSnapshot:
        self._check_available()
        return PracticeSnapshot(
            self.score, self.version, bool(self.undo_stack), self.saved_version, self.save_error,
            self.lyrics, self.chords, self.save_revision,
        )

    def view(self) -> PracticeSnapshot:
        with self.lock:
            return self.snapshot()

    def save(self) -> PracticeSnapshot:
        with self.lock:
            self._save()
            return self.snapshot()

    def delete_saved(self, saved_at: str) -> bool:
        with self.lock:
            self.deleted = self.history.delete(self.id, saved_at) or self.saved_version is not None
            return self.deleted

    def _check_available(self) -> None:
        if self.deleted:
            raise PracticeDeleted("这条练习记录已删除。")

    def identify_chords(self, version: int | None = None) -> dict:
        from .chords import chords_on_score, estimate_chord_timeline

        with self.chord_lock:
            snapshot = self.view()
            if version is not None and (type(version) is not int or version != snapshot.version):
                raise EditConflict("谱面已更新。请刷新后识别伴奏和弦。")
            if snapshot.chords is None:
                if self.analyze_accompaniment is None:
                    timeline = estimate_chord_timeline(snapshot.score["segment"], self.original)
                else:
                    timeline = self.analyze_accompaniment()
                with self.lock:
                    self._check_available()
                    self.chords = timeline
                    self.chords_dirty = True
                    self._save()
                    snapshot = self.snapshot()
            return {
                **chords_on_score(snapshot.chords, snapshot.score),
                "version": snapshot.version, "save": snapshot.save_status,
            }

    def identify_lyrics(
        self, *, chinese: bool = False, read_vocals: Callable[[], np.ndarray] | None = None,
    ) -> PracticeSnapshot:
        from .lyrics import CHINESE, LyricsError, lyrics_need_update, recognize_lyrics

        with self.lyrics_lock:
            current = self.view()
            if current.lyrics is not None:
                saved_chinese = current.lyrics.get("language") in CHINESE
                if not lyrics_need_update(current.lyrics) and (not chinese or saved_chinese):
                    return current
                chinese = chinese or saved_chinese
            try:
                lyrics = recognize_lyrics(current.score, self.original, chinese=chinese, read_vocals=read_vocals)
            except LyricsError as error:
                raise PracticeError(str(error)) from error
            with self.lock:
                self._check_available()
                self.lyrics = lyrics
                self.lyrics_dirty = True
                self._save()
                return self.snapshot()

    def _save(self) -> None:
        self._check_available()
        if self.saved_version == self.version and not self.lyrics_dirty and not self.chords_dirty:
            return
        self.save_revision += 1
        try:
            lyrics = self.lyrics if self.lyrics_dirty else None
            chords = self.chords if self.chords_dirty else None
            snapshot = SavedPractice(self.score, self.version, self.undo_stack, lyrics, chords)
            self.history.save(self.id, snapshot, self.original, self.saved_version)
        except HistoryConflict as error:
            self.save_error = str(error) + "当前谱面仍可试听。"
        except HistoryError as error:
            LOGGER.warning("Could not save practice %s: %s", self.id, error.__cause__ or error)
            self.save_error = "当前谱面仍可继续练习。请确认本机有可用空间且保存位置可写，再点「重试保存」。"
        else:
            self.saved_version = self.version
            self.save_error = None
            self.lyrics_dirty = False
            self.chords_dirty = False

    def render_audio(self) -> None:
        self.score_dir.mkdir(exist_ok=True)
        self.write_audio(self.score, self.version)

    def write_audio(self, score: dict, version: int) -> None:
        modes = ("score", "timing") if "default_audition" in score else ("score",)
        with TemporaryDirectory(prefix="edit-", dir=self.score_dir) as temporary:
            moved = []
            try:
                for mode in modes:
                    track = Path(temporary) / f"{mode}.wav"
                    sf.write(track, synthesize_score(score, mode), SAMPLE_RATE, subtype="PCM_16")
                for mode in modes:
                    destination = self.audio_path(version, mode)
                    (Path(temporary) / f"{mode}.wav").rename(destination)
                    moved.append(destination)
            except OSError:
                for destination in moved:
                    destination.unlink()
                raise

    def audio_path(self, version: int, mode: str = "score") -> Path:
        return self.score_dir / (f"{mode}-{version}.wav" if version else f"{mode}.wav")

    def edit(self, version: int, action: str, note_id: str | None) -> PracticeSnapshot:
        with self.lock:
            self._check_available()
            if type(version) is not int or version != self.version:
                raise EditConflict("谱面已更新。请确认当前音高后再操作。")
            if action == "undo":
                if not self.undo_stack:
                    raise PracticeError("暂无可以撤回的改音。")
                note_id, next_midi = self.undo_stack[-1]
            elif action not in ("raise", "lower"):
                raise PracticeError("请选择升高、降低或撤回。")

            notes = self.score["events"]
            note = next((item for item in notes if item.get("id") == note_id and item["kind"] == "note"), None)
            if note is None:
                raise PracticeError("请先点选谱上的一个音符。")
            if action != "undo":
                next_midi = note["midi"] + (1 if action == "raise" else -1)
                if not 0 <= next_midi <= 127:
                    raise PracticeError("这个音已到可调整的音高边界。")

            replacement = {**note, "midi": next_midi, **numbered_pitch(next_midi, self.score["key"]["do_midi"])}
            updated = {**self.score, "events": [replacement if item is note else item for item in notes]}
            next_version = self.version + 1
            self.write_audio(updated, next_version)

            if action == "undo":
                self.undo_stack.pop()
            else:
                self.undo_stack.append((note_id, note["midi"]))
            self.score = updated
            self.version = next_version
            self._save()
            return self.snapshot()

    def score_audio(self, version: int, mode: str = "score") -> Path:
        with self.lock:
            self._check_available()
            path = self.audio_path(version, mode)
            if not 0 <= version <= self.version or not path.is_file():
                raise PracticeError("这个试听版本已失效。请重新打开谱面。")
            return path

    def phrase_audio(self, phrase_id: str, mode: str, version: int) -> BytesIO:
        score = self.view().score
        phrase = next((item for item in score["phrases"] if item["id"] == phrase_id), None)
        if phrase is None:
            raise PracticeError("找不到这句，请重新选择。")
        if mode == "original":
            first, last = source_frames(score, phrase)
            return read_audio_slice(self.original, first, last)
        if mode == "timing":
            first, last = source_frames(score, phrase)
        else:
            first, last = (score_frame(score, phrase[f"{side}_tick"]) for side in ("start", "end"))
        return read_audio_slice(self.score_audio(version, mode), first, last)

    def note_audio(self, note_id: str, version: int, mode: str = "score") -> BytesIO:
        score = self.view().score
        note = next((item for item in score["events"] if item.get("id") == note_id), None)
        if note is None:
            raise PracticeError("找不到这个音，请重新选择。")
        if mode == "timing":
            first, last = source_frames(score, note)
        else:
            start = note["start_tick"]
            first = score_frame(score, start)
            last = score_frame(score, start + note["duration_ticks"])
        return read_audio_slice(self.score_audio(version, mode), first, last)


def source_frames(score: dict, item: dict) -> tuple[int, int]:
    origin = score["segment"]["start_s"]
    return (round((item["source_start_s"] - origin) * SAMPLE_RATE),
            round((item["source_end_s"] - origin) * SAMPLE_RATE))


def read_audio_slice(path: Path, first: int, last: int) -> BytesIO:
    with sf.SoundFile(path) as sound:
        first = max(0, first)
        last = min(sound.frames, last)
        if last <= first:
            raise PracticeError("这一处没有可试听的声音。")
        sound.seek(first)
        audio = sound.read(last - first, dtype="int16")
        rate = sound.samplerate
    return wav_stream(audio, rate)


def wav_stream(audio: np.ndarray, rate: int = SAMPLE_RATE) -> BytesIO:
    stream = BytesIO()
    sf.write(stream, audio, rate, format="WAV", subtype="PCM_16")
    stream.seek(0)
    return stream
