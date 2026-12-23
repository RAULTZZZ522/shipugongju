"""Edit, audition, and save the current score."""

from __future__ import annotations

import hashlib
import json
import logging
from bisect import bisect_right
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Callable

import numpy as np
import soundfile as sf

from .chords import CHORD_ALGORITHM_VERSION, chord_chart, measure_chord, measure_strums, replace_chord, score_harmony, with_harmony
from .guitar import guitar_accompaniment, mix_with_piano
from .history import HistoryConflict, HistoryError, PracticeHistory, SavedPractice
from .notation import numbered_pitch
from .pipeline import SAMPLE_RATE
from .score import note_frames, score_frame, score_guitar, source_frames, synthesize_score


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
    save_revision: int
    audio_version: int
    undo_label: str | None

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
        *, saved: SavedPractice | None = None, analyze_accompaniment: Callable[[dict], dict] | None = None,
    ):
        self.score_dir = result_dir / "score"
        self.original = result_dir / "recognition" / "original.wav"
        self.history = history
        self.id = practice_id
        self.score = saved.score if saved else json.loads((self.score_dir / "score.json").read_text(encoding="utf-8"))
        self.initial_harmony = self.score.get("chord_algorithm_version")
        self.initial_chords = (
            [measure_chord(bar) for bar in self.score["measures"]]
            if not saved and self.initial_harmony == CHORD_ALGORITHM_VERSION else None
        )
        self.harmony_checked = self.initial_harmony == CHORD_ALGORITHM_VERSION
        self.version = saved.version if saved else 0
        self.audio_versions = [(self.version, self.score["events"])]
        self.undo_stack = saved.undo_stack if saved else []
        self.lyrics = saved.lyrics if saved else None
        self.lyrics_dirty = False
        self.chords_dirty = False
        self.save_revision = 0
        self.saved_version = saved.version if saved else None
        self.save_error: str | None = None
        self.deleted = False
        self.lock = Lock()
        self.chord_lock = Lock()
        self.drum_lock = Lock()
        self.backing_lock = Lock()
        self.lyrics_lock = Lock()
        self.analyze_accompaniment = analyze_accompaniment

    def snapshot(self) -> PracticeSnapshot:
        self._check_available()
        last = self.undo_stack[-1] if self.undo_stack else None
        undo_label = None
        if last is not None:
            undo_label = ("撤回换和弦" if isinstance(last, dict) and "chord" in last else
                          "撤回歌词修改" if isinstance(last, dict) and "lyric_text" in last else
                          "撤回歌词移动" if isinstance(last, dict) and "lyric_id" in last else
                          "撤回歌词识别" if isinstance(last, dict) else "撤回改音")
        return PracticeSnapshot(
            self.score, self.version, bool(self.undo_stack), self.saved_version, self.save_error,
            self.lyrics, self.save_revision, self.audio_versions[-1][0], undo_label,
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

    def score_with_chords(self) -> PracticeSnapshot:
        """Upgrade a saved score on first open, retaining concurrent lyric and pitch edits."""
        with self.chord_lock:
            snapshot = self.view()
            if self.harmony_checked:
                return snapshot
            chart = score_harmony(snapshot.score, self.original, self.analyze_accompaniment)
            with self.lock:
                self._check_available()
                self.harmony_checked = True
                bars = self.score["measures"]
                if (chart["basis"] == "melody" and self.score.get("chord_basis") == "accompaniment"
                        and all(bar.get("chords") for bar in bars)):
                    chart = chord_chart(bars, [measure_chord(bar) for bar in bars], "accompaniment")
                self.score = with_harmony(self.score, chart)
                self.chords_dirty = True
                self._save()
                return self.snapshot()

    def update_drums(self, *, plan: dict | None = None, settings: dict | None = None) -> PracticeSnapshot:
        # Merge against the latest score, preserving any intervening lyric or pitch edits.
        with self.lock:
            self._check_available()
            changes = {"drum_plan": plan} if plan is not None else {"drum_settings": settings}
            self.score = {**self.score, **changes}
            self.chords_dirty = True
            self._save()
            return self.snapshot()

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
                if self.lyrics is not current.lyrics:
                    raise EditConflict("歌词已修改。请重新打开谱面后再识别。")
                if current.lyrics is not None:
                    self.undo_stack.append({"lyrics": current.lyrics})
                    self.version += 1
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
            snapshot = SavedPractice(self.score, self.version, self.undo_stack, lyrics)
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

    def _lyric_unit(self, lyric_id: int | None) -> tuple[int, str, str, dict]:
        from .lyrics import placed_syllables

        if self.lyrics is None or type(lyric_id) is not int:
            raise PracticeError("请先点选谱上的一个字。")
        unit = next((unit for unit in placed_syllables(self.lyrics) if unit[0] == lyric_id), None)
        if unit is None:
            raise PracticeError("找不到这个字，请重新选择。")
        return unit

    def _change_lyric(self, lyric_id: int | None, text: str | None, *, undo: bool = False) -> bool:
        index, _, _, syllable = self._lyric_unit(lyric_id)
        key = str(index)
        original = syllable["text"]
        corrections = self.lyrics.get("corrections", {}).copy()
        if not undo:
            if not isinstance(text, str) or not text.strip():
                raise PracticeError("请输入修改后的歌词。")
            text = text.strip()
            if len(text) > 32 or not text.isprintable():
                raise PracticeError("请填写一行歌词，最多 32 个字符。")
            if text == corrections.get(key, original):
                return False
            self.undo_stack.append({"lyric_id": index, "lyric_text": corrections.get(key)})
        if text is None or text == original:
            corrections.pop(key, None)
        else:
            corrections[key] = text
        self.lyrics = self.lyrics.copy()
        if corrections:
            self.lyrics["corrections"] = corrections
        else:
            self.lyrics.pop("corrections", None)
        self.lyrics_dirty = True
        return True

    def _move_lyric(self, lyric_id: int, *, step: int = 0, restore_to: str | None = None) -> None:
        _, original, current, _ = self._lyric_unit(lyric_id)
        notes = [event["id"] for event in self.score["events"] if event["kind"] == "note"]
        if current not in notes:
            raise PracticeError("这个字所在的音符已失效。")
        if restore_to is None:
            target = notes.index(current) + step
            if not 0 <= target < len(notes):
                raise PracticeError("这个字已到谱面边界。")
            destination = notes[target]
            self.undo_stack.append({"lyric_id": lyric_id, "note_id": current})
        else:
            destination = restore_to
        placements = self.lyrics.get("placements", {}).copy()
        if destination == original:
            placements.pop(str(lyric_id), None)
        else:
            placements[str(lyric_id)] = destination
        self.lyrics = {**self.lyrics, "placements": placements}
        self.lyrics_dirty = True

    def edit(self, version: int, action: str, note_id: str | None = None, lyric_id: int | None = None,
             *, number: int | None = None, symbol: str | None = None,
             lyric_text: str | None = None) -> PracticeSnapshot:
        with self.lock:
            self._check_available()
            if type(version) is not int or version != self.version:
                raise EditConflict("谱面已更新。请确认当前音符或歌词后再操作。")
            if action == "undo":
                if not self.undo_stack:
                    raise PracticeError("暂无可以撤回的修改。")
                last = self.undo_stack[-1]
                if isinstance(last, dict):
                    if "chord" in last:
                        self.score = replace_chord(self.score, last["number"], last["chord"])
                    elif "lyric_text" in last:
                        self._change_lyric(last["lyric_id"], last["lyric_text"], undo=True)
                    elif "lyrics" in last:
                        self.lyrics = last["lyrics"]
                        self.lyrics_dirty = True
                    else:
                        self._move_lyric(last["lyric_id"], restore_to=last["note_id"])
                else:
                    self._edit_pitch(last[0], restore_to=last[1])
                self.undo_stack.pop()
            elif action == "chord":
                updated = replace_chord(self.score, number, symbol)
                if updated is self.score:
                    return self.snapshot()
                previous = measure_chord(self.score["measures"][number - 1])
                self.undo_stack.append({"number": number, "chord": previous})
                self.score = updated
            elif action == "lyric-text":
                if not self._change_lyric(lyric_id, lyric_text):
                    return self.snapshot()
            elif action in ("lyric-prev", "lyric-next"):
                self._move_lyric(lyric_id, step=-1 if action == "lyric-prev" else 1)
            elif action in ("raise", "lower"):
                self._edit_pitch(note_id, step=1 if action == "raise" else -1)
            else:
                raise PracticeError("请选择改音、换和弦、修改歌词或撤回。")
            self.version += 1
            self._save()
            return self.snapshot()

    def _edit_pitch(self, note_id: str | None, *, step: int = 0, restore_to: int | None = None) -> None:
        notes = self.score["events"]
        note = next((item for item in notes if item.get("id") == note_id and item["kind"] == "note"), None)
        if note is None:
            raise PracticeError("请先点选谱上的一个音符。")
        pitch = note["midi"] + step if restore_to is None else restore_to
        if not 0 <= pitch <= 127:
            raise PracticeError("这个音已到可调整的音高边界。")
        replacement = {**note, "midi": pitch, **numbered_pitch(pitch, self.score["key"]["do_midi"])}
        updated = {**self.score, "events": [replacement if item is note else item for item in notes]}
        self.write_audio(updated, self.version + 1)
        self.audio_versions.append((self.version + 1, updated["events"]))
        if restore_to is None:
            self.undo_stack.append((note_id, note["midi"]))
        self.score = updated

    def _audio_revision(self, version: int, mode: str) -> tuple[Path, list[dict]]:
        self._check_available()
        index = bisect_right(self.audio_versions, version, key=lambda entry: entry[0]) - 1
        if index < 0 or version > self.version:
            raise PracticeError("这个试听版本已失效。请重新打开谱面。")
        audio_version, events = self.audio_versions[index]
        path = self.audio_path(audio_version, mode)
        if not path.is_file():
            raise PracticeError("这个试听版本已失效。请重新打开谱面。")
        return path, events

    def score_audio(self, version: int, mode: str = "score", arrangement: str = "piano") -> Path:
        with self.lock:
            piano, _ = self._audio_revision(version, mode)
        if arrangement == "piano":
            return piano
        score = self.score_with_chords().score
        symbols = [measure_chord(bar) for bar in score["measures"]]
        # The pre-rendered guitar.wav belongs to the initially generated chart only.
        signature = hashlib.sha256(" ".join(symbols).encode()).hexdigest()[:24]
        backing_name = "guitar" if symbols == self.initial_chords else f"guitar-{signature}"
        with self.backing_lock:
            guitar = cached_wav(self.score_dir / f"{backing_name}.wav", lambda: score_guitar(score))
            if arrangement == "guitar":
                return guitar
            return cached_wav(
                piano.with_stem(f"{piano.stem}-with-{backing_name}"),
                lambda: mix_with_piano(sf.read(piano, dtype="float32")[0], sf.read(guitar, dtype="float32")[0]),
            )

    def piano_clip(self, version: int, mode: str, first: int, last: int) -> np.ndarray:
        with self.lock:
            _, events = self._audio_revision(version, mode)
            score = {**self.score, "events": events}
        clip = synthesize_score(score, mode, bounds=(first, last))
        if not clip.size:
            raise PracticeError("这一处没有可试听的声音。")
        return clip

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
        return wav_stream(self.piano_clip(version, mode, first, last))

    def measure_audio(self, number: int, version: int) -> BytesIO:
        score = self.score_with_chords().score
        measure = next((bar for bar in score["measures"] if bar["number"] == number), None)
        if not measure or not measure.get("chords"):
            raise PracticeError("找不到这个小节的伴奏，请重新打开谱面。")
        start, end = measure["start_tick"], measure["end_tick"]
        first, last = score_frame(score, start), score_frame(score, end)
        if last <= first:
            raise PracticeError("这一小节太短，可以点和弦名试听。")
        piano = self.piano_clip(version, "score", first, last)
        spans = measure_strums(measure, lambda tick: score_frame(score, tick))
        return wav_stream(mix_with_piano(piano, guitar_accompaniment(spans, offset=first)))

    def note_audio(self, note_id: str, version: int, mode: str = "score") -> BytesIO:
        score = self.view().score
        note = next((item for item in score["events"] if item.get("id") == note_id), None)
        if note is None:
            raise PracticeError("找不到这个音，请重新选择。")
        first, last = note_frames(score, note, mode)
        return wav_stream(self.piano_clip(version, mode, first, last))


def cached_wav(path: Path, render: Callable[[], np.ndarray]) -> Path:
    if not path.is_file():
        with TemporaryDirectory(prefix="mix-", dir=path.parent) as directory:
            staged = Path(directory) / "track.wav"
            sf.write(staged, render(), SAMPLE_RATE, subtype="PCM_16")
            staged.replace(path)
    return path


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
