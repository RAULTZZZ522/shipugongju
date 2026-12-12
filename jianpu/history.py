"""Keep saved scores and their original audio excerpts in one local database."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from time import time_ns


SCHEMA = """
CREATE TABLE IF NOT EXISTS practices (
    id TEXT PRIMARY KEY NOT NULL,
    song_name TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    score_json TEXT NOT NULL,
    undo_json TEXT NOT NULL,
    version INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    original_wav BLOB NOT NULL CHECK (length(original_wav) > 44)
)
"""
LYRICS_SCHEMA = """
CREATE TABLE IF NOT EXISTS practice_lyrics (
    practice_id TEXT PRIMARY KEY REFERENCES practices(id) ON DELETE CASCADE,
    lyrics_json TEXT NOT NULL
)
"""
CHORDS_SCHEMA = """
CREATE TABLE IF NOT EXISTS practice_chords (
    practice_id TEXT PRIMARY KEY REFERENCES practices(id) ON DELETE CASCADE,
    chords_json TEXT NOT NULL
)
"""
DRUM_SETTINGS_SCHEMA = """
CREATE TABLE IF NOT EXISTS practice_drum_settings (
    practice_id TEXT PRIMARY KEY REFERENCES practice_chords(practice_id) ON DELETE CASCADE,
    settings_json TEXT NOT NULL
)
"""


class HistoryError(RuntimeError):
    """The local practice database is currently unavailable."""


class HistoryConflict(HistoryError):
    """The database already has a different saved version of this practice."""


@dataclass(frozen=True)
class SavedPractice:
    score: dict
    version: int
    undo_stack: list[tuple[str, int] | dict]
    lyrics: dict | None = None


@dataclass(frozen=True)
class SavedChordPractice:
    song_name: str
    start_s: float
    end_s: float
    chords: dict


class PracticeHistory:
    def __init__(self, directory: Path):
        self.path = directory / "practices.sqlite3"

    @contextmanager
    def connection(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=1.5)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys = ON")
                db.execute(SCHEMA)
                db.execute(LYRICS_SCHEMA)
                db.execute(CHORDS_SCHEMA)
                db.execute(DRUM_SETTINGS_SCHEMA)
                yield db
        except (OSError, sqlite3.Error) as error:
            raise HistoryError("本机练习记录暂时无法读写。") from error

    def entries(self) -> list[dict]:
        with self.connection() as db:
            rows = db.execute("""
                SELECT p.id, p.song_name, p.start_s, p.end_s, p.version, CAST(p.updated_at AS TEXT) AS saved_at,
                       CASE WHEN p.score_json = 'null' THEN 'chords' ELSE 'score' END AS kind,
                       CASE WHEN p.score_json = 'null' THEN
                           CASE WHEN json_valid(c.chords_json) THEN json_extract(c.chords_json, '$.algorithm_version') END
                       ELSE coalesce(CASE WHEN json_valid(p.score_json)
                                          THEN json_extract(p.score_json, '$.algorithm_version') END, 'stage6')
                       END AS algorithm_version
                FROM practices p LEFT JOIN practice_chords c ON c.practice_id = p.id AND p.score_json = 'null'
                ORDER BY p.updated_at DESC, p.id
            """)
            return [dict(row) for row in rows]

    def delete(self, practice_id: str, saved_at: str) -> bool:
        with self.connection() as db:
            cursor = db.execute("DELETE FROM practices WHERE id = ? AND updated_at = ?", (practice_id, saved_at))
            if cursor.rowcount:
                return True
            if db.execute("SELECT 1 FROM practices WHERE id = ?", (practice_id,)).fetchone():
                raise HistoryConflict("这条练习记录已更新，请重新确认后删除。")
            return False

    def restore(self, practice_id: str, original: Path) -> SavedPractice | SavedChordPractice | None:
        with self.connection() as db:
            db.execute("BEGIN")
            row = db.execute("""
                SELECT p.rowid, p.song_name, p.start_s, p.end_s, p.score_json, p.undo_json, p.version,
                       l.lyrics_json, c.chords_json
                FROM practices p
                LEFT JOIN practice_lyrics l ON l.practice_id = p.id
                LEFT JOIN practice_chords c ON c.practice_id = p.id
                WHERE p.id = ?
            """, (practice_id,)).fetchone()
            if row is None:
                return None
            try:
                score = json.loads(row["score_json"])
                undo = [entry if isinstance(entry, dict) else (str(entry[0]), int(entry[1]))
                        for entry in json.loads(row["undo_json"])]
                lyrics = json.loads(row["lyrics_json"]) if row["lyrics_json"] else None
                if score is None:
                    chords = json.loads(row["chords_json"]) if row["chords_json"] else None
                    if not isinstance(chords, dict):
                        raise ValueError("Chord practice is missing its chords")
                    saved = SavedChordPractice(row["song_name"], row["start_s"], row["end_s"], chords)
                else:
                    saved = SavedPractice(score, row["version"], undo, lyrics)
            except (TypeError, ValueError, IndexError, KeyError) as error:
                raise HistoryError("这一条练习记录无法读取。") from error
            with db.blobopen("practices", "original_wav", row["rowid"], readonly=True) as blob:
                with original.open("wb") as target:
                    copyfileobj(blob, target, length=1024 * 1024)
            return saved

    def save(
        self, practice_id: str, practice: SavedPractice, original: Path, previous_version: int | None,
    ) -> None:
        score = practice.score
        state = (
            json.dumps(score, ensure_ascii=False), json.dumps(practice.undo_stack),
            practice.version, time_ns(),
        )
        with self.connection() as db:
            if previous_version is None:
                segment = score["segment"]
                if not self._insert(db, practice_id, score["source"], segment["start_s"], segment["end_s"], state, original):
                    raise HistoryConflict("这段练习已在另一个运行的程序中保存。")
            else:
                cursor = db.execute("""
                    UPDATE practices SET score_json = ?, undo_json = ?, version = ?, updated_at = ?
                    WHERE id = ? AND version = ?
                """, (*state, practice_id, previous_version))
                if not cursor.rowcount:
                    raise HistoryConflict("这段练习已在另一个运行的程序中保存。")
            if practice.lyrics is not None:
                db.execute("""
                    INSERT INTO practice_lyrics (practice_id, lyrics_json) VALUES (?, ?)
                    ON CONFLICT(practice_id) DO UPDATE SET lyrics_json = excluded.lyrics_json
                """, (practice_id, json.dumps(practice.lyrics, ensure_ascii=False)))

    def save_chord_practice(self, practice_id: str, practice: SavedChordPractice, original: Path,
                            drum_settings: dict | None = None) -> None:
        # JSON null represents a practice without a score in the existing NOT NULL column.
        updated_at = time_ns()
        state = ("null", "[]", 0, updated_at)
        with self.connection() as db:
            inserted = self._insert(db, practice_id, practice.song_name, practice.start_s, practice.end_s, state, original)
            if not inserted:
                cursor = db.execute("""
                    UPDATE practices SET updated_at = ? WHERE id = ? AND score_json = 'null'
                """, (updated_at, practice_id))
                if not cursor.rowcount:
                    raise HistoryConflict("这段伴奏和弦无法保存，请重新选择片段。")
            self._write_chords(db, practice_id, practice.chords)
            if drum_settings is not None:
                self._write_drum_settings(db, practice_id, drum_settings)

    @staticmethod
    def _write_drum_settings(db, practice_id, settings):
        return db.execute("""INSERT INTO practice_drum_settings (practice_id, settings_json)
            SELECT practice_id, ? FROM practice_chords WHERE practice_id = ?
            ON CONFLICT(practice_id) DO UPDATE SET settings_json = excluded.settings_json""",
            (json.dumps(settings), practice_id))

    def save_drum_settings(self, practice_id: str, settings: dict) -> bool:
        with self.connection() as db:
            return bool(self._write_drum_settings(db, practice_id, settings).rowcount)

    def drum_settings(self, practice_id: str) -> dict | None:
        with self.connection() as db:
            row = db.execute("SELECT settings_json FROM practice_drum_settings WHERE practice_id = ?",
                             (practice_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def update_chord_chart(self, practice_id: str, chart: dict) -> bool:
        """Upgrade only the derived harmony. A concurrent deletion must win."""
        with self.connection() as db:
            updated = db.execute("""
                UPDATE practice_chords SET chords_json = ? WHERE practice_id = ?
                AND EXISTS (SELECT 1 FROM practices WHERE id = ? AND score_json = 'null')
            """, (json.dumps(chart, ensure_ascii=False), practice_id, practice_id))
            return bool(updated.rowcount)

    @staticmethod
    def _insert(
        db: sqlite3.Connection, practice_id: str, song_name: str, start_s: float, end_s: float,
        state: tuple[str, str, int, int], original: Path,
    ) -> bool:
        size = original.stat().st_size
        cursor = db.execute("""
            INSERT INTO practices (
                id, song_name, start_s, end_s, score_json, undo_json, version, updated_at, original_wav
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, zeroblob(?))
            ON CONFLICT(id) DO NOTHING
        """, (practice_id, song_name, start_s, end_s, *state, size))
        if not cursor.rowcount:
            return False
        with original.open("rb") as source, db.blobopen("practices", "original_wav", cursor.lastrowid) as blob:
            copyfileobj(source, blob, length=1024 * 1024)
            if blob.tell() != size:
                raise HistoryError("原音选段写入不完整，请重试。")
        return True

    @staticmethod
    def _write_chords(db: sqlite3.Connection, practice_id: str, chords: dict) -> None:
        db.execute("""
            INSERT INTO practice_chords (practice_id, chords_json) VALUES (?, ?)
            ON CONFLICT(practice_id) DO UPDATE SET chords_json = excluded.chords_json
        """, (practice_id, json.dumps(chords, ensure_ascii=False)))
