"""Regression tests for correcting lyrics on a saved score."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from jianpu.history import PracticeHistory, SavedPractice
from jianpu.lyrics import display_lyrics
from jianpu.practice import EditConflict, PracticeError, ScorePractice


class LyricEditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.history = PracticeHistory(self.root / "history")
        self.score = {
            "source": "test", "segment": {"start_s": 0, "end_s": 2},
            "events": [
                {"kind": "note", "id": "a", "source_start_s": 0, "source_end_s": 1},
                {"kind": "note", "id": "b", "source_start_s": 1, "source_end_s": 2},
            ],
        }
        self.lyrics = {"items": [
            {"note_id": "a", "text": "海封", "syllables": [
                {"text": "海", "source_start_s": 0, "source_end_s": .5},
                {"text": "封", "source_start_s": .5, "source_end_s": 1, "uncertain": True},
            ]},
            {"note_id": "b", "text": "old words"},
        ]}
        original = self.root / "original.wav"
        original.write_bytes(bytes(128))
        self.history.save("test", SavedPractice(self.score, 0, [], self.lyrics), original, None)
        self.reopen()

    def reopen(self):
        saved = self.history.restore("test", self.root / "restored.wav")
        self.practice = ScorePractice(self.root, self.history, "test", saved=saved)

    def words(self):
        result = display_lyrics(self.practice.view().lyrics, self.score)
        return [word for item in result["items"] for word in item["syllables"]]

    def test_correct_move_reopen_and_undo(self):
        before = self.words()
        edited = self.practice.edit(0, "lyric-text", lyric_id=1, lyric_text=" 风 ")
        self.assertEqual(edited.undo_label, "撤回歌词修改")
        self.assertEqual(self.words()[1], {**before[1], "text": "风", "original_text": "封", "uncertain": False})
        self.assertEqual(self.words()[2:], before[2:])
        self.practice.edit(1, "lyric-next", lyric_id=1)
        self.reopen()
        self.assertEqual(self.words()[1]["text"], "风")
        self.assertTrue(self.words()[1]["moved"])
        self.practice.edit(2, "undo")
        self.practice.edit(3, "undo")
        self.reopen()
        self.assertEqual(self.words(), before)

    def test_legacy_words_keep_ids_and_can_be_restored(self):
        self.practice.edit(0, "lyric-text", lyric_id=2, lyric_text="two words")
        self.assertEqual([w["text"] for w in self.words()], ["海", "封", "two words", "words"])
        self.practice.edit(1, "lyric-text", lyric_id=2, lyric_text="old")
        self.assertEqual(self.practice.view().lyrics, self.lyrics)
        self.practice.edit(2, "undo")
        self.assertEqual(self.words()[2]["text"], "two words")

    def test_validation_and_no_op(self):
        for key, text in [(True, "字"), (-1, "字"), (99, "字"), (0, " "), (0, None), (0, "字" * 33)]:
            with self.assertRaises(PracticeError):
                self.practice.edit(0, "lyric-text", lyric_id=key, lyric_text=text)
        with self.assertRaises(EditConflict):
            self.practice.edit(1, "lyric-text", lyric_id=0, lyric_text="字")
        unchanged = self.practice.edit(0, "lyric-text", lyric_id=0, lyric_text="海")
        self.assertEqual(unchanged.version, 0)
        self.assertFalse(unchanged.can_undo)
