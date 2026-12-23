"""Chord auditions, immutable bar changes and persisted score edits."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from jianpu.chords import CHORD_ALGORITHM_VERSION, NAMES, ChordError, replace_chord
from jianpu.guitar import guitar_strum
from jianpu.history import PracticeHistory
from jianpu.pipeline import SAMPLE_RATE
from jianpu.practice import EditConflict, ScorePractice


class ChordPickerTests(unittest.TestCase):
    def test_catalog_is_playable(self):
        for symbol in NAMES:
            with self.subTest(symbol=symbol):
                sample = guitar_strum(symbol, 4096)
                self.assertTrue(np.isfinite(sample).all())
                self.assertGreater(np.max(np.abs(sample)), 0)

    def test_replace_preserves_timing_and_first_detection(self):
        chart = {"measures": [{"number": 1, "chords": ["C"]}], "strums": [["C", 0, 12000]]}
        first = replace_chord(chart, 1, "Am")
        second = replace_chord(first, 1, "G7")
        self.assertEqual(chart["strums"], [["C", 0, 12000]])
        self.assertEqual(first["strums"], [["Am", 0, 12000]])
        self.assertEqual(second["measures"][0]["detected_chord"], "C")
        self.assertIs(replace_chord(second, 1, "G7"), second)
        self.assertEqual(replace_chord(second, 1, "C"), chart)
        for bar, symbol in [(0, "D"), (2, "Em"), (True, "C"), (1, "Cm123")]:
            with self.assertRaises(ChordError):
                replace_chord(chart, bar, symbol)

    def test_edit_changes_only_target_audio_and_survives_reopening(self):
        score = {
            "source": "sample", "segment": {"start_s": 0, "end_s": 2, "duration_s": 2},
            "grid": {"start_tick": 0, "end_tick": 16, "seconds_per_tick": 0.125},
            "chord_algorithm_version": CHORD_ALGORITHM_VERSION, "events": [],
            "drum_settings": {"mode": "custom", "volume": 77},
            "measures": [
                {"number": 1, "start_tick": 0, "end_tick": 8, "chords": ["C"]},
                {"number": 2, "start_tick": 8, "end_tick": 16, "chords": ["G"]},
            ],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for wav in [root / "score/score.wav", root / "recognition/original.wav"]:
                wav.parent.mkdir()
                sf.write(wav, np.zeros(2 * SAMPLE_RATE), SAMPLE_RATE)
            (root / "score/score.json").write_text(json.dumps(score), encoding="utf-8")
            history = PracticeHistory(root / "history")
            practice = ScorePractice(root, history, "a" * 64)
            practice.save()
            before = sf.read(practice.score_audio(0, arrangement="guitar"))[0]
            practice.edit(0, "chord", number=2, symbol="Am")
            with self.assertRaises(EditConflict):
                practice.edit(0, "chord", number=2, symbol="D")
            after = sf.read(practice.score_audio(1, arrangement="guitar"))[0]
            np.testing.assert_array_equal(before[:SAMPLE_RATE], after[:SAMPLE_RATE])
            self.assertFalse(np.array_equal(before[SAMPLE_RATE:], after[SAMPLE_RATE:]))
            saved = history.restore(practice.id, root / "restored.wav")
            self.assertEqual(saved.score["measures"][1]["chords"], ["Am"])
            reopened = ScorePractice(root, history, practice.id, saved=saved)
            self.assertEqual(reopened.edit(1, "undo").score, score)
