"""Chord auditions, immutable bar changes and persisted score edits."""
import json
import unittest
from xml.etree import ElementTree
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from jianpu.chords import CHORD_ALGORITHM_VERSION, NAMES, PITCHES, ChordError, replace_chord
from jianpu.fretboard import fretboard_defs
from jianpu.guitar import OPEN_STRINGS, guitar_fingering, guitar_strum, guitar_voicing
from jianpu.score_preview import measure_heading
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

    def test_every_fingering_matches_the_recorded_voicing(self):
        for symbol, pitches in zip(NAMES, PITCHES, strict=True):
            with self.subTest(symbol=symbol):
                frets, fingers = guitar_fingering(symbol)
                notes = tuple(key + fret for key, fret in zip(OPEN_STRINGS, frets, strict=True) if fret is not None)
                self.assertEqual(notes, guitar_voicing(symbol))
                # Open x32310 is a common dominant seventh voicing without the fifth.
                expected = set(pitches) - ({7} if symbol == "C7" else set())
                self.assertEqual({note % 12 for note in notes}, expected)
                self.assertEqual(notes[0] % 12, pitches[0])
                for fret, finger in zip(frets, fingers, strict=True):
                    self.assertIn(finger, range(1, 5) if fret else [0])
                for finger in (2, 3, 4):
                    self.assertLessEqual(fingers.count(finger), 1)
                barre = [i for i, finger in enumerate(fingers) if finger == 1]
                if len(barre) > 1:
                    self.assertEqual(len({frets[i] for i in barre}), 1)
                    self.assertTrue(all(f >= frets[barre[0]] for f in frets[barre[0]:barre[-1] + 1]))

    def test_diagrams_mark_open_strings_mutes_and_barres(self):
        defs = ElementTree.fromstring(fretboard_defs([*NAMES, "C"])).find("defs")
        self.assertEqual(len(defs), len(NAMES))
        for symbol in NAMES:
            with self.subTest(symbol=symbol):
                shape = defs.find(f"g[@id='shape-{symbol}']")
                frets, fingers = guitar_fingering(symbol)
                self.assertEqual(len(shape.findall("path[@class='fret-mute']")), frets.count(None))
                self.assertEqual(len(shape.findall("circle[@class='fret-open']")), frets.count(0))
                labels = [int(node.text) for node in shape.findall("text[@class='fret-finger']")]
                self.assertCountEqual(labels, set(fingers) - {0})
                self.assertEqual(len(shape.findall("rect[@rx='10']")), int(fingers.count(1) > 1))
                bar = {"number": 1, "chords": [symbol]}
                for interactive in (False, True):
                    html = measure_heading(bar, audition=interactive, ensemble=interactive)
                    self.assertIn(f'href="#shape-{symbol}"', html)
                    self.assertEqual('class="chord-diagram"' in html, interactive)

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
