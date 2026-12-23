"""Offline regression tests. Run python -m unittest tools.test_recognition."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from jianpu.drums import LEVEL_HOP, PATTERNS, custom_grid, custom_plan, drum_marks, drum_plan, render_drums, score_grid
from jianpu.score import score_strums
from jianpu.melody import Note
from jianpu.notation import build_score
from jianpu.pipeline import SAMPLE_RATE, pitch_signal
from jianpu.pitch_tracking import FRAME_S, check_pitch_centers, smooth_vocal_turns, split_repeated_note, vocal_onset
from jianpu.song_rhythm import SongBeats, compound_pulse, meter_evidence, stabilize_beats
from jianpu.workbench import AudioExcerpt, Workbench
from tools.compare_melody import compare


class SingingTests(unittest.TestCase):
    def test_voiced_pitch_wins_without_forcing_the_scale(self):
        pitches = [60, 62, 64, 65, 67, 61, 63, 67, 60]
        notes = [Note(i * 10 * FRAME_S, (i + 1) * 10 * FRAME_S, p, 0.8)
                 for i, p in enumerate(pitches)]
        track = np.repeat(np.array(pitches, float), 10)
        track[60:70] = 63.7
        level = np.ones(len(track))
        corrected = check_pitch_centers(notes, track, level, level)
        self.assertEqual(corrected[5].midi, 61)
        self.assertEqual(corrected[6].midi, 64)
        self.assertEqual(check_pitch_centers(notes, track, level * 0, level), notes)

    def test_repeated_syllable_and_sustain(self):
        level = np.ones(70)
        voiced = np.ones(70)
        voiced[23:33] = 0
        self.assertEqual(split_repeated_note(0, 70, 58, [], level, voiced), [0, 70])
        level[23:33] = 0.35
        self.assertEqual(split_repeated_note(0, 70, 58, [], level, voiced), [0, 23, 70])

    def test_semitone_step_vs_vibrato(self):
        notes = [Note(a * FRAME_S, b * FRAME_S, p, 0.8)
                 for a, b, p in [(0, 30, 64), (30, 40, 65), (40, 70, 64)]]
        pitch = np.repeat([64., 65., 64.], [30, 10, 30])
        level = np.ones(70)
        silence = np.zeros(70, bool)
        self.assertEqual(smooth_vocal_turns(notes, level, pitch, level, silence), notes)
        pitch[30:40] = 64.58
        joined = smooth_vocal_turns(notes, level, pitch, level, silence)
        self.assertEqual([(n.midi, n.start_s, n.end_s) for n in joined], [(64, 0, 70 * FRAME_S)])
        level[29:32] = 0.1
        self.assertGreater(len(smooth_vocal_turns(notes, level, pitch, level, silence)), 1)

    def test_consonant_respects_previous_note_and_silence(self):
        n = Note(24.5 * FRAME_S, 0.63, 62, 0.8)
        silence = np.zeros(60, bool)
        level = np.ones(60)
        level[:25] *= 0.22
        silence[:10] = True
        for previous, expected in [(0, 10), (16, 16)]:
            at = vocal_onset(n, previous, level, np.full(60, 62), np.zeros(60), silence, 0.05)
            self.assertAlmostEqual(at, (expected - 0.5) * FRAME_S)

    def test_stereo_cancellation_partway_through(self):
        audio = np.sin(440 * 2 * np.pi * np.arange(SAMPLE_RATE) / SAMPLE_RATE).astype(np.float32)
        stereo = np.column_stack((audio, audio))
        self.assertTrue(np.array_equal(pitch_signal(stereo), audio))
        stereo[SAMPLE_RATE // 2:, 1] *= -1
        self.assertGreater(np.std(pitch_signal(stereo)[3 * SAMPLE_RATE // 4:]), 0.65)

    def test_wrong_note_only_counts_once(self):
        errors = compare([(0.1, 60), (0.5, 62)], [(0.12, 61), (0.49, 62)])
        self.assertEqual({k: len(v) for k, v in errors.items()}, {"extra": 0, "wrong": 1, "missed": 0})


class RhythmTests(unittest.TestCase):
    def test_missing_accents_do_not_change_bar_phase(self):
        for pattern in [[1, 0.4], [1, 0.4, 0.4], [1, 0.4, 0.56, 0.4]]:
            accents = np.tile(pattern, 12)
            support = np.ones(len(accents), bool)
            support[[0, 5, 9, -1]] = False
            accents[~support] = 0
            group, offset, _, confident = meter_evidence(support, accents)
            self.assertTrue(confident)
            self.assertEqual((group, offset), (len(pattern), 0))
        self.assertFalse(meter_evidence(np.zeros(30, bool), np.ones(30))[-1])

    def test_six_eight_needs_both_subdivisions(self):
        beats = np.arange(0, 600, 60)
        supported = np.ones(len(beats), bool)
        onset = np.zeros(600)
        onset[beats] = 1
        onset[beats + 20] = 0.4
        self.assertFalse(compound_pulse(beats, supported, onset))
        onset[beats + 40] = 0.4
        self.assertTrue(compound_pulse(beats, supported, onset))
        onset[beats + 30] = 0.6
        self.assertFalse(compound_pulse(beats, supported, onset))

    def test_one_early_beat_does_not_force_a_tempo_change(self):
        beats = np.arange(10) * 50
        beats[5] -= 4
        result = stabilize_beats(beats)
        self.assertLess(abs(result[5] - 250), 2)
        self.assertTrue(np.all(np.diff(result) > 0))

    def test_printed_bars_follow_saved_beats(self):
        for group, compound in [(3, False), (4, False), (2, True)]:
            beats = SongBeats(tuple(i / 2 for i in range(20)), (True,) * 20, 0.5,
                              group, 1, 0.9, 0.9, False, (), compound)
            segment = {"start_s": 3.25, "duration_s": 4, "end_s": 7.25}
            score = build_score("sample", segment, [Note(0.1, 0.4, 60, 1)], rhythm=beats.selection(3.25, 7.25))
            for bar in score["measures"]:
                bar["chords"] = ["Am"]
            spans = score_strums(score)
            plan = {"grid": score_grid(json.loads(json.dumps(score)), spans)}
            for style in PATTERNS:
                marks = drum_marks(plan, style)
                self.assertEqual(marks, [(t, kit) for t, kit, _ in custom_plan(plan["grid"], style)["hits"]])
                for _, first, last in spans[1:]:
                    if first < last:
                        self.assertIn((first, "kick"), marks)
                self.assertTrue(all(0 <= t < SAMPLE_RATE * 4 for t, _ in marks))

    def test_recorded_drum_accents_use_excerpt_time(self):
        beats = SongBeats(tuple(i / 2 for i in range(10)), (True,) * 10, .5, 4, 0, .9, .9, False)
        levels = np.zeros((200, 3))
        levels[[5, 32, 67, 140], 1] = .7
        first = 25 * LEVEL_HOP
        plan = drum_plan(levels, 0, first, first + SAMPLE_RATE * 2, beats, [("C", 0, SAMPLE_RATE * 2)])
        self.assertEqual(plan["mode"], "original")
        self.assertEqual(drum_marks(plan, "auto"), [(7 * LEVEL_HOP, "original"), (42 * LEVEL_HOP, "original")])

    def test_pickup_and_custom_drums(self):
        for group, compound in [(3, False), (4, False), (2, True)]:
            beats = SongBeats(tuple(i / 2 for i in range(20)), (True,) * 20, 0.5,
                              group, 1, 0.9, 0.9, False, (), compound)
            start, end = 0.25, 4.25
            segment = {"start_s": start, "duration_s": end - start, "end_s": end}
            rhythm = beats.selection(start, end)
            score = build_score("sample", segment, [Note(0.1, 0.4, 60, 1)], rhythm=rhythm)
            self.assertTrue(score["measures"][0]["partial_start"])
            self.assertEqual(score["meter"]["downbeat_times_source_s"][0], 0.5)
            first, last = round(start * SAMPLE_RATE), round(end * SAMPLE_RATE)
            levels = np.ones((last // LEVEL_HOP + 1, 3))
            grid = custom_grid(levels, 0, first, last, beats, [("Am", 0, last - first)])
            for style in PATTERNS:
                hits = custom_plan(json.loads(json.dumps(grid)), style)["hits"]
                self.assertTrue(hits)
                self.assertTrue(all(0 <= t < last - first for t, _, _ in hits))
                kicks = [t for t, kit, _ in hits if kit == "kick"]
                self.assertIn(SAMPLE_RATE // 4, kicks)
                # Preserve an anticipated kick when the excerpt begins mid-pulse.
                expected = SAMPLE_RATE // 4
                if style == "driving" or (style == "funk" and group == 2):
                    expected = SAMPLE_RATE // 12 if compound else 0
                elif style == "bossa":
                    expected = SAMPLE_RATE // 6 if compound else (SAMPLE_RATE + 7) // 8
                self.assertEqual(kicks[0], expected)

    def test_presets_are_distinct_and_render_in_time(self):
        step = SAMPLE_RATE // 2
        grid = {"group": 4, "compound": False, "pulses": [
            (i * step, (i + 1) * step, i, i * step, (i + 1) * step, 1) for i in range(4)
        ]}
        arrangements = set()
        for pattern in PATTERNS:
            with self.subTest(pattern=pattern):
                marks = drum_marks({"grid": grid}, pattern)
                self.assertEqual(marks, sorted(marks, key=lambda hit: hit[0]))
                self.assertNotIn(tuple(marks), arrangements)
                arrangements.add(tuple(marks))
                audio = render_drums(custom_plan(grid, pattern), step * 4)
                self.assertEqual(audio.shape, (step * 4, 1))
                self.assertTrue(np.isfinite(audio).all())
                self.assertGreater(np.max(np.abs(audio)), 0.1)
        dance = drum_marks({"grid": grid}, "dance")
        self.assertEqual([t for t, kit in dance if kit == "kick"], [i * step for i in range(4)])
        self.assertIn((2 * step // 3, "hat"), drum_marks({"grid": grid}, "shuffle"))
        self.assertIn((0, "rim"), drum_marks({"grid": grid}, "bossa"))

    def test_explicit_original_recovers_deleted_cache_without_changing_auto(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = Workbench(root)
            try:
                excerpt = AudioExcerpt(root / "recording.wav", 6000, 1000, 5000)
                plan = {"mode": "auto", "hits": [(0, "kick", 0.9)]}
                with patch.object(bench, "audio_analysis") as analyze:
                    stem = analyze.return_value.separated_clip
                    stem.return_value = np.full((4000, 2), 0.1, dtype=np.float32)
                    auto = bench.percussion("demo", excerpt, plan, "auto")
                    stem.assert_not_called()
                    original = bench.percussion("demo", excerpt, plan, "original")
                    self.assertNotEqual(auto, original)
                    self.assertEqual(sf.info(original).frames, 4000)
                    stem.assert_called_once_with(1000, 5000, source="drums")
                    original.unlink()
                    restored = bench.percussion("demo", excerpt, plan, "original")
                    self.assertTrue(restored.is_file())
                    self.assertEqual(stem.call_count, 2)
                    self.assertEqual(plan["mode"], "auto")
            finally:
                bench.close()


if __name__ == "__main__":
    unittest.main()
