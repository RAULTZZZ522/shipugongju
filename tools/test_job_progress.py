"""Check progress across analysis windows, reuse, and failures without loading models."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from jianpu.pipeline import SAMPLE_RATE
from jianpu.workbench import Job, Song, Workbench


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.song = Song("a" * 64, "test.wav", self.root / "test.wav", SAMPLE_RATE * 90, [])

    def test_multi_window_progress_does_not_restart(self):
        job = Job("b" * 64, self.song, 0, self.song.frames)
        samples = [job.response()["percent"]]
        for i in range(3):
            for fraction in (0, 0.5, 1):
                job.report("separate", i, 3, fraction)
                self.assertEqual(job.response()["window"], (i + 1, 3))
                samples.append(job.percent)
            job.report("transcribe", i, 3)
            samples.append(job.percent)
        for stage in ("rhythm", "score", "features", "chords", "drums", "render", "finalize"):
            job.report(stage)
            samples.append(job.percent)
        self.assertEqual(samples, sorted(samples))
        self.assertLess(samples[-1], 100)
        self.assertGreater(len(set(samples)), 12)
        job.report("complete")
        self.assertEqual(job.response()["percent"], 100)
        self.assertIsNone(job.response()["window"])

    def test_instrumental_retry_and_cache(self):
        bench = Workbench(self.root)
        self.addCleanup(bench.close)

        def generate(*args, progress):
            progress("features", 0, 1, .5)
            progress("chords")
            progress("drums")
            return {"measures": [], "strums": []}

        with patch.object(bench, "audio_analysis") as analysis:
            chords = analysis.return_value.chords
            chords.side_effect = ValueError("test failure")
            job_id = bench.submit(self.song, 0, 15, instrumental=True)["id"]
            bench.worker.submit(lambda: None).result(timeout=5)
            failed = bench.job_response(job_id)
            self.assertEqual(failed["state"], "failed")
            self.assertLess(failed["percent"], 100)
            chords.side_effect = generate
            bench.submit(self.song, 0, 15, instrumental=True)
            bench.worker.submit(lambda: None).result(timeout=5)
            result = bench.submit(self.song, 0, 15, instrumental=True)
            self.assertEqual(result["stages"], ["queued", "features", "chords", "drums", "complete"])
            self.assertEqual(result["percent"], 100)
            self.assertEqual(bench.selection_result(job_id)["id"], job_id)
            self.assertEqual(chords.call_count, 2)
