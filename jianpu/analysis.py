"""Analyze fixed, overlapping windows on the decoded song's time axis."""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import soundfile as sf

from . import pipeline
from .chords import (
    BarGrid, CHORD_STEP, ChordError, ChordProfiles, accompaniment_profiles, chart_with_strums, chord_edges, decode_measures,
)
from .melody import Note
from .drums import LEVEL_HOP, drum_plan, window_levels
from .stems import StemCache, Stems


ALGORITHM_VERSION = "accuracy-v4"
LEGACY_VERSION = "stage6"
WINDOW_FRAMES = 32 * pipeline.SAMPLE_RATE
CONTEXT_FRAMES = 4 * pipeline.SAMPLE_RATE
SEAM_SEARCH_FRAMES = round(0.45 * pipeline.SAMPLE_RATE)
FADE_FRAMES = round(0.020 * pipeline.SAMPLE_RATE)
LOGGER = logging.getLogger(__name__)
SeparatedTrack = Literal["vocals", "accompaniment", "drums"]


@dataclass
class Window:
    first: int
    vocal_peak: float
    notes: list[Note]
    candidates: list
    review: list[dict]


def slice_notes(notes: list[Note], start: float, end: float, *, relative: bool = False) -> list[Note]:
    offset = start if relative else 0
    return [replace(
        note, start_s=max(start, note.start_s) - offset, end_s=min(end, note.end_s) - offset,
        continues_before=note.continues_before or note.start_s < start,
        continues_after=note.continues_after or note.end_s > end,
    ) for note in notes if note.end_s > start + 1e-7 and note.start_s < end - 1e-7]


class SongAnalysis:
    def __init__(self, decoded: Path, frames: int, *, stem_cache: StemCache | None = None):
        self.decoded = decoded
        self.frames = frames
        self.windows: OrderedDict[int, Window] = OrderedDict()
        self.stem_cache = stem_cache if stem_cache is not None else StemCache()
        self.chord_profiles: OrderedDict[int, tuple[ChordProfiles, np.ndarray]] = OrderedDict()
        self.seams: dict[int, int] = {}
        self.rhythm = None

    def read(self, first: int, last: int) -> np.ndarray:
        audio, _ = sf.read(self.decoded, start=first, stop=last, dtype="float32", always_2d=True)
        return audio

    def beat_map(self):
        from .song_rhythm import track_song_beats

        if self.rhythm is None:
            self.rhythm = track_song_beats(self.decoded, self.frames, pipeline.SAMPLE_RATE)
        return self.rhythm

    def window_bounds(self, index: int) -> tuple[int, int]:
        return (max(0, index * WINDOW_FRAMES - CONTEXT_FRAMES),
                min(self.frames, (index + 1) * WINDOW_FRAMES + CONTEXT_FRAMES))

    def window_stems(self, index: int, *, mix: np.ndarray | None = None, progress=None) -> Stems:
        left, right = self.window_bounds(index)
        return self.stem_cache.load(self.decoded, left, right, mix=mix, progress=progress)

    def chords(self, first: int, last: int, *, score: dict | None = None, progress=None) -> dict:
        first_index = first // WINDOW_FRAMES
        last_index = (last - 1) // WINDOW_FRAMES
        batches = []
        levels = []
        feature_seconds = 0.0
        computed = 0
        total = last_index - first_index + 1
        try:
            for index in range(first_index, last_index + 1):
                def report(fraction, i=index):
                    progress("features", i - first_index, total, fraction)

                if progress:
                    report(0)
                cached = self.chord_profiles.get(index)
                if cached is None:
                    stems = self.window_stems(index, progress=(lambda f: report(f * 0.85)) if progress else None)
                    if progress:
                        report(0.85)
                    left, _ = self.window_bounds(index)
                    owned_start = index * WINDOW_FRAMES - left
                    owned_end = min(self.frames, (index + 1) * WINDOW_FRAMES) - left
                    step = perf_counter()
                    profiles = accompaniment_profiles(*stems, owned_start, owned_end)
                    envelope = window_levels(stems)
                    feature_seconds += perf_counter() - step
                    computed += 1
                    self.chord_profiles[index] = profiles, envelope
                    if len(self.chord_profiles) > 32:
                        self.chord_profiles.popitem(last=False)
                else:
                    profiles, envelope = cached
                    self.chord_profiles.move_to_end(index)
                batches.append(profiles)
                levels.append(envelope)
            offset = first_index * WINDOW_FRAMES
            start = (first - offset) // CHORD_STEP
            stop = (last - offset + CHORD_STEP - 1) // CHORD_STEP
            profiles = ChordProfiles(*(np.concatenate(field)[start:stop] for field in zip(*batches, strict=True)))
            edges = (chord_edges(first, last) - first) / pipeline.SAMPLE_RATE
            LOGGER.info("和弦特征提取 %.2f 秒，计算 %d 个窗口。", feature_seconds, computed)
            if progress:
                progress("chords")
            if score is None:
                grid = self.selection_bar_grid(first, last)
            else:
                grid = BarGrid.from_score(score)
            chart = decode_measures(profiles, edges, grid, score)
            timed = chart_with_strums(chart, grid, last - first)
            if score is None:
                chart = timed
            if progress:
                progress("drums")
            try:
                chart["drum_plan"] = self.selection_drum_plan(first, last, timed["strums"], levels)
            except Exception:
                if score is None:
                    raise
                LOGGER.warning("配鼓暂不可用，保留已识别的和弦。", exc_info=True)
            return chart
        except ChordError:
            raise
        except Exception as error:
            LOGGER.warning("Could not analyze accompaniment", exc_info=True)
            raise ChordError("伴奏和弦识别失败。请确认分轨模型可用，或换一段音频重试。") from error

    def selection_bar_grid(self, first: int, last: int) -> BarGrid:
        rhythm = self.beat_map().selection(first / pipeline.SAMPLE_RATE, last / pipeline.SAMPLE_RATE)
        return BarGrid.from_rhythm(rhythm, (last - first) / pipeline.SAMPLE_RATE)

    def selection_drum_plan(self, first: int, last: int, strums: list, levels: list | None = None,
                            *, beats=None) -> dict:
        start, end = first // WINDOW_FRAMES, (last - 1) // WINDOW_FRAMES
        parts = []
        for index in range(start, end + 1):
            left, _ = self.window_bounds(index)
            if levels is None:
                cached = self.chord_profiles.get(index)
                if cached is None:
                    stems = self.window_stems(index)
                    envelope = window_levels(stems)
                else:
                    envelope = cached[1]
            else:
                envelope = levels[index - start]
            # Keep outer context to distinguish a drum break from a drumless recording.
            a = 0 if index == start else (index * WINDOW_FRAMES - left) // LEVEL_HOP
            b = None if index == end else ((index + 1) * WINDOW_FRAMES - left) // LEVEL_HOP
            parts.append(envelope[a:b])
        return drum_plan(np.concatenate(parts), self.window_bounds(start)[0], first, last, beats or self.beat_map(), strums)

    def separated_clip(self, first: int, last: int, *, source: SeparatedTrack) -> np.ndarray:
        """Read one track from the fixed source windows and blend across window edges."""
        audio = np.empty((last - first, 2), dtype=np.float32)
        previous = None

        def track(stems: Stems, start: int, end: int) -> np.ndarray:
            section = slice(start, end)
            if source == "vocals":
                return stems.vocals[section]
            if source == "drums":
                return stems.drums[section]
            return stems.bass[section] + stems.other[section] + stems.drums[section]

        for index in range(first // WINDOW_FRAMES, (last - 1) // WINDOW_FRAMES + 1):
            seam = index * WINDOW_FRAMES
            start = max(first, seam)
            end = min(last, seam + WINDOW_FRAMES)
            offset, _ = self.window_bounds(index)
            stems = self.window_stems(index)
            target = audio[start - first:end - first]
            target[:] = track(stems, start - offset, end - offset)
            blend_end = min(end, seam + FADE_FRAMES)
            if index and start < blend_end:
                if previous is None:
                    previous = self.window_stems(index - 1)
                previous_offset, _ = self.window_bounds(index - 1)
                gain = np.arange(start - seam, blend_end - seam, dtype=np.float32)[:, None] / FADE_FRAMES
                overlap = target[:blend_end - start]
                overlap *= gain
                overlap += track(previous, start - previous_offset, blend_end - previous_offset) * (1 - gain)
            previous = stems
        return audio

    def window(self, index: int, work: Path, notify, progress=None) -> tuple[Window, bool]:
        if index in self.windows:
            self.windows.move_to_end(index)
            self.stem_cache.touch(self.decoded, *self.window_bounds(index))
            return self.windows[index], True

        rate = pipeline.SAMPLE_RATE
        first, last = self.window_bounds(index)
        notify("separate")
        try:
            mix = self.read(first, last)
            vocals = self.window_stems(index, mix=mix, progress=progress).vocals
        except Exception as error:
            raise pipeline.TranscriptionError(f"人声分离失败（Demucs）。{error}") from error

        notify("transcribe")
        path = work / f"voice-{index}.wav"
        peak = max(1.0, float(np.max(np.abs(vocals))))
        if peak > 1.0:
            vocals = vocals / peak
        mono = pipeline.pitch_signal(vocals)
        try:
            sf.write(path, mono, rate, subtype="PCM_16")
            events = pipeline.predict_candidates(path, short_notes=True)
        except Exception as error:
            raise pipeline.TranscriptionError(f"旋律识别失败（Basic Pitch ONNX）。{error}") from error
        finally:
            path.unlink(missing_ok=True)
        from .pitch_tracking import refine_melody

        try:
            notes, review = refine_melody(events, mono, (last - first) / rate, mix)
        except Exception as error:
            raise pipeline.TranscriptionError(f"人声音高校验失败（pYIN）。{error}") from error
        offset = first / rate
        notes = [replace(note, start_s=note.start_s + offset, end_s=note.end_s + offset) for note in notes]
        candidates = [(float(a) + offset, float(b) + offset, int(p), float(strength)) for a, b, p, strength, _ in events]
        for item in review:
            for side in ("start", "end"):
                key = f"source_{side}_s"
                item[key] = round(offset + item[key], 6)
        window = Window(first, peak, notes, candidates, review)
        self.windows[index] = window
        if len(self.windows) > 5:
            self.windows.popitem(last=False)
        return window, False

    def seam(self, index: int, left: Window, right: Window) -> int:
        if index not in self.seams:
            nominal = index * WINDOW_FRAMES
            radius = SEAM_SEARCH_FRAMES
            rate = pipeline.SAMPLE_RATE
            # Prefer a shared gap. If both windows carry a held note, join it at the fixed boundary.
            candidates = (nominal, *sorted(
                range(nominal - radius, min(self.frames, nominal + radius), rate // 100),
                key=lambda frame: abs(frame - nominal),
            ))
            nearby = [note for note in left.notes + right.notes
                      if note.end_s * rate >= nominal - radius and note.start_s * rate <= nominal + radius]
            margin = 0.025
            self.seams[index] = next((frame for frame in candidates
                                      if not any(note.start_s - margin < frame / rate < note.end_s + margin
                                                 for note in nearby)), nominal)
        return self.seams[index]

    def melody(self, first: int, last: int, work: Path, notify, *, diagnostics: bool, progress=None):
        rate = pipeline.SAMPLE_RATE
        first_index = max(0, (first - SEAM_SEARCH_FRAMES) // WINDOW_FRAMES)
        last_index = min((self.frames - 1) // WINDOW_FRAMES, (last + SEAM_SEARCH_FRAMES - 1) // WINDOW_FRAMES)
        timeline: list[Note] = []
        review = []
        counts = 0
        hits = 0
        vocals = np.zeros((last - first, 2), dtype=np.float32) if diagnostics else None
        def read_window(index):
            if progress is None:
                return self.window(index, work, notify)
            number = index - first_index
            total = last_index - first_index + 1

            def stage(name):
                notify(name)
                progress(name, number, total, 0)

            return self.window(index, work, stage, lambda f: progress("separate", number, total, f))

        current, cached = read_window(first_index)
        hits += cached
        left = first_index * WINDOW_FRAMES
        for index in range(first_index, last_index + 1):
            following = None
            if index < last_index:
                following, cached = read_window(index + 1)
                hits += cached
            right = self.seam(index + 1, current, following) if following else min(
                self.frames, (index + 1) * WINDOW_FRAMES,
            )
            for note in slice_notes(current.notes, left / rate, right / rate):
                if (timeline and note.midi == timeline[-1].midi
                        and abs(note.start_s - timeline[-1].end_s) < 1e-6
                        and note.continues_before and timeline[-1].continues_after):
                    previous = timeline[-1]
                    timeline[-1] = replace(
                        previous, end_s=note.end_s, strength=max(previous.strength, note.strength),
                        uncertain=previous.uncertain or note.uncertain, continues_after=note.continues_after,
                    )
                else:
                    timeline.append(note)
            if last > left and first < right:
                start, stop = max(first, left), min(last, right)
                counts += sum(a < stop / rate and b > start / rate and left <= max(first, a * rate) < right
                              for a, b, _, _ in current.candidates)
                review.extend({**item, "source_start_s": max(start / rate, item["source_start_s"]),
                               "source_end_s": min(stop / rate, item["source_end_s"])}
                              for item in current.review
                              if start / rate <= (item["source_start_s"] + item["source_end_s"]) / 2 < stop / rate)
                if vocals is not None:
                    voice = self.window_stems(index).vocals
                    vocals[start - first:stop - first] = voice[start - current.first:stop - current.first] / current.vocal_peak
                    fade_start = max(start, right - FADE_FRAMES)
                    if following and stop > fade_start:
                        ramp = (np.arange(fade_start, stop, dtype=np.float64) - (right - FADE_FRAMES))[:, None] / FADE_FRAMES
                        target = vocals[fade_start - first:stop - first]
                        target *= 1 - ramp
                        next_voice = self.window_stems(index + 1).vocals
                        target += ramp * next_voice[fade_start - following.first:stop - following.first] / following.vocal_peak
            left, current = right, following

        timeline = [replace(note, continues_before=False, continues_after=False) for note in timeline]
        notes = slice_notes(timeline, first / rate, last / rate, relative=True)
        return notes, vocals, counts, review, {"window_count": last_index - first_index + 1, "cache_hits": hits}
