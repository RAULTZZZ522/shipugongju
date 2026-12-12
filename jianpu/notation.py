from __future__ import annotations

from dataclasses import replace
from math import ceil, floor

import numpy as np

from .melody import Note
from .rhythm import Rhythm, TICKS_PER_QUARTER, estimate_rhythm


MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
MAJOR_NAMES = ("C", "D♭", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")
MINOR_NAMES = ("C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "G♯", "A", "B♭", "B")
FLAT_KEYS = {1, 3, 5, 8, 10}


def source_review(code: str, note: Note, offset: float, message: str) -> dict:
    return {
        "code": code,
        "source_start_s": round(offset + note.start_s, 4),
        "source_end_s": round(offset + note.end_s, 4),
        "message": message,
    }


def smooth_fragments(notes: list[Note], source_offset: float) -> tuple[list[tuple[int, Note]], list[dict]]:
    melody: list[tuple[int, Note]] = []
    review: list[dict] = []
    for index, current in enumerate(notes, start=1):
        melody.append((index, current))
        while len(melody) >= 3:
            (left_id, left), (_, middle), (_, right) = melody[-3:]
            middle_length = middle.end_s - middle.start_s
            left_length = left.end_s - left.start_s
            right_length = right.end_s - right.start_s
            neighbor_strength = (
                left.strength * left_length + right.strength * right_length
            ) / (left_length + right_length)
            if not (
                left.midi == right.midi and abs(left.midi - middle.midi) == 1
                and middle.start_s - left.end_s <= 0.055 and right.start_s - middle.end_s <= 0.055
                and middle_length <= min(0.43, 0.72 * min(left_length, right_length))
                and middle.strength < 0.80 * neighbor_strength
            ):
                break
            review.append(source_review(
                "merged_neighbor_pitch", middle, source_offset,
                f"两段同音之间出现偏弱的半音碎片（{middle_length:.2f} 秒），已合并为长音。",
            ))
            melody[-3:] = [(left_id, Note(left.start_s, right.end_s, left.midi, neighbor_strength))]
    return melody, review


def estimate_key(notes: list[Note]) -> dict:
    pitches = np.zeros(12)
    endings = np.zeros(12)
    for index, note in enumerate(notes):
        weight = (note.end_s - note.start_s) * (0.5 + 0.5 * note.strength)
        pitches[note.midi % 12] += weight
        if index == len(notes) - 1 or notes[index + 1].start_s - note.end_s >= 0.40:
            endings[note.midi % 12] += weight
    pitches /= pitches.sum()
    endings /= endings.sum()

    ranked = []
    for mode, scale in (("major", MAJOR_SCALE), ("minor", MINOR_SCALE)):
        for tonic in range(12):
            coverage = float(pitches[[(tonic + degree) % 12 for degree in scale]].sum())
            score = (
                coverage + 0.17 * pitches[tonic] + 0.14 * endings[tonic]
                + 0.04 * pitches[(tonic + 7) % 12] + 0.02 * pitches[(tonic + scale[2]) % 12]
            )
            ranked.append((float(score), coverage, tonic, mode))
    ranked.sort(reverse=True)
    score, coverage, tonic, mode = ranked[0]
    margin = score - ranked[1][0]
    do_class = (tonic + 3) % 12 if mode == "minor" else tonic

    # Choose the octave for an undotted 1 that keeps most of the melody near it.
    do_midi = min(
        range(do_class, 128, 12),
        key=lambda root: (
            sum((note.end_s - note.start_s) * abs((note.midi - root) // 12) for note in notes),
            abs(root - (60 + do_class)),
        ),
    )
    return {
        "tonic": (MAJOR_NAMES if mode == "major" else MINOR_NAMES)[tonic],
        "mode": mode, "do": MAJOR_NAMES[do_class], "do_midi": do_midi,
        "scale_coverage": round(coverage, 3), "candidate_margin": round(margin, 3),
        "uncertain": bool(np.count_nonzero(pitches) < 4 or coverage < 0.86 or margin < 0.035),
    }


def numbered_pitch(midi: int, do_midi: int) -> dict:
    octave, semitone = divmod(midi - do_midi, 12)
    accidental = ""
    if semitone not in MAJOR_SCALE:
        if do_midi % 12 in FLAT_KEYS:
            semitone += 1
            accidental = "♭"
        else:
            semitone -= 1
            accidental = "♯"
    return {"degree": MAJOR_SCALE.index(semitone) + 1, "octave": octave, "accidental": accidental}


def quantize_notes(indexed, rhythm: Rhythm, key: dict, segment: dict, first_tick: int, last_tick: int):
    offset = segment["start_s"]
    starts = [max(first_tick, rhythm.tick_at(note.start_s)) for _, note in indexed]
    ends = [min(last_tick, rhythm.tick_at(note.end_s)) for _, note in indexed]
    if rhythm.beat_times_s:
        starts = [first_tick if note.continues_before else min(last_tick - 1, start)
                  for start, (_, note) in zip(starts, indexed, strict=True)]
        ends = [last_tick if note.continues_after else max(first_tick + 1, end)
                for end, (_, note) in zip(ends, indexed, strict=True)]
    for index, ((_, left), (_, right)) in enumerate(zip(indexed, indexed[1:])):
        if right.start_s - left.end_s < min(0.050, 0.4 * rhythm.seconds_per_tick):
            shared = rhythm.tick_at((left.end_s + right.start_s) / 2)
            if rhythm.beat_times_s:
                shared = max(first_tick + 1, min(last_tick - 1, shared))
            starts[index + 1] = ends[index] = shared

    events: list[dict] = []
    review: list[dict] = []
    occupied_until = first_tick
    for index, (raw_id, note) in enumerate(indexed):
        start, end = starts[index], ends[index]
        start = max(start, occupied_until)
        if start >= end:
            next_start = starts[index + 1] if index + 1 < len(indexed) else last_tick
            if start < next_start:
                end = start + 1
            elif occupied_until < start:
                start, end = start - 1, start
            else:
                review.append(source_review(
                    "too_short_for_grid", note, offset,
                    f"有一处 {note.end_s - note.start_s:.2f} 秒的短音与相邻音落在同一拍点，已留作复听。",
                ))
                continue
        if note.uncertain or note.strength < 0.48:
            review.append(source_review(
                "low_strength", note, offset,
                ("这一音的音高或发声边界存在分歧，请对照原音。" if note.uncertain
                 else f"这一音的识别分数偏低（{note.strength:.2f}），请对照原音。"),
            ))
        event = {
            "kind": "note", "id": f"n{raw_id:04d}", "midi": note.midi,
            **numbered_pitch(note.midi, key["do_midi"]),
            "start_tick": start, "duration_ticks": end - start,
            "source_start_s": round(offset + note.start_s, 4),
            "source_end_s": round(offset + note.end_s, 4),
            "strength": round(note.strength, 4),
        }
        if rhythm.beat_times_s:
            event.update(
                source_start_s=round(offset + note.start_s, 6), source_end_s=round(offset + note.end_s, 6),
                score_start_s=round(offset + max(0, rhythm.time_at_tick(start)), 6),
                score_end_s=round(offset + min(segment["duration_s"], rhythm.time_at_tick(end)), 6),
            )
            if note.continues_before:
                event["continues_before"] = True
            if note.continues_after:
                event["continues_after"] = True
        events.append(event)
        occupied_until = end
    return events, review


def add_rests(notes: list[dict], start_tick: int, end_tick: int) -> list[dict]:
    events = []
    cursor = start_tick
    for note in notes:
        if cursor < note["start_tick"]:
            events.append({"kind": "rest", "start_tick": cursor, "duration_ticks": note["start_tick"] - cursor})
        events.append(note)
        cursor = note["start_tick"] + note["duration_ticks"]
    if cursor < end_tick:
        events.append({"kind": "rest", "start_tick": cursor, "duration_ticks": end_tick - cursor})
    return events


def group_phrases(notes: list[dict], review: list[dict], pause_s: float) -> list[dict]:
    phrases: list[dict] = []
    for note in notes:
        if not phrases or note["source_start_s"] - phrases[-1]["source_end_s"] >= pause_s:
            phrases.append({
                "id": f"p{len(phrases) + 1:02d}", "source_start_s": note["source_start_s"],
                "start_tick": note["start_tick"], "note_ids": [], "review": [],
            })
        phrase = phrases[-1]
        phrase["source_end_s"] = note["source_end_s"]
        phrase["end_tick"] = note["start_tick"] + note["duration_ticks"]
        phrase["note_ids"].append(note["id"])
    for item in review:
        middle = (item["source_start_s"] + item["source_end_s"]) / 2
        phrase = min(
            phrases, key=lambda p: max(p["source_start_s"] - middle, middle - p["source_end_s"], 0),
        )
        phrase["review"].append(item)
    for phrase in phrases:
        phrase["review"].sort(key=lambda item: item["source_start_s"])
    return phrases


def measure_spans(rhythm: Rhythm, first_tick: int, last_tick: int, duration: float) -> list[dict]:
    measures = []
    for index in range(first_tick // rhythm.bar_ticks, (last_tick - 1) // rhythm.bar_ticks + 1):
        full_start = index * rhythm.bar_ticks
        full_end = full_start + rhythm.bar_ticks
        measures.append({
            "number": len(measures) + 1,
            "start_tick": max(first_tick, full_start), "end_tick": min(last_tick, full_end),
            "partial_start": (rhythm.time_at_tick(full_start) < -1e-6 if rhythm.beat_times_s else first_tick > full_start),
            "partial_end": (rhythm.time_at_tick(full_end) > duration + 1e-6 if rhythm.beat_times_s else last_tick < full_end),
        })
    return measures


def build_score(
    source: str, segment: dict, notes: list[Note], audio=None, sample_rate: int | None = None, *,
    rhythm: Rhythm | None = None, algorithm_version: str | None = None, melody_review=(), tempo_candidates=(),
) -> dict:
    if not notes:
        raise ValueError("这段音频中没有可用的主唱音符。请换一段歌声更清楚的片段重新识别。")
    modern = rhythm is not None
    indexed, review = (list(enumerate(notes, 1)), list(melody_review)) if modern else smooth_fragments(
        notes, segment["start_s"],
    )
    melody = [note for _, note in indexed]
    key = estimate_key(melody)
    if rhythm is None:
        rhythm = estimate_rhythm(melody, segment["duration_s"], audio, sample_rate)
    duration = segment["duration_s"]
    for division in ((TICKS_PER_QUARTER, 8, 16) if modern else (TICKS_PER_QUARTER,)):
        rhythm = replace(
            rhythm, ticks_per_quarter=division,
            first_beat_tick=rhythm.first_beat_tick * division // rhythm.ticks_per_quarter,
        )
        if modern:
            first_tick = floor(rhythm.tick_position(0) + 1e-6)
            last_tick = max(first_tick + 1, ceil(rhythm.tick_position(duration) - 1e-6))
        else:
            first_tick = rhythm.tick_at(0)
            last_tick = max(first_tick + 1, rhythm.tick_at(duration))
        pitched, extra_review = quantize_notes(indexed, rhythm, key, segment, first_tick, last_tick)
        if len(pitched) == len(indexed):
            break

    measures = measure_spans(rhythm, first_tick, last_tick, duration)
    general_review = []
    if key["uncertain"]:
        general_review.append({"code": "key_uncertain", "message": "音高对调性的提示不够集中，请确认调号。"})
    if rhythm.beat_uncertain:
        general_review.append({"code": "tempo_uncertain", "message": (
            "这段的拍点依据较少，简谱时值暂估。" if modern else "拍点的规律不够明显，试听速度为暂估。"
        )})
    if rhythm.meter_uncertain:
        general_review.append({"code": "meter_uncertain", "message":
                               f"重拍位置不够明显，暂按 {rhythm.numerator}/{rhythm.denominator} 划分小节。"})
    if not pitched:
        raise ValueError("没有可排成简谱的主唱音符。请换一段歌声更清楚的片段。")

    score = {
        "schema_version": 1,
        "source": source, "segment": segment, "key": key,
        "tempo": {
            "bpm": round(60 / rhythm.pulse_s, 2),
            "beat_unit": "dotted_quarter" if rhythm.denominator == 8 else "quarter",
            "first_beat_s": round(rhythm.pulse_phase_s % rhythm.pulse_s, 4),
            "uncertain": rhythm.beat_uncertain,
            "basis": rhythm.basis, "onset_count": rhythm.onset_count,
            "pulse_agreement": round(rhythm.pulse_agreement, 3),
        },
        "meter": {
            "numerator": rhythm.numerator, "denominator": rhythm.denominator,
            "downbeat_origin_s": round(rhythm.bar_origin_s, 4),
            "first_downbeat_s": round(rhythm.bar_origin_s % (rhythm.bar_ticks * rhythm.seconds_per_tick), 4),
            "uncertain": rhythm.meter_uncertain, "accent_agreement": round(rhythm.accent_agreement, 3),
        },
        "grid": {
            "ticks_per_quarter": rhythm.ticks_per_quarter, "seconds_per_tick": round(rhythm.seconds_per_tick, 9),
            "start_tick": first_tick, "end_tick": last_tick,
        },
        "events": add_rests(pitched, first_tick, last_tick), "measures": measures,
        "phrases": group_phrases(pitched, review + extra_review, max(0.40, 0.82 * rhythm.pulse_s)),
        "review": general_review,
    }
    if modern:
        position = rhythm.tick_position(0)
        first_pulse = ceil(position / rhythm.pulse_ticks - 1e-6) * rhythm.pulse_ticks
        first_bar = ceil(position / rhythm.bar_ticks - 1e-6) * rhythm.bar_ticks
        offset = segment["start_s"]
        beats = [
            (rhythm.first_beat_tick + index * rhythm.pulse_ticks, round(offset + time, 6))
            for index, time in enumerate(rhythm.beat_times_s) if -1e-6 <= time < duration - 1e-6
        ]
        score["tempo"].update(first_beat_s=round(rhythm.time_at_tick(first_pulse), 6),
                              beat_times_source_s=[time for _, time in beats], candidates_bpm=list(tempo_candidates))
        score["meter"].update(first_downbeat_s=round(rhythm.time_at_tick(first_bar), 6),
                              downbeat_times_source_s=[time for tick, time in beats if tick % rhythm.bar_ticks == 0])
        score["grid"].update(beat_times_s=rhythm.beat_times_s, first_beat_tick=rhythm.first_beat_tick,
                             pulse_ticks=rhythm.pulse_ticks)
        score.update(algorithm_version=algorithm_version,
                     default_audition="timing" if rhythm.beat_uncertain or rhythm.meter_uncertain else "score")
    return score
