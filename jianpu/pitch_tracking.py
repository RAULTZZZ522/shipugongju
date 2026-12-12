"""Select a monophonic melody from note candidates and a continuous vocal pitch track."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
from scipy import ndimage, signal

from .melody import Note
from .notation import MAJOR_SCALE, estimate_key
from .pipeline import pitch_signal


PITCH_RATE = 22050
HOP = 256
FRAME_S = HOP / PITCH_RATE


def vocal_track(vocals: np.ndarray):
    import librosa

    voice = signal.resample_poly(pitch_signal(vocals), 1, 2)
    frequency, voiced, probability = librosa.pyin(
        voice, fmin=65, fmax=1300, sr=PITCH_RATE, frame_length=1536, hop_length=HOP,
        n_thresholds=40, resolution=0.2,
    )
    midi = np.where(voiced & np.isfinite(frequency), librosa.hz_to_midi(frequency), -100.0)
    rms = librosa.feature.rms(y=voice, frame_length=768, hop_length=HOP)[0]
    return midi, np.where(voiced, probability, 0.0), rms


def best_path(emission: np.ndarray, attacks: np.ndarray, pitches: np.ndarray) -> np.ndarray:
    # State zero is a rest. A fresh attack makes a note transition less costly.
    distance = np.abs(pitches[:, None] - pitches[None, :])
    transition = np.full((len(pitches) + 1, len(pitches) + 1), 1.9)
    transition[1:, 1:] = 2.1 + 0.06 * np.minimum(distance, 12) + 0.8 * (distance == 12)
    transition[:, 0] = 1.15
    np.fill_diagonal(transition, 0)
    changing = ~np.eye(len(transition), dtype=bool)
    history = np.empty(emission.shape, dtype=np.int16)
    value = emission[0] - transition[0]
    states = np.arange(len(value))
    for frame in range(1, len(emission)):
        choices = value[:, None] - transition + changing * attacks[frame]
        history[frame] = choices.argmax(axis=0)
        value = choices[history[frame], states] + emission[frame]
    path = np.empty(len(emission), dtype=np.int16)
    path[-1] = value.argmax()
    for frame in range(len(emission) - 1, 0, -1):
        path[frame - 1] = history[frame, path[frame]]
    return path


def split_repeated_note(start: int, end: int, pitch: int, events: list[Note],
                        rms: np.ndarray, voicing: np.ndarray) -> list[int]:
    # Both a repeated pitch candidate and a brief loss of voicing can indicate
    # a new syllable. Require a dip and a fresh attack in the vocal envelope.
    valleys = []
    interruptions = []
    # A consonant can keep the signal well above silence for most of the
    # interruption. Compare the dip with voiced frames on *both* sides.
    weak = voicing[start:end] < 0.20
    edges = np.flatnonzero(np.diff(np.r_[False, weak, False]))
    for left, right in edges.reshape(-1, 2):
        if not (3 <= right - left <= 15 and left >= 5 and right <= end - start - 5):
            continue
        a, b = start + left, start + right
        if min(voicing[a - 5:a].max(), voicing[b:b + 5].max()) < 0.55:
            continue
        level = min(rms[max(start, a - 8):a].max(), rms[b:min(end, b + 8)].max())
        if np.count_nonzero(rms[a:b] < 0.58 * level) < 2:
            continue
        # Keep the consonant with its new syllable, excluding actual silence.
        quiet = np.flatnonzero(rms[a:b] < 0.12 * level)
        at = a + int(quiet[-1]) + 1 if len(quiet) else a
        interruptions.append((a, b))
        valleys.append(at)

    matching = [note for note in events if note.midi == pitch]
    for previous, current in zip(matching, matching[1:]):
        at = round(current.start_s / FRAME_S)
        if not start < at < end or not -0.045 <= current.start_s - previous.end_s <= 0.12:
            continue
        left, right = max(start, at - 7), min(end, at + 3)
        at = left + int(np.argmin(rms[left:right]))
        if at - start < 6 or end - at < 6 or any(a - 3 <= at <= b + 3 for a, b in interruptions):
            continue
        before = rms[max(start, at - 8):at - 1]
        after = rms[at + 2:min(end, at + 10)]
        threshold = 0.50 * min(before.max(), after.max())
        if np.count_nonzero(rms[at - 1:at + 2] < threshold) >= 2:
            valleys.append(at)
    cuts = [start]
    for at in sorted(set(valleys)):
        if at - cuts[-1] >= 6 and end - at >= 6:
            cuts.append(at)
    return cuts + [end]


def original_silence(audio: np.ndarray) -> np.ndarray:
    import librosa

    reduced = signal.resample_poly(audio, 1, 2, axis=0)
    rms = librosa.feature.rms(y=reduced.T, frame_length=768, hop_length=HOP).max(axis=(0, 1))
    silence_floor = min(0.00022, max(0.000004, 0.012 * float(np.percentile(rms, 95))))
    # A gap in the original can reveal a new attack blurred by source separation.
    return ndimage.binary_opening(rms < silence_floor, structure=np.ones(3, dtype=bool))


def vocal_onset(note: Note, previous_end: int, rms, midi, probability, silence, floor: float) -> float:
    """A consonant can precede the stable pitch that identifies a sung note."""
    first = round(note.start_s / FRAME_S + 0.5)
    left = max(previous_end, first - 20, 0)
    if note.uncertain or note.end_s - note.start_s < 0.09 or first - left < 2:
        return note.start_s
    head_level = np.percentile(rms[first:first + 7], 70)
    quiet = silence[left:first] | (rms[left:first] < max(0.75 * floor, 0.095 * head_level))
    other = (probability[left:first] > 0.50) & (np.abs(midi[left:first] - note.midi) > 1.5)
    pauses = np.flatnonzero(quiet | other)
    if not len(pauses) and left > previous_end:
        return note.start_s
    onset = left + int(pauses[-1]) + 1 if len(pauses) else left
    return min(note.start_s, max(0.0, (onset - 0.5) * FRAME_S))


def smooth_vocal_turns(notes: list[Note], rms, midi, voicing, silence) -> list[Note]:
    """Collapse vibrato and short pitch scoops within one sustained syllable."""
    def stable(note: Note) -> bool:
        start, end = (round(t / FRAME_S + 0.5) for t in (note.start_s, note.end_s))
        center = (np.abs(midi[start:end] - note.midi) < 0.26) & (voicing[start:end] >= 0.6)
        return np.count_nonzero(center) >= max(5, 0.55 * len(center))

    def continuous(left: Note, right: Note) -> bool:
        if abs(left.midi - right.midi) != 1 or right.start_s - left.end_s > 0.026:
            return False
        at = round((left.end_s + right.start_s) / (2 * FRAME_S))
        span = slice(max(0, at - 4), at + 5)
        level = rms[span]
        # A clean semitone step (including a short passing tone) is not
        # vibrato. Protect it even in legato singing without a level drop.
        if stable(left) and stable(right):
            return False
        return (not silence[span].any() and np.count_nonzero(midi[span] < 0) < 2
                and level.min() > 0.42 * level.max())

    def duration(n: Note) -> float:
        return n.end_s - n.start_s

    result: list[Note] = []
    index = 0
    while index < len(notes):
        first = notes[index]
        end = index + 1
        while end < len(notes) and continuous(notes[end - 1], notes[end]):
            if end > index + 1 and (notes[end].midi != notes[end - 2].midi or duration(notes[end - 1]) > 0.16):
                break
            end += 1
        if end - index >= 3:
            # Repeated oscillations straddling a semitone boundary. The
            # dominant pitch is the one sustained for more voiced time.
            run = notes[index:end]
            weights = {}
            for n in run:
                weights[n.midi] = weights.get(n.midi, 0) + duration(n) * n.strength
            pitch = max(weights, key=weights.get)
            result.append(replace(first, end_s=run[-1].end_s, midi=pitch,
                                  strength=max(n.strength for n in run if n.midi == pitch)))
            index = end
            continue
        if end == index + 2:
            second = notes[index + 1]
            short, long = sorted((first, second), key=duration)
            scoop = short is first and not stable(short) and duration(short) < min(0.17, 0.87 * duration(long))
            if scoop or duration(short) < min(0.15, 0.67 * duration(long)):
                result.append(replace(long, start_s=first.start_s, end_s=second.end_s))
                index = end
                continue
        result.append(first)
        index += 1
    return result


def check_pitch_centers(notes: list[Note], midi, probability, rms) -> list[Note]:
    """Resolve borderline semitones using the sung vowel within each note."""
    if not notes:
        return []
    key = estimate_key(notes)
    scale = {(key["do_midi"] + step) % 12 for step in MAJOR_SCALE}
    count = Counter(n.midi for n in notes)
    held = np.zeros(12)
    for n in notes:
        held[n.midi % 12] += n.strength * min(0.45, n.end_s - n.start_s)
    result = []
    for n in notes:
        a, b = (round(t / FRAME_S + 0.5) for t in (n.start_s, n.end_s))
        local, level = midi[a:b], rms[a:b]
        weights = probability[a:b] * (level / (level.max(initial=0) + 1e-8)) ** 0.55
        weights[(np.abs(local - n.midi) > 2.5) | (weights < 0.14)] = 0
        if weights.sum() > 1:
            drift = float(np.average(local, weights=weights)) - n.midi
            neighbor = n.midi + (1 if drift > 0 else -1)
            # Give a small tie-break to well-supported scale degrees. Never
            # snap an in-tune accidental to the key or move more than one step.
            familiar = (held[neighbor % 12] > held[n.midi % 12]
                        or (count[neighbor] > 0 and count[n.midi] == 1))
            in_key = neighbor % 12 in scale and n.midi % 12 not in scale
            threshold = 0.40 if familiar and in_key else 0.50
            if 35 <= neighbor <= 89 and abs(drift) >= threshold:
                n = replace(n, midi=neighbor, uncertain=True)
        result.append(n)
    return result


def refine_melody(events, vocals: np.ndarray, duration: float, original: np.ndarray) -> tuple[list[Note], list[dict]]:
    candidates = sorted((Note(max(0, float(start)), min(duration, float(end)), int(midi), float(strength))
                         for start, end, midi, strength, _ in events), key=lambda note: note.start_s)
    candidates = [note for note in candidates if 35 <= note.midi <= 89 and note.end_s - note.start_s >= 0.053]
    continuous, probability, rms = vocal_track(vocals)
    silence = original_silence(original)
    frames = np.arange(len(continuous)) * FRAME_S
    pitches = np.arange(35, 90)
    support = np.zeros((len(frames), len(pitches)))
    attacks = np.zeros_like(support)
    for note in candidates:
        first, last = np.searchsorted(frames, (note.start_s, note.end_s))
        column = note.midi - pitches[0]
        support[first:last, column] = np.maximum(support[first:last, column], note.strength)
        attacks[max(0, first - 2):first + 3, column] = 0.85
        if duration - note.end_s < 0.11:
            steady = (np.abs(continuous[last:] - note.midi) < 0.65) & (probability[last:] >= 0.52)
            support[last:, column] = np.maximum(support[last:, column], steady * note.strength * 0.9)

    # Continuous pitch can nudge a candidate by a semitone, or disambiguate its octave.
    adjacent = ndimage.maximum_filter1d(support, size=3, axis=1, mode="constant")
    octave = np.zeros_like(support)
    octave[:, 12:] = support[:, :-12]
    octave[:, :-12] = np.maximum(octave[:, :-12], support[:, 12:])
    agreement = np.exp(-0.5 * ((continuous[:, None] - pitches) / 0.64) ** 2)
    trust = probability[:, None]
    steady_fit = ndimage.uniform_filter1d(trust * agreement, 9, axis=0, mode="nearest")
    octave_weight = np.where(steady_fit >= 0.65, 1.0, 0.72)
    correction = np.maximum(adjacent * 0.84, octave * octave_weight) * (trust >= 0.68) * (agreement >= 0.71)
    active = np.maximum(support, correction)
    floor = max(0.0005, 0.056 * float(np.percentile(rms, 90)))
    # A sustained, confidently voiced pitch can fill a missing candidate. A
    # brief pitch glide or a quiet separation residual cannot start this path.
    rescue = (steady_fit > 0.72) & (agreement > 0.70) & (rms[:, None] >= 1.6 * floor)
    rescue &= (support.max(axis=1) < 0.30)[:, None] & ~silence[:, None]
    rescue = ndimage.binary_opening(rescue, structure=np.ones((9, 1), dtype=bool))
    active = np.maximum(active, rescue * 0.70)
    quiet = np.clip(1 - rms / floor, 0, 1)
    pitch_score = (
        1.48 * active - 0.67 + trust * (1.58 * agreement - 0.73)
        - 0.19 * (trust < 0.16) - 0.57 * quiet[:, None]
    )
    pitch_score[active == 0] = -2.4
    pitch_score[silence] = -2.4
    emission = np.column_stack((np.zeros(len(frames)), pitch_score))
    # Add gentle evidence from the vocal envelope for note attacks even when Basic Pitch is late.
    increase = np.maximum(0, np.diff(rms, prepend=rms[0]))
    envelope_attack = 0.36 * np.minimum(1, increase / max(1e-5, 2 * np.quantile(increase, 0.9)))
    attacks = np.column_stack((np.zeros(len(frames)), attacks + envelope_attack[:, None]))
    path = best_path(emission, attacks, pitches)
    edges = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
    notes = []
    review = []
    for left, right in zip(edges, edges[1:]):
        state = path[left]
        if state == 0:
            continue
        pitch = int(pitches[state - 1])
        cuts = split_repeated_note(left, right, pitch, candidates, rms, probability)
        for first, last in zip(cuts, cuts[1:]):
            span = slice(first, last)
            pitch_fit = probability[span] * agreement[span, state - 1]
            direct = support[span, state - 1]
            strong = max(float(np.mean(direct)), float(np.mean(pitch_fit)))
            length = (last - first) * FRAME_S
            if length < 0.058 or (length < 0.10 and strong < 0.52):
                continue
            conflict = np.mean((probability[span] >= 0.54) & (agreement[span, state - 1] < 0.40))
            strength = min(1.0, 0.64 * float(np.mean(active[span, state - 1])) + 0.48 * float(np.mean(pitch_fit)))
            start_s, end_s = max(0, (first - 0.5) * FRAME_S), min(duration, (last - 0.5) * FRAME_S)
            if end_s <= start_s:
                continue
            notes.append(Note(start_s, end_s, pitch, strength, bool(conflict > 0.24 or strong < 0.50)))
            if conflict > 0.24 or np.mean((octave[span, state - 1] > direct) & (pitch_fit > 0.65)) > 0.5:
                review.append({"code": "possible_wrong_pitch", "source_start_s": start_s, "source_end_s": end_s,
                               "message": "两种识别对音高有分歧，请核对原唱。"})
            elif length < 0.14 and (float(np.mean(pitch_fit)) < 0.38 or float(np.mean(direct)) < 0.30):
                review.append({"code": "possible_extra", "source_start_s": start_s, "source_end_s": end_s,
                               "message": "这处短音的证据较弱，请核对是否单独唱了一个音。"})

    # Brief turns of a sung vowel can interrupt a sustained note without a new attack.
    joined: list[Note] = []
    absorbed = -1
    for index, note in enumerate(notes):
        if index == absorbed:
            continue
        if joined and index + 1 < len(notes) and note.end_s - note.start_s < 0.14:
            previous, following = joined[-1], notes[index + 1]
            # Brief octave errors can interrupt a sustained vowel.
            if (previous.midi == following.midi and abs(note.midi - previous.midi) == 12
                    and min(previous.end_s - previous.start_s, following.end_s - following.start_s) >= 0.10
                    and note.start_s - previous.end_s <= 0.02 and following.start_s - note.end_s <= 0.02):
                left, right = np.searchsorted(frames, (previous.end_s - 0.04, note.start_s + 0.04))
                local = rms[left:right]
                if len(local) and local.min() > 0.60 * max(floor, float(local.max())):
                    joined[-1] = replace(previous, end_s=following.end_s,
                                         uncertain=previous.uncertain or following.uncertain)
                    absorbed = index + 1
                    continue
        if joined and joined[-1].midi == note.midi and 0 < note.start_s - joined[-1].end_s <= 0.026:
            previous = joined[-1]
            first, last = np.searchsorted(frames, [previous.end_s, note.start_s])
            if not np.any(silence[first:last]):
                joined[-1] = replace(previous, end_s=note.end_s, uncertain=previous.uncertain or note.uncertain)
                continue
        joined.append(note)

    joined = smooth_vocal_turns(joined, rms, continuous, probability, silence)
    onsets = {}
    previous_end = 0
    for index, note in enumerate(joined):
        onset = vocal_onset(note, previous_end, rms, continuous, probability, silence, floor)
        onsets[note.start_s, note.end_s] = onset
        joined[index] = replace(note, start_s=onset)
        previous_end = round(note.end_s / FRAME_S + 0.5)
    review = [{**item, "source_start_s": onsets[interval]} for item in review
              if (interval := (item["source_start_s"], item["source_end_s"])) in onsets]
    for candidate in candidates:
        if candidate.strength < 0.40 or candidate.end_s - candidate.start_s < 0.09:
            continue
        if any(note.start_s < candidate.end_s and note.end_s > candidate.start_s for note in joined):
            continue
        first, last = np.searchsorted(frames, [candidate.start_s, candidate.end_s])
        if last > first and float(np.max(rms[first:last])) >= floor:
            review.append({"code": "possible_voice", "source_start_s": candidate.start_s,
                           "source_end_s": candidate.end_s, "message": "这处有候选音，发声证据较弱，暂留作休止。"})
    return check_pitch_centers(joined, continuous, probability, rms), review
