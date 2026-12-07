from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MINIMUM_FRAGMENT_S = 0.09
PIANO_RELEASE_SECONDS = 0.54


@dataclass(frozen=True)
class Note:
    start_s: float
    end_s: float
    midi: int
    strength: float
    uncertain: bool = False
    continues_before: bool = False
    continues_after: bool = False

    def record(self, precision: int = 4) -> dict:
        return {
            "start_s": round(self.start_s, precision),
            "end_s": round(self.end_s, precision),
            "duration_s": round(self.end_s - self.start_s, precision),
            "midi": self.midi,
            "pitch": f"{PITCH_NAMES[self.midi % 12]}{self.midi // 12 - 1}",
            "strength": round(self.strength, 4),
            **{flag: True for flag in ("uncertain", "continues_before", "continues_after") if getattr(self, flag)},
        }


def pick_melody(events, duration_s: float) -> list[Note]:
    """Pick one pitch at a time and join uninterrupted spans of the same pitch."""
    candidates = [
        Note(max(0.0, float(start)), min(duration_s, float(end)), int(pitch), float(strength))
        for start, end, pitch, strength, _ in events
    ]
    candidates = [note for note in candidates if note.end_s - note.start_s >= MINIMUM_FRAGMENT_S]
    boundaries = sorted({time for note in candidates for time in (note.start_s, note.end_s)})
    spans: list[Note] = []

    for start, end in zip(boundaries, boundaries[1:]):
        winner = max(
            (note for note in candidates if note.start_s <= start and end <= note.end_s),
            key=lambda note: note.strength,
            default=None,
        )
        if winner is None:
            continue
        if spans and spans[-1].midi == winner.midi and spans[-1].end_s == start:
            previous = spans[-1]
            previous_weight = start - previous.start_s
            new_weight = end - start
            strength = (previous.strength * previous_weight + winner.strength * new_weight) / (end - previous.start_s)
            spans[-1] = replace(previous, end_s=end, strength=strength)
        else:
            spans.append(replace(winner, start_s=start, end_s=end))

    return [span for span in spans if span.end_s - span.start_s >= MINIMUM_FRAGMENT_S]


def piano_release(note: Note, following: Note | None, end_s: float) -> float:
    if following is None:
        return 0.18 if end_s - note.end_s >= 0.26 else PIANO_RELEASE_SECONDS
    gap = max(0.0, following.start_s - note.end_s)
    if gap >= 0.26:
        return 0.18
    duration = note.end_s - note.start_s
    release = min(PIANO_RELEASE_SECONDS, 0.23 + 0.85 * duration)
    if following.midi == note.midi:
        release = min(release, gap + 0.042)
    return release


def synthesize(notes: list[Note], frame_count: int, sample_rate: int, *, ring_out: bool = False) -> np.ndarray:
    import numpy as np

    from .piano import piano_sample

    extra = round(PIANO_RELEASE_SECONDS * sample_rate) if ring_out else 0
    audio = np.zeros(frame_count + extra, dtype=np.float32)
    filled_until = frame_count
    for index, note in enumerate(notes):
        onset = round(note.start_s * sample_rate)
        start = max(0, onset)
        key_end = min(frame_count, round(note.end_s * sample_rate))
        if key_end <= start:
            continue
        following = notes[index + 1] if index + 1 < len(notes) else None
        resonance = piano_release(note, following, frame_count / sample_rate)
        release_frames = round(resonance * sample_rate)
        stop = min(len(audio), key_end + release_frames)
        offset = start - onset
        sample = piano_sample(note.midi, sample_rate)[offset:offset + stop - start]
        voice = sample * (0.75 + 0.25 * note.strength)

        # After lifting the key, let the recorded string keep ringing while the damper takes effect.
        tail = voice[key_end - start:]
        damping = min(0.18 * sample_rate, 0.40 * release_frames)
        if len(tail):
            tail *= np.exp(-np.arange(len(tail), dtype=np.float32) / max(damping, 1))
        fade = min(round(0.048 * sample_rate), len(voice) // 3)
        if fade:
            voice[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            if offset:
                entrance = min(round(0.012 * sample_rate), fade)
                voice[:entrance] *= np.linspace(0, 1, entrance, dtype=np.float32)

        played_until = start + len(voice)
        audio[start:played_until] += voice
        filled_until = max(filled_until, played_until)
    audio = audio[:filled_until]
    peak = np.max(np.abs(audio), initial=0)
    if peak > 0.92:
        audio *= 0.92 / peak
    return audio
