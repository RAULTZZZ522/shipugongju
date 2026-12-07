from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MINIMUM_FRAGMENT_S = 0.09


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


def synthesize(notes: list[Note], frame_count: int, sample_rate: int) -> np.ndarray:
    import numpy as np

    from .piano import piano_sample

    audio = np.zeros(frame_count, dtype=np.float32)
    for note in notes:
        start = max(0, round(note.start_s * sample_rate))
        end = min(frame_count, round(note.end_s * sample_rate))
        if end <= start:
            continue
        sample = piano_sample(note.midi, sample_rate)[:end - start]
        gain = 0.75 + 0.25 * note.strength
        rendered = audio[start:start + len(sample)]
        rendered[:] = sample * gain
        # Damp the struck string at the note boundary, including when the next note is very close.
        fade = min(round(0.055 * sample_rate), len(rendered) // 3)
        if fade:
            rendered[-fade:] *= np.arange(fade - 1, -1, -1) / fade
    return audio
