"""Choose a backing drum part using the recording's percussion, dynamics and tracked beats."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage, signal

from .pipeline import SAMPLE_RATE
from .song_rhythm import SongBeats
from .stems import Stems


LEVEL_HOP = SAMPLE_RATE // 50
PATTERNS = ("gentle", "pop", "half_time", "driving", "rock", "dance", "shuffle", "funk", "bossa", "hiphop")
DEFAULT_SETTINGS = {"mode": "auto", "pattern": "pop", "volume": 100}


def _levels(track: np.ndarray) -> np.ndarray:
    """Stereo RMS in consecutive 20 ms blocks, including a final partial block."""
    power = np.einsum("ij,ij->i", track, track) / track.shape[1]
    starts = np.arange(0, len(power), LEVEL_HOP)
    counts = np.diff(starts, append=len(power))
    return np.sqrt(np.add.reduceat(power, starts) / counts)


def window_levels(stems: Stems) -> np.ndarray:
    backing = _levels(stems.other + stems.bass)
    drums = _levels(stems.drums)
    voice = _levels(stems.vocals)
    return np.column_stack((backing, drums, voice))


def has_recorded_drums(levels: np.ndarray) -> bool:
    backing, drums, voice = levels.T
    # Require audible percussion relative to the rest of the recording. Count short
    # attacks as well as sustained drum energy, so breaks between hits stay intact.
    backing_level = np.maximum(backing, voice)
    reference = np.maximum(0.65 * np.percentile(backing_level, 85), backing_level)
    baseline = ndimage.median_filter(drums, size=11, mode="nearest")
    attacks = ((drums > np.maximum(0.0015, 0.14 * reference))
               & (drums - baseline > np.maximum(0.0009, 0.075 * reference))
               & (drums > 1.7 * baseline))
    peaks, _ = signal.find_peaks(drums, distance=4)
    sustained = drums > np.maximum(0.003, 0.35 * reference)
    return (np.count_nonzero(attacks[peaks]) >= 2
            or np.any(drums > np.maximum(0.009, reference * 0.65))
            or np.count_nonzero(sustained) >= 4 and np.mean(sustained) >= 0.22)


def _pattern(style: str, phase: int, group: int, compound: bool, supported: bool):
    """Yield (fraction of this pulse, kit piece, strength) in performance order."""
    if style == "gentle":
        yield 0, "hat", 0.27 if phase else 0.37
        if phase == 0 and supported:
            yield 0, "kick", 0.31
        return
    if style == "half_time":
        yield 0, "hat", 0.32 if phase else 0.42
        if phase == 0:
            yield 0, "kick", 0.65
        elif phase == (1 if group == 2 else 2):
            yield 0, "snare", 0.56
        return
    backbeat = phase in {2: (1,), 3: (2,), 4: (1, 3)}[group]
    # Keep the last eighth of each dotted beat on its triplet subdivision.
    off = 2 / 3 if compound else 0.5
    late = 5 / 6 if compound else 0.75
    if style == "rock":
        yield 0, "hat", 0.48
        if backbeat:
            yield 0, "snare", 0.84
        elif phase == 0 or group == 4:
            yield 0, "kick", 0.86
        if compound:
            yield 1 / 3, "hat", 0.24
        yield off, "hat", 0.33
        if phase == 0:
            yield off, "kick", 0.62
        return
    if style == "dance":
        yield 0, "kick", 0.79
        if backbeat:
            yield 0, "snare", 0.58
        yield off, "hat", 0.72
        return
    if style == "shuffle":
        yield 0, "hat", 0.47
        yield 0, "snare" if backbeat else "kick", 0.58
        if not backbeat:
            yield 1 / 3, "snare", 0.13
        yield 2 / 3, "hat", 0.34
        return
    if style == "funk":
        yield 0, "hat", 0.46
        if phase == 0:
            yield 0, "kick", 0.76
        elif backbeat:
            yield 0, "snare", 0.70
        yield off / 2, "hat", 0.18
        if phase == 2 and group == 4:
            yield off / 2, "kick", 0.63
        yield off, "hat", 0.36
        if phase == 1:
            yield off, "kick", 0.60
        yield late, "kick" if phase == 0 else "snare", 0.54 if phase == 0 else 0.18
        return
    if style == "bossa":
        # Soft cross-stick against alternating bass notes and anticipations.
        yield 0, "hat", 0.26
        if phase == 0 or (phase == 2 and group == 4):
            yield 0, "kick", 0.46
        if phase == 0 or phase == 3:
            yield 0, "rim", 0.48
        yield off, "hat", 0.34
        if phase in (1, 2):
            yield off, "rim", 0.43
        if backbeat:
            yield late, "kick", 0.34
        return
    if style == "hiphop":
        yield 0, "hat", 0.39
        if phase == 0:
            yield 0, "kick", 0.84
        elif phase == (1 if group == 2 else 2):
            yield 0, "snare", 0.76
        if phase == 1 and group > 2:
            yield off / 2, "kick", 0.62
        yield off, "hat", 0.25
        if phase == 0:
            yield off, "kick", 0.50
        if phase == group - 1:
            for step in range(1, 4):
                yield off + step * (1 - off) / 4, "hat", 0.23 + 0.06 * step
        return

    driving = style == "driving"
    yield 0, "hat", 0.50 if phase % 2 == 0 else 0.40
    if backbeat:
        yield 0, "snare", 0.80 if driving else 0.58
    elif phase == 0 or group == 4:
        yield 0, "kick", 0.82 if driving else 0.60
    divisions = 3 if compound else 2
    for sub in range(1, divisions):
        yield sub / divisions, "hat", 0.42 if driving else 0.30
        if driving and phase == group - 1 and sub == divisions - 1:
            yield sub / divisions, "kick", 0.53


def custom_grid(levels, origin, first, last, beats, strums):
    """Keep excerpt-relative beat intervals, bar phase and dynamics for later revoicing."""
    times = np.rint(np.asarray(beats.times) * SAMPLE_RATE).astype(int) - first
    period = max(1, round(beats.period * SAMPLE_RATE))
    prefix = np.arange(times[0] - period, -period, -period)[::-1] if times[0] > 0 else []
    suffix = np.arange(times[-1] + period, last - first + period, period) if times[-1] < last - first else []
    times = np.concatenate((prefix, times, suffix)).astype(int)
    energy = np.maximum.reduce((levels[:, 0], 0.65 * levels[:, 2], levels[:, 1]))
    a = max(0, (first - origin) // LEVEL_HOP)
    b = (last - origin + LEVEL_HOP - 1) // LEVEL_HOP
    reference = max(0.001, float(np.percentile(energy[a:b], 90)))
    pulses = []
    for _, left, right in strums:
        begin = max(0, int(np.searchsorted(times, left, side="right")) - 1)
        end = min(len(times) - 1, int(np.searchsorted(times, right)))
        anchor = beats.offset + len(prefix) if left == 0 else min(
            (begin, min(begin + 1, len(times) - 1)), key=lambda i: abs(times[i] - left))
        for i in range(begin, end):
            beat, following = int(times[i]), int(times[i + 1])
            lo, hi = max(left, beat), min(right, following)
            if hi <= lo:
                continue
            section = energy[(first + lo - origin) // LEVEL_HOP:(first + hi - 1 - origin) // LEVEL_HOP + 1]
            strength = float(np.percentile(section, 85))
            if strength > 0.00035:
                velocity = round(float(np.clip(np.sqrt(strength / reference), 0.35, 1.12)), 3)
                pulses.append((beat, following, (i - anchor) % beats.group, lo, hi, velocity))
    return {"group": beats.group, "compound": beats.compound, "pulses": pulses}


def score_beats(score: dict, first: int) -> SongBeats:
    """Re-use printed beat positions, even if a saved excerpt starts mid-bar."""
    grid, meter = score["grid"], score["meter"]
    compound = meter["denominator"] == 8
    group = 2 if compound else meter["numerator"]
    pulse = grid.get("pulse_ticks", grid["ticks_per_quarter"] * (3 if compound else 2) // 2)
    period = pulse * grid["seconds_per_tick"]
    if grid.get("beat_times_s"):
        times = grid["beat_times_s"]
        tick = grid["first_beat_tick"]
    else:
        tick = grid["start_tick"] // pulse * pulse
        times = [(t - grid["start_tick"]) * grid["seconds_per_tick"]
                 for t in range(tick, grid["end_tick"] + pulse, pulse)]
    confidence = score["tempo"].get("pulse_agreement", 0)
    return SongBeats(tuple(first / SAMPLE_RATE + t for t in times), (not score["tempo"]["uncertain"],) * len(times),
                     period, group, -(tick // pulse) % group, confidence, 0, meter["uncertain"], compound=compound)


def score_grid(score: dict, strums: list) -> dict:
    """Allow manual patterns immediately on old scores without loading separation models."""
    frames = strums[-1][2]
    levels = np.ones(((frames + LEVEL_HOP - 1) // LEVEL_HOP, 3), dtype=np.float32)
    return custom_grid(levels, 0, 0, frames, score_beats(score, 0), strums)


def drum_marks(plan: dict, choice: str) -> list:
    if choice in PATTERNS:
        plan = custom_plan(plan["grid"], choice)
    if plan.get("mode") == "original":
        return [(frame, "original") for frame in plan.get("accents", ())]
    return [(frame, piece) for frame, piece, _ in plan.get("hits", ())]


def custom_plan(grid, pattern):
    hits = []
    for beat, following, phase, left, right, velocity in grid["pulses"]:
        for fraction, kit, strength in _pattern(pattern, phase, grid["group"], grid["compound"], True):
            frame = beat + round((following - beat) * fraction)
            if left <= frame < right:
                hits.append((frame, kit, strength * velocity))
    return {"hits": hits}


def drum_plan(levels: np.ndarray, origin: int, first: int, last: int, beats: SongBeats,
              strums: list) -> dict:
    """Build a reproducible performance on the printed bars, in excerpt-relative frames."""
    start = (first - origin) // LEVEL_HOP
    grid = custom_grid(levels, origin, first, last, beats, strums)
    stop = (last - origin + LEVEL_HOP - 1) // LEVEL_HOP
    # Look one bar either side (up to the four seconds of shared window context).
    # Drum hits on both sides preserve a break. A distant entrance belongs to
    # another passage and should not silence the automatic part in this one.
    margin = max(1, round(min(4.0, beats.group * beats.period) * SAMPLE_RATE / LEVEL_HOP))
    left, right = max(0, start - margin), min(len(levels), stop + margin)
    before, after = levels[left:start], levels[stop:right]
    if has_recorded_drums(levels[start:stop]) or (
        len(before) and len(after) and has_recorded_drums(before) and has_recorded_drums(after)
    ):
        # Show accents of the isolated recording, without guessing which drum was hit.
        envelope = levels[start:stop, 1]
        peaks, _ = signal.find_peaks(np.pad(envelope, 1), distance=4,
                                     prominence=max(0.0008, float(envelope.max()) * 0.045))
        accents = [int((i - 1 + start) * LEVEL_HOP + origin - first) for i in peaks]
        return {"mode": "original", "grid": grid, "accents": [max(0, t) for t in accents]}

    origin += left * LEVEL_HOP
    levels = levels[left:right]
    # The stored beat times follow the original performance, including tempo changes.
    times = np.asarray(beats.times)
    frames = np.rint(times * SAMPLE_RATE).astype(np.int64) - first
    support = np.asarray(beats.supported)
    music = np.maximum(levels[:, 0], 0.65 * levels[:, 2])
    reference = max(0.001, float(np.percentile(music, 90)))
    quiet_floor = max(0.00035, 0.045 * reference)
    # Use the instruments for attack density where possible, even under a loud singer.
    has_instruments = np.percentile(levels[:, 0], 85) > 0.10 * reference
    dynamics = levels[:, 0] if has_instruments else music
    attacks, properties = signal.find_peaks(
        dynamics, prominence=max(0.0008, 0.12 * np.percentile(dynamics, 90)), distance=4,
    )
    attack_frames = origin + attacks * LEVEL_HOP - first
    hits = []
    styles = set()

    def block(frame: int) -> int:
        return min(len(music) - 1, max(0, (first + frame - origin) // LEVEL_HOP))

    for _, left, right in strums:
        a = max(0, int(np.searchsorted(frames, left, side="right")) - 1)
        b = min(len(frames), int(np.searchsorted(frames, right)))
        if a >= b:
            continue
        vicinity = slice(max(0, a - 2), min(len(support), b + 2))
        nearby = support[vicinity]
        section = music[block(left):block(right - 1) + 1]
        energy = float(np.percentile(section, 80))
        if not nearby.any() or energy < quiet_floor:
            continue
        intervals = np.diff(frames[vicinity])
        pulse = float(np.median(intervals)) if len(intervals) else beats.period * SAMPLE_RATE
        irregular = len(intervals) >= 3 and np.percentile(np.abs(intervals - pulse), 75) > 0.20 * pulse
        steady = nearby.mean() >= 0.55 and beats.beat_confidence >= 0.26 and not irregular
        # Include roughly a pulse on either side so a pickup or a single busy beat
        # does not turn a whole bar into a different groove.
        density_start = max(origin - first, left - pulse)
        density_end = min(origin + len(levels) * LEVEL_HOP - first, right + pulse)
        pulse_count = max(1., (density_end - density_start) / max(1., pulse))
        p, q = np.searchsorted(attack_frames, [density_start, density_end])
        density = (q - p) / pulse_count
        # A softly picked arpeggio can have as many attacks as a forceful strum.
        # Require clear accents above the ringing strings before adding extra kicks.
        local_level = np.percentile(dynamics[block(left):block(right - 1) + 1], 85)
        accents = np.count_nonzero(properties["prominences"][p:q] > max(0.001, 0.38 * local_level)) / pulse_count
        if not steady or energy < max(0.012, 0.52 * reference) or density < 0.65 or accents < 0.40:
            style = "gentle"
        elif density >= 1.55 and accents >= 1.0 and energy >= max(0.028, 0.70 * reference) and has_instruments:
            style = "driving"
        else:
            style = "pop"

        before = len(hits)
        # On older charts the re-estimated downbeat can differ from the saved
        # strum. Anchor full bars to their saved beginning; preserve pickup phase.
        downbeat = beats.offset if left == 0 else min((a, min(a + 1, len(frames) - 1)),
                                                      key=lambda i: abs(frames[i] - left))
        for i in range(a, b):
            beat = int(frames[i])
            next_beat = int(frames[i + 1]) if i + 1 < len(frames) else beat + round(beats.period * SAMPLE_RATE)
            phase = (i - downbeat) % beats.group
            if not support[i] and not steady:
                continue
            for fraction, kit, strength in _pattern(style, phase, beats.group, beats.compound, support[i]):
                frame = beat + round((next_beat - beat) * fraction)
                if left <= frame < min(right, last - first):
                    level = music[block(frame):block(min(right - 1, frame + 2 * LEVEL_HOP)) + 1].max()
                    if level > quiet_floor:
                        velocity = strength * np.clip(np.sqrt(level / reference), 0.35, 1.12)
                        hits.append((frame, kit, round(float(velocity), 3)))
        if len(hits) > before:
            styles.add(style)
    if not hits:
        return {"mode": "quiet", "grid": grid}
    return {"mode": "auto", "grid": grid, "styles": [s for s in ("gentle", "pop", "driving") if s in styles], "hits": hits}


@lru_cache(maxsize=4)
def _kit_sound(kit: str) -> np.ndarray:
    duration = {"kick": 0.34, "snare": 0.20, "hat": 0.085, "rim": 0.09}[kit]
    t = np.arange(round(duration * SAMPLE_RATE)) / SAMPLE_RATE
    if kit == "kick":
        phase = 2 * np.pi * (49 * t + 2.8 * (1 - np.exp(-32 * t)))
        wave = np.sin(phase) * np.exp(-14 * t)
    elif kit == "rim":
        wave = (np.sin(2 * np.pi * 815 * t) + 0.6 * np.sin(2 * np.pi * 1720 * t)) * np.exp(-68 * t)
    else:
        noise = np.random.default_rng(31 if kit == "hat" else 47).standard_normal(len(t))
        bands = (6100, 14500) if kit == "hat" else (850, 8700)
        filt = signal.butter(2, bands, btype="bandpass", fs=SAMPLE_RATE, output="sos")
        wave = signal.sosfilt(filt, noise) * np.exp(-t * (70 if kit == "hat" else 29))
        if kit == "snare":
            wave += 0.70 * np.sin(2 * np.pi * 184 * t) * np.exp(-36 * t)
    wave *= np.minimum(t / 0.0015, 1) * np.minimum(t[::-1] / 0.008, 1)
    volume = {"kick": 0.68, "snare": 0.55, "hat": 0.32, "rim": 0.40}[kit]
    return (wave * (volume / np.max(np.abs(wave)))).astype(np.float32)


def render_drums(plan: dict, frames: int) -> np.ndarray:
    track = np.zeros(frames, dtype=np.float32)
    for start, kit, velocity in plan.get("hits", ()):
        sound = _kit_sound(kit)
        end = min(frames, start + len(sound))
        track[start:end] += velocity * sound[:end - start]
    return track[:, None]
