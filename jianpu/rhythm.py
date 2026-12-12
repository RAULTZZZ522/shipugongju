from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import ceil, floor, gcd

import numpy as np
from scipy import ndimage, signal

from .melody import Note


TICKS_PER_QUARTER = 4
ACCENT_PATTERNS = {
    2: (1.0, 0.42),
    3: (1.0, 0.42, 0.42),
    4: (1.0, 0.42, 0.58, 0.42),
}


@dataclass(frozen=True)
class Rhythm:
    pulse_s: float
    pulse_phase_s: float
    bar_origin_s: float
    numerator: int
    denominator: int
    onset_count: int
    pulse_agreement: float
    accent_agreement: float
    beat_uncertain: bool
    meter_uncertain: bool
    basis: str
    beat_times_s: tuple[float, ...] = ()
    first_beat_tick: int = 0
    ticks_per_quarter: int = TICKS_PER_QUARTER

    @property
    def pulse_ticks(self) -> int:
        return self.ticks_per_quarter * (3 if self.denominator == 8 else 2) // 2

    @property
    def seconds_per_tick(self) -> float:
        return self.pulse_s / self.pulse_ticks

    @property
    def bar_ticks(self) -> int:
        return self.numerator * (4 * self.ticks_per_quarter // self.denominator)

    def tick_at(self, time_s: float) -> int:
        return round(self.tick_position(time_s))

    def tick_position(self, time_s: float) -> float:
        if self.beat_times_s:
            return anchored_tick(time_s, self.beat_times_s, self.first_beat_tick, self.pulse_ticks)
        return (time_s - self.bar_origin_s) / self.seconds_per_tick

    def time_at_tick(self, tick: int) -> float:
        if not self.beat_times_s:
            return self.bar_origin_s + tick * self.seconds_per_tick
        return anchored_time(tick, self.beat_times_s, self.first_beat_tick, self.pulse_ticks)


def anchored_time(tick: int, times, first_tick: int, pulse_ticks: int) -> float:
    position = (tick - first_tick) / pulse_ticks
    left = min(max(0, floor(position)), len(times) - 2)
    return times[left] + (times[left + 1] - times[left]) * (position - left)


def anchored_tick(time_s: float, times, first_tick: int, pulse_ticks: int) -> float:
    left = min(max(0, bisect_right(times, time_s) - 1), len(times) - 2)
    fraction = (time_s - times[left]) / (times[left + 1] - times[left])
    return first_tick + (left + fraction) * pulse_ticks


def audio_onsets(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    # Average channel magnitudes so phase differences in stereo do not hide onsets.
    target_rate = 11025
    factor = gcd(sample_rate, target_rate)
    wave = signal.resample_poly(audio, target_rate // factor, sample_rate // factor, axis=0)
    if len(wave) < 512:
        return np.empty(0), np.empty(0)
    _, times, spectrum = signal.stft(
        wave, fs=target_rate, nperseg=512, noverlap=448, padded=False, axis=0,
    )
    magnitudes = np.abs(spectrum).mean(axis=1)
    flux = np.maximum(np.diff(magnitudes, axis=1, prepend=magnitudes[:, :1]), 0).sum(axis=0)
    flux = ndimage.gaussian_filter1d(flux, 1)
    peaks, _ = signal.find_peaks(flux, distance=12, prominence=0.06 * float(flux.max()))
    salience = flux[peaks].astype(float)
    if len(salience):
        salience = np.minimum(salience, np.quantile(salience, 0.92))
    return times[peaks], salience


def pulse_evidence(times, weights, period, phase, duration):
    positions = (times - phase) / period
    indices = np.round(positions).astype(int)
    errors = np.abs(positions - indices)
    first = ceil(-phase / period - 0.05)
    last = floor((duration - phase) / period + 0.05)
    beats = np.arange(first, last + 1)
    accents = np.zeros(len(beats))
    near = (errors <= 0.14) & (indices >= first) & (indices <= last)
    np.maximum.at(accents, indices[near] - first, weights[near])
    alignment = float(np.average(np.exp(-0.5 * (errors / 0.105) ** 2), weights=weights))
    return beats, accents, alignment


def fit_pulse(times, weights, duration):
    bpms = np.arange(54.0, 191.0, 0.25)
    coherent = weights @ np.exp(2j * np.pi * times[:, None] * bpms / 60)
    agreement = np.abs(coherent) / weights.sum()
    peaks, _ = signal.find_peaks(agreement)
    candidates = np.unique(np.append(peaks, np.argmax(agreement)))
    ranked = []
    for index in candidates[np.argsort(agreement[candidates])[-12:]]:
        period = 60 / float(bpms[index])
        phase = float(np.angle(coherent[index]) / (2 * np.pi) * period)
        if abs(phase) < 0.018:
            phase = 0.0
        beats, accents, alignment = pulse_evidence(times, weights, period, phase, duration)
        coverage = np.count_nonzero(accents) / max(1, len(beats))
        coherence = float(agreement[index])
        fit = float(alignment * (0.55 + 0.45 * coverage) * (0.45 + 0.55 * coherence))
        # A 6/8 pulse often competes with a faster 3/4 grid. Favor the pulse
        # that explains both subdivisions and the alternating main accents.
        if coverage >= 0.66 and has_compound_subdivision(times, weights, period, phase):
            group, _, accent_fit, accent_reliable = fit_meter(beats, accents)
            if group == 2 and accent_reliable:
                fit += 0.10 * accent_fit
        ranked.append((fit, period, phase, coherence, alignment, coverage, beats, accents))
    ranked.sort(key=lambda item: item[0], reverse=True)
    fit, period, phase, coherence, alignment, coverage, beats, accents = ranked[0]
    other_fit = max((item[0] for item in ranked[1:] if abs(item[1] / period - 1) > 0.04), default=0.0)
    compound = has_compound_subdivision(times, weights, period, phase)
    coherence_floor, alignment_floor = (0.22, 0.47) if compound else (0.38, 0.53)
    reliable = (
        len(beats) >= 6 and coherence >= coherence_floor and alignment >= alignment_floor
        and coverage >= 0.66 and fit - other_fit >= 0.055
    )
    return period, phase, coherence, beats, accents, reliable


def fit_meter(beats: np.ndarray, accents: np.ndarray) -> tuple[int, int, float, bool]:
    if len(beats) < 6 or np.ptp(accents) <= 1e-9:
        return 4, 0, 0.0, False
    centered = accents - accents.mean()
    norm = np.linalg.norm(centered)
    candidates = []
    for count, pattern in ACCENT_PATTERNS.items():
        if len(beats) < count * 2 or np.count_nonzero(np.bincount(beats % count)) < count:
            continue
        for offset in range(count):
            template = np.asarray(pattern)[(beats - offset) % count]
            template = template - template.mean()
            similarity = float(np.dot(centered, template) / (norm * np.linalg.norm(template)))
            candidates.append((similarity, count, offset))
    if not candidates:
        return 4, 0, 0.0, False
    agreement, count, offset = max(candidates)
    alternative = max((item[0] for item in candidates if item[1] != count), default=0.0)
    relative_range = float(np.ptp(accents) / accents.max())
    reliable = agreement >= 0.58 and agreement - alternative >= 0.065 and relative_range >= 0.28
    return count, offset, agreement, reliable


def has_compound_subdivision(times, weights, period, phase) -> bool:
    fractions = ((times - phase) / period) % 1
    first = np.abs(fractions - 1 / 3) < 0.066
    second = np.abs(fractions - 2 / 3) < 0.066
    halfway = np.abs(fractions - 0.5) < 0.075
    ternary = weights[first | second].sum()
    return bool(
        min(first.sum(), second.sum()) >= 3
        and ternary >= 0.11 * weights.sum()
        and ternary >= 2.3 * weights[halfway].sum()
    )


def estimate_rhythm(notes: list[Note], duration_s: float, audio, sample_rate: int | None) -> Rhythm:
    times, weights = audio_onsets(audio, sample_rate) if audio is not None else (np.empty(0), np.empty(0))
    basis = "audio_onsets"
    if len(times) < 6:
        times = np.array([note.start_s for note in notes])
        weights = np.array([0.25 + 0.75 * note.strength for note in notes])
        basis = "note_onsets"
    if len(times) < 4:
        period = 0.5
        phase = float(times[0] % period)
        return Rhythm(period, phase, phase - 2 if phase else 0.0, 4, 4, len(times), 0.0, 0.0, True, True, basis)

    period, phase, coherence, beats, accents, pulse_reliable = fit_pulse(times, weights, duration_s)
    count, offset, accent_fit, meter_reliable = fit_meter(beats, accents)
    meter_reliable = pulse_reliable and meter_reliable and basis == "audio_onsets"
    if not meter_reliable:
        count, offset = 4, 0
    compound = count == 2 and has_compound_subdivision(times, weights, period, phase)
    bar_period = count * period
    bar_phase = (phase + offset * period) % bar_period
    bar_origin = 0.0 if min(bar_phase, bar_period - bar_phase) < 0.018 else bar_phase - bar_period
    return Rhythm(
        period, phase, bar_origin, 6 if compound else count, 8 if compound else 4,
        len(times), coherence, accent_fit, not pulse_reliable or basis != "audio_onsets",
        not meter_reliable, basis,
    )
