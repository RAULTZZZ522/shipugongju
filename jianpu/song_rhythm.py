"""Track individual beats and downbeat evidence on the original recording."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from .rhythm import ACCENT_PATTERNS, Rhythm, TICKS_PER_QUARTER, fit_meter


RATE = 11025
HOP = 128
FRAME_S = HOP / RATE
FFT = 1024


@dataclass(frozen=True)
class SongBeats:
    times: tuple[float, ...]
    supported: tuple[bool, ...]
    period: float
    group: int
    offset: int
    beat_confidence: float
    meter_confidence: float
    meter_uncertain: bool
    alternatives_bpm: tuple[float, ...] = ()
    compound: bool = False

    def selection(self, start: float, end: float) -> Rhythm:
        first, last = bisect_left(self.times, start), bisect_right(self.times, end)
        left = min(max(0, first - 1), len(self.times) - 2)
        right = max(left + 2, min(len(self.times), last + 1))
        times = tuple(round(time - start, 9) for time in self.times[left:right])
        supported = self.supported[first:last]
        locally_trusted = len(supported) >= 4 and sum(supported) >= 0.58 * len(supported)
        pulse_ticks = TICKS_PER_QUARTER * (3 if self.compound else 2) // 2
        return Rhythm(
            self.period, times[0], self.times[self.offset] - start, 6 if self.compound else self.group,
            8 if self.compound else 4, sum(supported), self.beat_confidence, self.meter_confidence,
            not locally_trusted or self.beat_confidence < 0.28, self.meter_uncertain or not locally_trusted,
            "song_beat_track", times, (left - self.offset) * pulse_ticks,
        )


def onset_features(path, frames: int, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import librosa

    # Feature blocks share context. Only the central feature frames enter the global beat tracker.
    factor = sample_rate // RATE
    original_hop = factor * HOP
    total = (frames - 1) // original_hop + 1
    frequencies = np.fft.rfftfreq(FFT, 1 / RATE)
    bands = ((32, 122), (122, 330), (330, 2100), (2100, 5500))
    mask = [(frequencies >= low) & (frequencies < high) for low, high in bands]
    flux = np.zeros((4, total))
    bass = np.zeros(total)
    block = round(32 / FRAME_S)
    overlap = 16
    with sf.SoundFile(path) as song:
        for first in range(0, total, block):
            last = min(total, first + block)
            origin = max(0, first - overlap)
            song.seek(origin * original_hop)
            samples = song.read(min(frames, (last + overlap) * original_hop) - song.tell(),
                                dtype="float32", always_2d=True)
            audio = signal.resample_poly(samples, 1, factor, axis=0)
            magnitude = np.mean(np.abs(librosa.stft(audio.T, n_fft=FFT, hop_length=HOP)), axis=0) / FFT
            compressed = np.log1p(160 * magnitude)
            changes = np.maximum(0, np.diff(compressed, axis=1, prepend=compressed[:, :1]))
            interval = slice(first - origin, last - origin)
            for index, bins in enumerate(mask):
                flux[index, first:last] = changes[bins, interval].mean(axis=0)
            bass[first:last] = np.linalg.norm(magnitude[mask[0], interval], axis=0)
    scales = np.percentile(flux, 95, axis=1)[:, None]
    normalized = np.minimum(4, flux / np.maximum(scales, 1e-7))
    onset = ndimage.gaussian_filter1d(np.array([0.30, 0.17, 0.30, 0.23]) @ normalized, 0.85)
    low_onset = ndimage.gaussian_filter1d(0.75 * normalized[0] + 0.25 * normalized[1], 1)
    return onset, low_onset, bass


def tempo_correlation(envelope: np.ndarray, max_lag: int) -> np.ndarray:
    center = envelope - np.mean(envelope)
    power = np.dot(center, center)
    if power < 1e-9:
        return np.zeros(max_lag + 1)
    full = signal.correlate(center, center, method="fft")
    correlation = full[len(center) - 1:len(center) + max_lag] / power
    return np.pad(correlation, (0, max_lag + 1 - len(correlation)))


def tempo_options(envelope: np.ndarray) -> tuple[list[float], float]:
    min_lag, max_lag = round(60 / 390 / FRAME_S), round(60 / 25 / FRAME_S)
    correlation = tempo_correlation(envelope, max_lag)
    if len(correlation) <= min_lag:
        return [120.0], 0.0
    lags = np.arange(min_lag, len(correlation))
    bpms = 60 / (lags * FRAME_S)
    # The weak tempo prior resolves ties. The signal can still favor either octave.
    prior = np.exp(-0.5 * (np.log2(bpms / 116) / 0.85) ** 2)
    strength = correlation[lags] * (0.65 + 0.35 * prior)
    base_range = np.flatnonzero((bpms >= 52) & (bpms <= 195))
    peaks, _ = signal.find_peaks(strength)
    peaks = (set(peaks) & set(base_range)) | {base_range[np.argmax(strength[base_range])]}
    best = max(peaks, key=lambda index: strength[index])
    base_lag = lags[best]
    candidates = [base_lag]
    for ratio in (0.5, 2):
        expected = base_lag * ratio
        if min_lag <= expected <= max_lag:
            nearby = np.flatnonzero(np.abs(lags - expected) <= 0.10 * expected)
            candidates.append(int(lags[nearby[np.argmax(strength[nearby])]]))
    return [float(60 / (lag * FRAME_S)) for lag in candidates], float(max(0, correlation[base_lag]))


def local_tempi(onset: np.ndarray, bpm: float) -> np.ndarray:
    period = 60 / (FRAME_S * bpm)
    lags = np.arange(round(0.77 * period), round(1.31 * period) + 1)
    bpm_frames = round(8 / FRAME_S)
    centers = np.arange(0, len(onset), bpm_frames)
    estimates = []
    for center in centers:
        sample = onset[max(0, center - bpm_frames):center + bpm_frames]
        correlation = tempo_correlation(sample, int(lags[-1]))
        score = correlation[lags] - 0.10 * np.abs(np.log(lags / period))
        lag = lags[np.argmax(score)]
        estimates.append(60 / (lag * FRAME_S) if correlation[lag] >= 0.19 else bpm)
    if len(estimates) > 2:
        estimates = ndimage.median_filter(estimates, size=3, mode="nearest")
    return np.interp(np.arange(len(onset)), centers, estimates)


def beat_evidence(beats: np.ndarray, onset: np.ndarray, low: np.ndarray, bass: np.ndarray, bpm: float):
    peaks, _ = signal.find_peaks(onset, distance=round(0.060 / FRAME_S), prominence=max(0.07, 0.11 * np.max(onset)))
    radius = round(0.063 / FRAME_S)
    supported = np.zeros(len(beats), dtype=bool)
    accents = np.zeros(len(beats))
    onset_values = np.zeros(len(beats))
    low_values = np.zeros(len(beats))
    bass_values = np.zeros(len(beats))
    for index, frame in enumerate(beats):
        left, right = max(0, frame - radius), min(len(onset), frame + radius + 1)
        near = peaks[np.searchsorted(peaks, left):np.searchsorted(peaks, right)]
        if len(near):
            quality = onset[near] - 0.035 * np.abs(near - frame)
            frame = near[np.argmax(quality)]
            beats[index] = frame
            supported[index] = True
        onset_values[index] = onset[left:right].max()
        low_values[index] = low[left:right].max()
        bass_values[index] = bass[frame:min(len(bass), frame + 7)].max()
    for values, weight in ((onset_values, 0.20), (low_values, 0.50), (bass_values, 0.30)):
        scale = np.percentile(values, 90)
        accents += weight * np.minimum(2, values / max(1e-9, scale))
    # Check whether strong transients are covered as well as whether beats land on transients.
    nearest = np.minimum(np.searchsorted(beats, peaks), len(beats) - 1)
    distance = np.minimum(abs(beats[nearest] - peaks), abs(beats[np.maximum(nearest - 1, 0)] - peaks))
    elapsed = onset[peaks]
    explained = float(elapsed[distance <= radius].sum() / max(1e-9, elapsed.sum()))
    opposite = np.append(beats[:-1] + (beats[1:] - beats[:-1]) // 2, beats[-1])
    contrast = max(0.0, float(np.mean(onset_values) - np.mean(onset[opposite])))
    tempo_prior = np.exp(-0.5 * (np.log2(bpm / 112) / 0.65) ** 2)
    quality = 0.42 * supported.mean() + 0.25 * explained + 0.21 * contrast + 0.12 * tempo_prior
    return float(quality), supported, accents


def track_song_beats(path, frames: int, sample_rate: int) -> SongBeats:
    import librosa

    onset, low, bass = onset_features(path, frames, sample_rate)
    options, regularity = tempo_options(onset)
    ranked = []
    for option in options:
        tempo = local_tempi(onset, option)
        _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=RATE, hop_length=HOP,
                                           bpm=tempo, tightness=74, trim=False)
        if len(beats) < 4:
            continue
        quality, supported, accents = beat_evidence(beats, onset, low, bass, option)
        ranked.append((quality, beats, supported, accents, option))
    if not ranked:
        return SongBeats((0.0, 0.5), (False, False), 0.5, 4, 0, 0.0, 0.0, True)

    _, beats, supported, accents, chosen = max(ranked, key=lambda trial: trial[0])
    span = min(4, len(beats) - 1)
    period = float(np.median((beats[span:] - beats[:-span]) / span)) * FRAME_S
    group, offset, meter_confidence, meter_reliable = fit_meter(np.arange(len(beats)), accents)
    confidence = float(0.65 * regularity + 0.35 * supported.mean())
    if not meter_reliable or confidence < 0.28 or len(beats) < 12:
        group = 4
        pattern = np.asarray(ACCENT_PATTERNS[4])
        offset = max(range(4), key=lambda phase: np.dot(accents, pattern[(np.arange(len(beats)) - phase) % 4]))
        meter_reliable = False
    compound = False
    if meter_reliable and group == 2:
        one_third = np.round(beats[:-1] + np.diff(beats) / 3).astype(int)
        two_thirds = np.round(beats[:-1] + np.diff(beats) * 2 / 3).astype(int)
        half = (beats[:-1] + beats[1:]) // 2
        compound = bool(min(onset[one_third].mean(), onset[two_thirds].mean()) > 1.35 * onset[half].mean())
    return SongBeats(tuple(round(float(frame * FRAME_S), 6) for frame in beats), tuple(bool(x) for x in supported),
                     period, group, offset, confidence, meter_confidence, not meter_reliable,
                     (chosen, *[option for option in options if option != chosen]), compound)
