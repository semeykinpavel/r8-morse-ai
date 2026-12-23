"""Offline CTC prefix search and word spacing."""

import math
from difflib import SequenceMatcher
import numpy as np
from scipy import ndimage, signal
from scipy.signal import welch
from .morse import REVERSE, tokens

RATE = 8000


def envelope(samples: np.ndarray, hz: float, bandwidth: float = 85) -> np.ndarray:
    time = np.arange(len(samples)) / RATE
    baseband = 2 * samples * np.exp(-2j * np.pi * hz * time)
    sos = signal.butter(4, bandwidth, fs=RATE, output="sos")
    return np.abs(signal.sosfiltfilt(sos, baseband, padlen=min(24, len(samples) - 1)))


def intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2], strict=True))


def key_mask(amplitude: np.ndarray, threshold: float, rate: int = RATE) -> np.ndarray:
    mask = amplitude > threshold
    mask = ndimage.binary_closing(mask, structure=np.ones(max(1, round(0.008 * rate))))
    return ndimage.binary_opening(mask, structure=np.ones(max(1, round(0.012 * rate))))


def carrier_ratio(samples, hz):
    frequencies, power = welch(samples, fs=RATE, nperseg=min(1024, len(samples)))
    distance = abs(frequencies - hz)
    near = power[distance <= 46].max(initial=0.0)
    neighbors = power[(distance >= 75) & (distance <= 300)].max(initial=0.0)
    return float(near / max(1e-20, neighbors))


def prefix_beam(log_probs, width=4, top=6):
    beam = {(): (0.0, -math.inf)}
    for frame in log_probs:
        symbols = (
            np.argpartition(frame[1:], -min(top, len(frame) - 1))[
                -min(top, len(frame) - 1) :
            ]
            + 1
        )
        symbols = sorted(int(symbol) for symbol in symbols)
        candidates = {}

        def add(prefix, blank, nonblank):
            old_blank, old_nonblank = candidates.get(prefix, (-math.inf, -math.inf))
            candidates[prefix] = (
                np.logaddexp(old_blank, blank),
                np.logaddexp(old_nonblank, nonblank),
            )

        for prefix, (blank, nonblank) in beam.items():
            total = np.logaddexp(blank, nonblank)
            add(prefix, total + frame[0], -math.inf)
            for symbol in symbols:
                if prefix and symbol == prefix[-1]:
                    add(prefix, -math.inf, nonblank + frame[symbol])
                    add(prefix + (symbol,), -math.inf, blank + frame[symbol])
                else:
                    add(prefix + (symbol,), -math.inf, total + frame[symbol])
        beam = dict(
            sorted(
                candidates.items(), key=lambda row: np.logaddexp(*row[1]), reverse=True
            )[:width]
        )
    return max(beam, key=lambda key: np.logaddexp(*beam[key]))


def timing_words(samples, hz, decoded, *, agreement=0.90, min_ratio=5.0, details=None):
    original = tokens(decoded, strict=False)
    symbols = [x for x in original if x != " "]
    if len(symbols) < 2 or carrier_ratio(samples, hz) < min_ratio:
        return decoded
    amplitude = envelope(samples, hz, 58)
    low, high = np.quantile(amplitude, [0.15, 0.92])
    if high < max(0.008, 3 * low):
        return decoded
    marks = np.asarray(intervals(key_mask(amplitude, low + 0.38 * (high - low))))
    if len(marks) < 3:
        return decoded
    duration = np.diff(marks, axis=1).ravel() / RATE
    gaps = (marks[1:, 0] - marks[:-1, 1]) / RATE
    dots = np.linspace(1.2 / 47, 1.2 / 5, 180)
    on = duration[:, None] / dots
    off = gaps[:, None] / dots
    error = np.minimum(abs(on - 1), abs(on - 3)).clip(0, 2).mean(axis=0)
    error += 0.30 * np.minimum(abs(off - 1), np.maximum(2.1 - off, 0)).clip(0, 2).mean(
        axis=0
    )
    dot = dots[error.argmin()]
    if error.min() > 0.35:
        return decoded
    ends = [*np.flatnonzero(gaps >= 1.95 * dot) + 1, len(marks)]
    starts = [0, *ends[:-1]]
    keyed = [
        REVERSE.get(
            "".join("." if x < 2 * dot else "-" for x in duration[left:right]), "�"
        )
        for left, right in zip(starts, ends, strict=True)
    ]
    aligned = SequenceMatcher(None, keyed, symbols, autojunk=False)
    if aligned.ratio() < agreement:
        return decoded
    gap_sizes = np.asarray([gaps[end - 1] for end in ends[:-1]])
    if not len(gap_sizes):
        return decoded
    # The shorter mode estimates the inter-character timing, including Farnsworth.
    short = gap_sizes[gap_sizes <= np.quantile(gap_sizes, 0.45) * 1.3]
    letter = max(2.4 * dot, float(np.median(short)))
    if len(gap_sizes) == 1 and letter > 3.8 * dot:
        return decoded
    threshold = 1.65 * letter
    spaces = set()
    count = 0
    for token in original:
        if token == " ":
            spaces.add(count)
        else:
            count += 1
    for a, b, size in aligned.get_matching_blocks():
        for offset in range(size - 1):
            key, boundary = a + offset, b + offset + 1
            if gap_sizes[key] >= threshold:
                spaces.add(boundary)
            else:
                spaces.discard(boundary)
            if details is not None:
                details[boundary] = (
                    float(marks[ends[key] - 1, 1] / RATE),
                    float(marks[ends[key], 0] / RATE),
                )
    return "".join(
        (" " if i in spaces and i else "") + symbol for i, symbol in enumerate(symbols)
    )
