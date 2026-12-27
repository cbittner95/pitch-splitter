"""How far a slice is out of tune, from the overtones of its own note.

We know which note to look for, so other notes in the slice only get in the way where their
overtones lie next to its own. Two readings deal with that differently: one hears finer
differences in pitch, and the other follows how it moves. They tend to go wrong in different
ways, so when they differ, the slice is better left alone."""

import math

import numpy as np

from .config import MAX_PITCH_ANALYSIS_S, MAX_READING_GAP_CENTS

OVERTONES = 12           # how many to look at, counting the note's own frequency
HIGHEST_HZ = 6000        # above this, overtones of many instruments are off pitch or too faint
POOLED_CENTS = 60        # how far from the note the first reading looks,
FOLLOWED_CENTS = 90      # and the second one, as a pitch that moves goes further
PHASE_STEP = 8           # samples between the two spectra that give exact frequencies


def estimate_offset_cents(x: np.ndarray, sr: int, midi: int) -> float | None:
    """How many cents a slice (frames, channels) of the note `midi` is off pitch.

    None if it can't be told: too short, no clear overtones, further off than a quarter tone,
    or if the two readings differ by more than MAX_READING_GAP_CENTS."""
    note_hz = 440 * 2 ** ((midi - 69) / 12)
    if not 12 <= midi <= 127 or note_hz > 0.45 * sr:
        return None  # within 10% of the highest frequency this sample rate holds, or above
    mono = x.mean(axis=1)
    pooled = pooled_reading(*find_overtones(mono, sr, note_hz, periods=12))
    followed = followed_reading(*find_overtones(mono, sr, note_hz, periods=6))
    if pooled is None or followed is None or abs(pooled - followed) > MAX_READING_GAP_CENTS:
        return None
    offset = (pooled + followed) / 2
    return offset if abs(offset) < 50 else None


def find_overtones(mono: np.ndarray, sr: int, note_hz: float,
                   periods: int) -> tuple[np.ndarray, np.ndarray]:
    """Where the note's overtones are, over time: (cents off, weight), each (overtones, frames).
    The weight is 0 where there's no clear peak. Each frame lasts at least `periods` periods
    of the note, within limits: more tell overtones apart better, and blur movement more."""
    size = 1 << math.ceil(math.log2(min(max(periods / note_hz, 0.046), 0.37) * sr))
    if len(mono) < size // 2:
        return np.zeros((1, 1)), np.zeros((1, 1))  # too short
    # Leave out the edges, as attacks are noisy, and all but the middle of long notes.
    trim = max(min(int(0.03 * sr), len(mono) // 10),
               (len(mono) - int(MAX_PITCH_ANALYSIS_S * sr)) // 2)
    mono = mono[trim:len(mono) - trim]
    mono = np.pad(mono, (0, max(0, size + PHASE_STEP - len(mono))))
    windows = np.lib.stride_tricks.sliding_window_view(mono, size)
    starts = np.arange(0, len(windows) - PHASE_STEP, size // 8)
    shape = np.hanning(size).astype(np.float32)
    now = np.fft.rfft(windows[starts] * shape, axis=1).T
    later = np.fft.rfft(windows[starts + PHASE_STEP] * shape, axis=1).T
    level = np.abs(now)

    cents, weights = [], []
    frames = np.arange(len(starts))
    for number in range(1, OVERTONES + 1):
        hz = number * note_hz
        if number > 1 and hz > min(HIGHEST_HZ, 0.45 * sr):
            break
        middle, reach = hz * size / sr, 2 ** (FOLLOWED_CENTS / 1200)
        low = max(1, min(int(middle / reach), int(middle) - 1))
        high = min(len(level) - 2, max(math.ceil(middle * reach), int(middle) + 2))
        peak = low + level[low:high + 1].argmax(axis=0)
        height = level[peak, frames]
        # How far the phase turns within a few samples tells the frequency far more exactly
        # than the spectrum's steps do.
        expected = 2 * np.pi * peak * PHASE_STEP / size
        turn = np.angle(later[peak, frames] * np.conj(now[peak, frames])) - expected
        turn = (turn + np.pi) % (2 * np.pi) - np.pi
        exact = (expected + turn) / (2 * np.pi * PHASE_STEP) * sr
        off = 1200 * np.log2(np.maximum(exact, 1) / hz)
        around = np.median(level[max(1, low - 20):high + 21], axis=0)
        clear = ((height >= level[peak - 1, frames]) & (height >= level[peak + 1, frames])
                 & (height > 4 * around) & (np.abs(off) < FOLLOWED_CENTS))
        cents.append(np.where(clear, off, 0))
        weights.append(np.where(clear, np.sqrt(height), 0))
    return np.array(cents), np.array(weights)


def pooled_reading(cents: np.ndarray, weights: np.ndarray) -> float | None:
    """Where most overtones of all moments agree, whatever the others say."""
    use = (weights > 0) & (np.abs(cents) < POOLED_CENTS)
    cents, weights = cents[use], weights[use]
    if cents.size < 4:
        return None
    grid = np.arange(-POOLED_CENTS, POOLED_CENTS + 1)
    votes = np.exp(-0.5 * ((grid[:, None] - cents) / 6) ** 2) @ weights
    near = np.abs(cents - grid[votes.argmax()]) < 12
    if weights[near].sum() < 0.35 * weights.sum():
        return None
    order = np.argsort(cents[near])
    total = np.cumsum(weights[near][order])
    return float(cents[near][order][np.searchsorted(total, total[-1] / 2)])  # weighted median


def followed_reading(cents: np.ndarray, weights: np.ndarray) -> float | None:
    """The average of the likeliest path that the pitch takes over time, without jumps."""
    if not weights.any():
        return None
    grid = np.arange(-FOLLOWED_CENTS, FOLLOWED_CENTS + 1, 3)
    votes = (weights * np.exp(-0.5 * ((grid[:, None, None] - cents) / 10) ** 2)).sum(axis=1)
    score = np.log(votes / votes.max() + 1e-3)
    moving = -np.abs(grid[:, None] - grid) / 25  # what a move from one pitch to another costs
    best, came_from = score[:, 0], []
    for now in score.T[1:]:
        total = best + moving
        came_from.append(total.argmax(axis=1))
        best = total.max(axis=1) + now
    path = [int(best.argmax())]
    for previous in reversed(came_from):
        path.append(int(previous[path[-1]]))
    # What the overtones near that path say exactly
    weights = weights * (np.abs(cents - grid[path[::-1]]) < 20)
    strength = weights.sum(axis=0)
    heard = strength > 0.1 * strength.max()
    if np.count_nonzero(heard) < 2:
        return None
    return float((cents * weights)[:, heard].sum() / strength[heard].sum())
