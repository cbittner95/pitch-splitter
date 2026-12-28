"""Takes: the notes cut out of a recording, and which are the best of each pitch.
They are compared as they are, before any processing."""

import math
from bisect import bisect_left
from dataclasses import dataclass, field, replace

import numpy as np

from .config import MAX_SCORE_DURATION_S, SCORE_WEIGHTS
from .notes import midi_to_note_name
from .settings import Settings


@dataclass
class Take:
    """One sliced note: its source position, raw audio, ranking and processing info."""
    pitch: int
    note_name: str
    confidence: float
    start_frame: int
    end_frame: int
    audio: np.ndarray = field(repr=False)  # (frames, channels) float32
    rms_db: float = 0.0
    peak_db: float = 0.0
    overlap_ratio: float = 0.0
    bend_range_cents: float | None = None
    score: float = 0.0
    take_rank: int = 0        # 1 = best take of this pitch
    takes_at_pitch: int = 0   # candidates of this pitch before selection
    filename: str = ""
    processing: dict = field(default_factory=dict)
    source: tuple[int, float] | None = None  # the detected note it comes from: (pitch, start)
    left_out: str = ""        # the setting that leaves it out, if any, or "picks" or "ignored"
    why: str = ""             # the reason for that in words, or that the user added it
    # A note that's filled in is a copy of another take, whose audio is still at that one's
    # pitch: process_take() moves it. All that was measured is about the original.
    shift: int = 0            # how many semitones to move it by
    filled_from: str = ""     # the name of the note that it's a copy of

    @property
    def key(self) -> tuple | None:
        """What tells it from all others. A note's copies have the same source as itself."""
        return (*self.source, self.pitch) if self.shift else self.source


def bend_range_cents_of(pitch_bends) -> float | None:
    """Return pitch-bend range in cents from basic-pitch pitch_bends, if present.

    basic-pitch reports bends in units of 1/3 semitone (~33.3 cents per bin).
    """
    if pitch_bends is None:
        return None
    arr = np.asarray(pitch_bends, dtype=np.float64)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return None
    finite = arr[np.isfinite(arr)]
    return float((finite.max() - finite.min()) * (100.0 / 3.0))


def compute_overlap_ratios(
    events: list[tuple[float, float, int, float, float | None]],
) -> list[float]:
    """For each event (start, end, pitch, conf, bend), return fraction of its duration
    overlapped by the union of all other events."""
    by_start = sorted(range(len(events)), key=lambda i: events[i][0])
    starts = [events[i][0] for i in by_start]
    longest = max((e - s for s, e, *_ in events), default=0.0) + 1e-6
    ratios = []
    for i, (s1, e1, *_rest) in enumerate(events):
        dur = e1 - s1
        if dur <= 0:
            ratios.append(0.0)
            continue
        spans = []
        # Comparing every pair takes minutes in long recordings. Only notes that start
        # before this one ends, but not too long before it starts, can overlap it.
        for j in by_start[bisect_left(starts, s1 - longest):bisect_left(starts, e1)]:
            s2, e2, *_other = events[j]
            if i == j:
                continue
            lo, hi = max(s1, s2), min(e1, e2)
            if hi > lo:
                spans.append((lo, hi))
        if not spans:
            ratios.append(0.0)
            continue
        spans.sort()
        covered = 0.0
        cur_lo, cur_hi = spans[0]
        for lo, hi in spans[1:]:
            if lo <= cur_hi:
                cur_hi = max(cur_hi, hi)
            else:
                covered += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        covered += cur_hi - cur_lo
        ratios.append(min(1.0, covered / dur))
    return ratios


def rank_and_select(
    takes: list[Take], rank_by: str, takes_per_pitch: int, sr: int = 44100,
    always: frozenset | set = frozenset(),
) -> list[Take]:
    """Score takes within each pitch, set take_rank, and keep the best N per pitch as well
    as those whose source is in `always`."""
    groups: dict[int, list[Take]] = {}
    for t in takes:
        groups.setdefault(t.pitch, []).append(t)

    max_dur_frames = MAX_SCORE_DURATION_S * sr
    kept = []
    for group in groups.values():
        metrics = {
            "confidence": [t.confidence for t in group],
            "isolation": [max(0.0, min(1.0, 1.0 - t.overlap_ratio)) for t in group],
            "rms": [10 ** (t.rms_db / 20) if t.rms_db > -math.inf else 0.0 for t in group],
            "peak": [10 ** (t.peak_db / 20) if t.peak_db > -math.inf else 0.0 for t in group],
            "duration": [min(float(t.end_frame - t.start_frame), max_dur_frames) for t in group],
        }
        # isolation is already an absolute 0-1 score; others normalize to best in group.
        rel = {
            k: vals if k == "isolation"
            else [v / max(vals) if max(vals) > 0 else 0.0 for v in vals]
            for k, vals in metrics.items()
        }
        for i, t in enumerate(group):
            if rank_by == "score":
                t.score = sum(w * rel[k][i] for k, w in SCORE_WEIGHTS.items())
            else:
                t.score = rel[rank_by][i]
        group.sort(key=lambda t: (-t.score, t.start_frame))
        for rank, t in enumerate(group, start=1):
            t.take_rank = rank
            t.takes_at_pitch = len(group)
        kept.extend(t for t in group if takes_per_pitch <= 0
                    or t.take_rank <= takes_per_pitch or t.source in always)
    return kept


def fill_missing(takes: list[Take], s: Settings) -> tuple[list[Take], list[int]]:
    """Copies of these takes for the pitches that have none, and the pitches that are too far
    from all of them.

    A copy is made of the nearest pitch's best take. If two are equally near, it's the one
    that other notes overlap less, since those are moved along with it. (Scores can't tell:
    they only compare takes of one pitch.)"""
    best: dict[int, Take] = {}
    for t in sorted(takes, key=lambda t: t.take_rank):
        best.setdefault(t.pitch, t)
    if not best:
        return [], []
    low, high = min(best), max(best)
    if s.fill_range == "octaves":
        low, high = low // 12 * 12, min(127, -(-high // 12) * 12)
    low = low if s.fill_low is None else s.fill_low
    high = high if s.fill_high is None else s.fill_high

    copies, too_far = [], []
    for pitch in range(low, high + 1):
        if pitch in best:
            continue
        nearest = min(best.values(), key=lambda t: (
            abs(t.pitch - pitch), t.overlap_ratio, -t.confidence, -t.pitch))
        shift = pitch - nearest.pitch
        if abs(shift) > s.fill_max_shift:
            too_far.append(pitch)
        else:
            copies.append(replace(
                nearest, pitch=pitch, note_name=midi_to_note_name(pitch, s.note_naming),
                shift=shift, filled_from=nearest.note_name, processing={}, why=""))
    return copies, too_far
