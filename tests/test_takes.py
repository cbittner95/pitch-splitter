import math

import numpy as np

from helpers import make_take, sine
from pitch_splitter.settings import Settings
from pitch_splitter.takes import (
    bend_range_cents_of,
    compute_overlap_ratios,
    fill_missing,
    rank_and_select,
)


def test_rank_and_select_keeps_best_per_pitch_and_ties_by_time():
    quiet = make_take(60, 0, sine(261.63, amp=0.1), confidence=0.5)
    loud_late = make_take(60, 20000, sine(261.63, amp=0.8), confidence=0.9)
    loud_early = make_take(60, 5000, sine(261.63, amp=0.8), confidence=0.9)
    other = make_take(64, 0, sine(329.63, amp=0.5), confidence=0.7)

    kept = rank_and_select([quiet, loud_late, loud_early, other], "score", 1)
    by_pitch = {t.pitch: t for t in kept}
    assert set(by_pitch) == {60, 64}
    assert by_pitch[60] is loud_early
    assert by_pitch[60].take_rank == 1
    assert by_pitch[60].takes_at_pitch == 3
    assert by_pitch[64].take_rank == 1
    assert by_pitch[64].takes_at_pitch == 1

    all_kept = rank_and_select([quiet, loud_late, loud_early, other], "score", 0)
    assert len(all_kept) == 4


def test_rank_and_select_prefers_isolated_take():
    clean = make_take(60, 0, sine(261.63, amp=0.5), confidence=0.8)
    clean.overlap_ratio = 0.0
    buried = make_take(60, 20000, sine(261.63, amp=0.55), confidence=0.85)
    buried.overlap_ratio = 0.9

    kept = rank_and_select([buried, clean], "score", 1)
    assert kept[0] is clean
    kept_iso = rank_and_select([buried, clean], "isolation", 1)
    assert kept_iso[0] is clean
    assert math.isclose(kept_iso[0].score, 1.0)


def test_compute_overlap_ratios_uses_union_of_others():
    events = [
        (0.0, 1.0, 60, 0.9, None),
        (0.2, 0.7, 64, 0.8, None),
        (0.4, 0.8, 67, 0.8, None),  # overlaps 0.2..0.7 -> union is 0.2..0.8 (0.6 s)
        (2.0, 2.5, 62, 0.9, None),  # completely isolated
    ]
    ratios = compute_overlap_ratios(events)
    assert math.isclose(ratios[0], 0.6, abs_tol=1e-6)
    assert math.isclose(ratios[1], 1.0, abs_tol=1e-6)
    assert math.isclose(ratios[2], 1.0, abs_tol=1e-6)
    assert ratios[3] == 0.0


def test_compute_overlap_ratios_matches_comparing_every_pair():
    def by_every_pair(events):
        ratios = []
        for i, (s1, e1, *_) in enumerate(events):
            spans = sorted((max(s1, s2), min(e1, e2)) for j, (s2, e2, *_) in enumerate(events)
                           if j != i and min(e1, e2) > max(s1, s2))
            covered, end = 0.0, s1
            merged = []
            for lo, hi in spans:
                if merged and lo <= end:
                    end = max(end, hi)
                    merged[-1][1] = end
                else:
                    merged.append([lo, hi])
                    end = hi
            for lo, hi in merged:
                covered += hi - lo
            ratios.append(min(1.0, covered / (e1 - s1)) if e1 > s1 else 0.0)
        return ratios

    rng = np.random.default_rng(1)
    for count in (0, 1, 2, 60):
        for grid in (0.0, 0.1):  # rounding to a grid gives equal starts, ends and lengths
            start = rng.uniform(0, 10, count)
            end = start + rng.choice([0.0, 0.2, 0.7, 6.0], count)
            if grid:
                start, end = np.round(start / grid) * grid, np.round(end / grid) * grid
            events = [(float(a), float(b), 60, 0.5, None) for a, b in zip(start, end)]
            assert compute_overlap_ratios(events) == by_every_pair(events)


def test_bend_range_cents_of():
    assert bend_range_cents_of(None) is None
    assert bend_range_cents_of([]) is None
    assert math.isclose(bend_range_cents_of([-1, 0, 2]), 100.0, abs_tol=1e-6)


def test_fill_missing():
    def take(pitch, rank=1, overlap=0.0):
        made = make_take(pitch, pitch * 100, sine(440, duration_s=0.01))
        made.source, made.take_rank, made.overlap_ratio = (pitch, float(rank)), rank, overlap
        made.why = "added by you"
        return made

    def fill(takes, **settings):
        copies, too_far = fill_missing(takes, Settings(**settings))
        return {copy.pitch: copy.shift for copy in copies}, too_far

    takes = [take(62, rank=2), take(62), take(66, overlap=0.5), take(67)]
    assert fill(takes) == ({63: 1, 64: 2, 65: -1}, [])  # 64: other notes overlap 62 less
    takes[1].overlap_ratio = 0.6
    assert fill(takes)[0][64] == -2
    assert fill(takes, fill_range="octaves") == (
        {60: -2, 61: -1, 63: 1, 64: -2, 65: -1, 68: 1, 69: 2, 70: 3, 71: 4, 72: 5}, [])
    # From and To each replace one end, wherever the slices are.
    assert fill(takes, fill_low=64) == ({64: -2, 65: -1}, [])
    assert fill(takes, fill_range="octaves", fill_high=68)[0] == {
        60: -2, 61: -1, 63: 1, 64: -2, 65: -1, 68: 1}
    assert fill(takes, fill_low=80) == ({}, [])
    assert fill(takes, fill_low=58, fill_max_shift=2) == (
        {60: -2, 61: -1, 63: 1, 64: -2, 65: -1}, [58, 59])

    # A C at the end is where the octave ends, and there's nothing above 127.
    assert fill([take(60)], fill_range="octaves") == fill([take(60)]) == fill([]) == ({}, [])
    assert max(fill([take(125)], fill_range="octaves")[0]) == 127

    copy = fill_missing(takes, Settings(note_naming="standard"))[0][0]
    assert (copy.note_name, copy.filled_from, copy.why) == ("D#4", takes[1].note_name, "")
    assert copy.audio is takes[1].audio and copy.source == takes[1].source  # the best take's
    assert copy.key == (62, 1.0, 63) and takes[1].key == (62, 1.0)
    assert copy.processing is not takes[1].processing
