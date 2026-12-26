import math

import numpy as np

from helpers import make_take, sine
from pitch_splitter.takes import bend_range_cents_of, compute_overlap_ratios, rank_and_select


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
