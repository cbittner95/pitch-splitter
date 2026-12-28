import math

import pytest

from pitch_splitter.sections import (
    Section,
    all_but,
    ignored_in,
    keep_only,
    parse_range,
    room_around,
    span,
    union,
)


def test_ranges():
    assert union([(5, 6), (1, 2), (2, 3), (5.5, 5.8), (4, 4)]) == [(1, 3), (5, 6)]
    assert all_but([(1, 2), (3, 4)]) == [(0, 1), (2, 3), (4, math.inf)]
    assert all_but([(0, 2)]) == [(2, math.inf)] and all_but([(0, math.inf)]) == []
    ranges = [(1, 3), (5, 6)]
    assert [room_around(ranges, at) for at in (0, 0.9, 1, 2.9, 3, 5.5, 6)] == [
        (0, 1), (0, 1), None, None, (3, 5), None, (6, math.inf)]
    assert room_around([], 7) == (0, math.inf)
    assert (span(5, 62.5), span(5, math.inf)) == ("0:05.00 to 1:02.50", "0:05.00 to the end")


def test_sections_can_be_off():
    assert ignored_in([Section(1, 2), Section(1.5, 4, on=False), Section(1.8, 3)]) == [(1, 3)]


def test_trimming_keeps_the_sections_within():
    within, across = Section(3, 4, on=False), Section(4.5, 6)
    trimmed = keep_only([within, across, Section(8, 9)], 2, 5, 10)
    assert trimmed == (Section(0, 2), within, Section(5, 10))
    # Trimming anew brings back what was cut off before.
    assert keep_only(trimmed, 1, 7, 10) == (Section(0, 1), within, Section(7, 10))


@pytest.mark.parametrize("text, wanted", [
    ("0:10-1:02.5", (10, 62.5)), ("5 - 7.25", (5, 7.25)), ("1:00:00-", (3600, math.inf))])
def test_reading_a_range(text, wanted):
    assert parse_range(text) == wanted


@pytest.mark.parametrize("text", ["5", "a-b", "5-5", "0:10-0:05", "-0:10", "1:2:3:4-", "nan-5"])
def test_what_is_no_range(text):
    with pytest.raises(ValueError, match="time|part|ends before"):
        parse_range(text)
