"""Sections of a recording that are ignored: no slices come from them.

Trimming is the same thing: it ignores what comes before and after. The recording itself
stays as it is, and so do its times."""

import math
from bisect import bisect_right
from dataclasses import dataclass

Range = tuple[float, float]  # from, to (in seconds)


@dataclass(frozen=True)
class Section:
    """A section of a recording that the user marked. It's only ignored while it's `on`."""
    start: float
    end: float
    on: bool = True


def clock(seconds: float, digits: int = 2) -> str:
    """Minutes and seconds, such as 1:02.50."""
    minutes, seconds = divmod(round(seconds, digits), 60)
    return f"{minutes:.0f}:{seconds:0{digits + 3 if digits else 2}.{digits}f}"


def span(start: float, end: float) -> str:
    return f"{clock(start)} to {'the end' if math.isinf(end) else clock(end)}"


def union(ranges) -> list[Range]:
    """The same ranges in order, with those that touch made one."""
    joined: list[Range] = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if joined and start <= joined[-1][1]:
            joined[-1] = joined[-1][0], max(end, joined[-1][1])
        else:
            joined.append((start, end))
    return joined


def all_but(ranges) -> list[Range]:
    """Everything outside of these ranges, up to an end that's infinitely far away."""
    kept = union(ranges)
    return union(zip([0.0, *(end for _start, end in kept)],
                     [*(start for start, _end in kept), math.inf]))


def ignored_in(sections) -> list[Range]:
    """What these sections ignore."""
    return union((section.start, section.end) for section in sections if section.on)


def keep_only(sections, start: float, end: float, duration: float) -> tuple[Section, ...]:
    """Trim a recording. Sections within the part that's kept stay, and all others make way
    for one before it and one after it."""
    edges = (Section(0.0, start), Section(end, duration))
    return tuple(sorted(
        [*(section for section in sections if start <= section.start and section.end <= end),
         *(section for section in edges if section.end > section.start)],
        key=lambda section: (section.start, section.end)))


def room_around(ranges: list[Range], seconds: float) -> Range | None:
    """From where to where nothing is ignored around a moment. None if it's ignored itself.
    The ranges are those of union()."""
    after = bisect_right(ranges, seconds, key=lambda each: each[0])
    start = ranges[after - 1][1] if after else 0.0
    return None if seconds < start else (
        start, ranges[after][0] if after < len(ranges) else math.inf)


def parse_time(text: str) -> float:
    """Seconds, from a number of them or a time such as 1:02.5 or 1:00:00."""
    parts = text.strip().split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        numbers = []
    if not 1 <= len(numbers) <= 3 or not all(0 <= number < math.inf for number in numbers):
        raise ValueError(f"not a time: {text!r} (use seconds, or a time such as 1:02.5)")
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60 + number
    return seconds


def parse_range(text: str) -> Range:
    """A part of a recording, such as 0:10-1:02.5, or 1:30- for all from there on."""
    first, dash, last = text.partition("-")
    if not dash:
        raise ValueError(f"not a part of a recording: {text!r} (use START-END)")
    start, end = parse_time(first), parse_time(last) if last.strip() else math.inf
    if end <= start:
        raise ValueError(f"{text!r} ends before it starts")
    return start, end
