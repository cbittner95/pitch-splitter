import types
from dataclasses import replace

import numpy as np
import pytest

from helpers import make_take
from pitch_splitter.gui.track import PAUSE_S, Track

SR = 1000


@pytest.fixture
def recording():
    """5 s, in which every frame has a level of its own."""
    audio = np.linspace(0, 1, 5 * SR, dtype=np.float32)[:, np.newaxis]
    return types.SimpleNamespace(audio=audio, sr=SR, peak_s=1 / SR, peaks=audio[:, 0])


@pytest.fixture
def takes(recording):
    """Two takes of C3, a higher note that overlaps the first, and one that's left out."""
    found = []
    for pitch, start, end in ((60, 1.0, 1.5), (60, 3.0, 3.2), (64, 1.2, 2.0), (50, 4.0, 4.5)):
        take = make_take(pitch, round(start * SR),
                         recording.audio[round(start * SR):round(end * SR)])
        take.source = pitch, start
        found.append(take)
    found[-1].left_out = "min_note"
    return found


def test_whole_recording_and_its_slices(recording, takes):
    whole, muted = Track(recording, takes), Track(recording, takes, "muted")
    for track in (whole, muted):
        assert track.takes == takes and track.duration == 5 and not track.hidden
        assert [track.start_of(take) for take in takes] == [1.0, 3.0, 1.2, 4.0]
        assert track.find(track.spot_at(1.3)) == 1.3
    assert whole.peaks is recording.peaks
    heard = np.flatnonzero(muted.peaks)
    assert set(heard) == {*range(1000, 2000), *range(3000, 3200)}
    assert np.array_equal(muted.peaks[heard], recording.peaks[heard])


@pytest.mark.parametrize("view, order", [("up", [0, 1, 2]), ("down", [2, 0, 1])])
def test_slices_lined_up_by_pitch(recording, takes, view, order):
    track = Track(recording, takes, view)
    order = [takes[number] for number in order]  # takes of one pitch stay in order of time
    assert track.takes == order and track.hidden == 1
    assert track.duration == pytest.approx(0.5 + 0.2 + 0.8 + 2 * PAUSE_S)
    now = 0.0
    for take in order:
        length = take.audio.shape[0] / SR
        assert track.start_of(take) == pytest.approx(now)
        spot = take.source, pytest.approx(take.source[1] + 0.15)
        assert track.spot_at(now + 0.15) == spot
        assert track.find(track.spot_at(now + 0.15)) == pytest.approx(now + 0.15)
        first = round(now * SR)
        assert np.array_equal(track.peaks[first:first + take.audio.shape[0]], take.audio[:, 0])
        now += length + PAUSE_S
    assert np.count_nonzero(track.peaks) == 500 + 200 + 800
    # What is heard in one track may not be in another, or at another time.
    whole = Track(recording, takes)
    assert track.find(whole.spot_at(1.3)) is None
    assert whole.find(track.spot_at(track.start_of(takes[2]) + 0.1)) == pytest.approx(1.3)
    assert track.find(((50, 4.0), 4.1)) is None


def test_parts_of_a_track(recording, takes):
    track = Track(recording, takes, "up")  # at 0, 0.6 and 0.9 s
    assert track.parts(400, 700) == [(takes[0], slice(0, 100), slice(400, 500)),
                                     (takes[1], slice(200, 300), slice(0, 100))]
    assert track.parts(510, 590) == []  # a pause
    muted = Track(recording, takes, "muted")
    assert [part[0] for part in muted.parts(0, 5000)] == takes[:3]


def test_tracks_without_anything_in_them(recording, takes):
    assert Track(None, []).duration == 0
    track = Track(recording, takes[3:], "up")
    assert track.duration == 0 and track.takes == [] and track.peaks.size == 0


def test_notes_that_are_filled_in_are_only_among_the_slices(recording, takes):
    copy = replace(takes[0], pitch=61, shift=1)
    for view in ("all", "muted"):
        track = Track(recording, [*takes, copy], view)
        assert track.takes == takes and (track.filled, track.hidden) == (1, 0)
        assert np.array_equal(track.peaks, Track(recording, takes, view).peaks)
    track = Track(recording, [*takes, copy], "up")
    assert track.takes == [takes[0], takes[1], copy, takes[2]]
    assert (track.filled, track.hidden) == (1, 1)
    assert track.start_of(copy) == pytest.approx(0.5 + 0.2 + 2 * PAUSE_S)
    spot = track.spot_at(track.start_of(copy) + 0.1)
    assert spot == ((60, 1.0, 61), pytest.approx(1.1))
    assert track.find(spot) == pytest.approx(track.start_of(copy) + 0.1)
