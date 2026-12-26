"""What there is to see and to hear of a recording: all of it, or only its slices."""

import functools
from bisect import bisect_right

import numpy as np

from ..takes import Take
from .recording import Recording

# The views to choose from, and what the window calls them
VIEWS = {"all": "Whole recording", "muted": "Mute all but slices", "up": "Slices, low to high",
         "down": "Slices, high to low"}
PAUSE_S = 0.1  # between slices that are lined up

Spot = tuple[tuple | None, float]  # see Track


class Track:
    """What the picture shows from left to right, and what is heard when that plays: the
    whole recording, as it is or with all but its slices muted, or else nothing but the
    slices, lined up by pitch.

    Times in it are seconds from its own start. A spot is a moment of the recording that it's
    made from, after the key of the slice that is heard then if they are lined up: slices can
    overlap, so the same moment may come more than once. Notes that are filled in have no time
    of their own in the recording, so they are only in tracks that are lined up."""

    def __init__(self, recording: Recording | None, takes: list[Take], view: str = "all"):
        self.recording, self.view = recording, view
        self.sr = recording.sr if recording else 1
        self.lined_up = view in ("up", "down")
        self.filled = sum(take.shift != 0 for take in takes)
        found = [take for take in takes if not take.shift]
        self.slices = [take for take in (takes if self.lined_up else found) if not take.left_out]
        if self.lined_up:
            upwards = 1 if view == "up" else -1
            self.slices.sort(key=lambda take: (take.pitch * upwards, take.start_frame))
            self.takes, self.frames = self.slices, 0
            self.places = {}  # key -> the frame where it starts
            for take in self.slices:
                if self.places:
                    self.frames += round(PAUSE_S * self.sr)
                self.places[take.key] = self.frames
                self.frames += take.end_frame - take.start_frame
        else:
            self.takes, self.frames = found, recording.audio.shape[0] if recording else 0
            self.places = {take.key: take.start_frame for take in found}
        self.hidden = sum(bool(take.left_out) for take in takes) if self.lined_up else 0
        self.duration = self.frames / self.sr

    def start_of(self, take: Take) -> float:
        return self.places[take.key] / self.sr

    def spot_at(self, seconds: float) -> Spot:
        """What is heard at this time. The pause after a slice counts as part of it."""
        if not self.lined_up:
            return None, seconds
        starts = list(self.places.values())
        take = self.slices[max(0, bisect_right(starts, round(seconds * self.sr)) - 1)]
        return take.key, seconds - self.start_of(take) + take.start_frame / self.sr

    def find(self, spot: Spot) -> float | None:
        """When a spot of this or another track is heard in this one, if it is."""
        key, seconds = spot
        if not self.lined_up:
            return seconds
        take = next((take for take in self.slices if take.key == key), None)
        return take and seconds - take.start_frame / self.sr + self.start_of(take)

    def parts(self, first: int, last: int) -> list[tuple[Take, slice, slice]]:
        """The slices between two frames: each with which of these frames it fills, and with
        which of its own."""
        found = []
        for take in self.slices:
            place = self.places[take.key]
            start = max(first, place)
            end = min(last, place + take.end_frame - take.start_frame)
            if start < end:
                found.append((take, slice(start - first, end - first),
                              slice(start - place, end - place)))
        return found

    @functools.cached_property
    def peaks(self) -> np.ndarray:
        """The recording's `peaks`, as far as they are heard."""
        peaks = self.recording.peaks
        if self.view == "all":
            return peaks
        hop = round(self.recording.peak_s * self.sr)
        heard = np.zeros(-(-self.frames // hop), peaks.dtype)
        for take in self.slices:
            part = peaks[take.start_frame // hop:-(-take.end_frame // hop)]
            place = self.places[take.key] // hop
            heard[place:place + part.size] = part[:heard.size - place]
        return heard
