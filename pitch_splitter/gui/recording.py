"""A recording in the window, and what a run would make of it."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..audio import load_audio, quietest_level
from ..listening import Listener
from ..pipeline import Choice
from ..takes import Take
from .texts import clock


def no_log(_message) -> None:
    """For functions that report what they do, when nobody needs to know."""


def version_of(path: Path) -> tuple[int, int] | None:
    """Changes when the file does. None if it isn't there."""
    try:
        about = os.stat(path)
    except OSError:
        return None
    return about.st_size, about.st_mtime_ns


class Recording:
    """An input file, decoded, and what has been measured in it so far."""

    def __init__(self, path: Path, folder: Path):
        self.path, self.version = path, version_of(path)
        self.audio, self.sr, self.analysis_path, _decoder = load_audio(path, folder, no_log)
        self.duration = self.audio.shape[0] / self.sr
        self.quietest_db = quietest_level(self.audio, self.sr)
        self.listener = Listener(self.audio, self.sr)
        # The peak level of each millisecond or so, to draw the waveform from
        hop = max(1, round(self.sr / 1000))
        self.peak_s = hop / self.sr
        self.peaks = (np.maximum.reduceat(np.abs(self.audio).max(axis=1),
                                          np.arange(0, self.audio.shape[0], hop))
                      if self.audio.size else np.zeros(1))

    def __str__(self) -> str:
        channels = self.audio.shape[1]
        return (f"{clock(self.duration)}  ·  {self.sr / 1000:g} kHz "
                + {1: "mono", 2: "stereo"}.get(channels, f"{channels} channels"))


@dataclass
class Plan:
    """What a run would make of a recording."""
    recording: Recording
    picks: dict[tuple[int, float], bool]
    choice: Choice
    slices: list[Take]
    others: list[Take]  # the notes that don't become slices
