"""Hearing notes and tracks."""

import contextlib
import itertools
import math
import os
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import processing
from ..pipeline import Cancelled
from ..settings import Settings
from ..takes import Take
from .texts import describe_processing
from .threads import Threads
from .track import Spot, Track


class Player:
    """Plays one sound at a time, with a player that the system already has."""
    COMMANDS = (("afplay",), ("pw-play",), ("paplay",), ("aplay", "-q"),
                ("ffplay", "-nodisp", "-autoexit", "-loglevel", "error"), ("play", "-q"))

    def __init__(self):
        found = ([shutil.which(name), *options] for name, *options in self.COMMANDS)
        self.command = next((command for command in found if command[0]), None)
        self.process: subprocess.Popen | None = None

    @property
    def available(self) -> bool:
        return os.name == "nt" or self.command is not None

    def play(self, path: Path) -> None:
        self.stop()
        if os.name == "nt":
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            self.process = subprocess.Popen(
                [*self.command, str(path)], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def stop(self) -> None:
        if os.name == "nt":
            import winsound
            winsound.PlaySound(None, 0)
        elif self.process:
            self.process.kill()
            self.process.communicate()
            self.process = None

    @property
    def busy(self) -> bool:
        """Whether the sound is still going, as far as can be told."""
        return self.process is not None and self.process.poll() is None

    def fault(self) -> str:
        """What went wrong, if the player gave up."""
        if self.process is None or not self.process.poll():
            return ""
        process, self.process = self.process, None
        message = process.communicate()[1].strip() or f"{self.command[0]} failed"
        return message.splitlines()[-1]


class Sounds:
    """Prepares the sound of a take, or of a track, and plays it.

    It calls changed() whenever there's something new to show: whether it's `busy`, or the
    `note`, which is what there is to say about the latest sound."""

    LIMIT_S = 300  # how much of a track to play at most
    KEEP = 30      # how many prepared takes to keep at least

    def __init__(self, threads: Threads, folder: Path, log, changed):
        self.threads, self.folder, self.log, self.changed = threads, folder, log, changed
        self.player = Player()
        self.ready: dict[tuple, tuple[Path, dict]] = {}         # the takes that are prepared
        self.numbers = itertools.count()                        # for the names of their files
        self.wanted: tuple | None = None                        # what is being prepared
        self.latest: tuple | None = None                        # what was played last
        self.playing: tuple[float, float, float] | None = None  # from, to, and since when
        self.note = ""

    @property
    def busy(self) -> bool:
        """Whether something is playing, or will be soon."""
        return bool(self.playing or self.wanted)

    @property
    def spot(self) -> Spot | None:
        """Which spot of a track is playing, or will be soon. None if it's a single take."""
        if self.wanted:
            track, take, start, *_rest = self.wanted
            return None if take else track.spot_at(start)
        return self._spot_now() if self.playing and not self.latest[1] else None

    def play(self, track: Track, take: Take | None, start: float, settings: Settings,
             end: float = math.inf) -> None:
        """Play a take the way a run with these settings would write it, or else the track
        from `start` to `end`, as soon as it's ready."""
        self.stop()
        if not self.player.available:
            self._say("Found no audio player. Install ffmpeg: it comes with ffplay.")
            return
        self.wanted = track, take, start, settings, end
        self._say("Preparing the sound…")
        self._go_on()

    def stop(self) -> None:
        """Stop the sound, or preparing it."""
        self.player.stop()
        if self.wanted:
            self.note = ""
        self.playing = self.wanted = None
        self.changed()

    def follow(self) -> Spot | None:
        """Which spot is playing by now, or None if the sound has just ended."""
        _start, end, _since = self.playing
        fault = self.player.fault()
        if not fault and (self._time_now() < end or self.player.busy):
            return self._spot_now()
        self.playing = None
        if fault:
            self.note = f"Couldn't play it: {fault}"
        self.changed()
        return None

    def _time_now(self) -> float:
        start, _end, since = self.playing
        return start + time.monotonic() - since

    def _spot_now(self) -> Spot:
        track, take, *_rest = self.latest
        seconds = min(self._time_now(), self.playing[1])
        return (take.key, seconds) if take else track.spot_at(seconds)

    def _say(self, note: str) -> None:
        self.note = note
        self.changed()

    def _frames(self, track: Track, start: float, end: float) -> tuple[int, int]:
        """The first frame of a track to play, and the one after the last."""
        end = min(end, track.duration, start + self.LIMIT_S)
        return round(start * track.sr), round(end * track.sr)

    @staticmethod
    def _key(track: Track, take: Take, settings: Settings) -> tuple:
        """Tells whether a prepared take is still the one that's wanted."""
        return (track.recording.path, track.recording.version, take.key, take.start_frame,
                take.end_frame, str(settings))

    def _go_on(self) -> None:
        """Play what's wanted if it's ready. If not, prepare it as soon as the thread is free."""
        if not self.wanted:
            return
        track, take, start, settings, end = self.wanted
        takes = ([take] if take
                 else [part[0] for part in track.parts(*self._frames(track, start, end))]
                 if track.lined_up else [])
        keys = [self._key(track, each, settings) for each in takes]
        if take and keys[0] in self.ready:
            self._begin(*self.ready[keys[0]])
        elif "sound" not in self.threads.busy:
            for key in keys:  # these are the last to go
                if key in self.ready:
                    self.ready[key] = self.ready.pop(key)
            while len(self.ready) > max(self.KEEP, len(keys)):
                old, _info = self.ready.pop(next(iter(self.ready)))
                with contextlib.suppress(OSError):
                    old.unlink()
            self.threads.start("sound", self._prepare, self.wanted, dict(self.ready),
                               then=self._go_on)

    def _prepare(self, wanted: tuple, ready: dict) -> None:
        """Write a sound to a file (on the sound thread)."""
        track, take, start, settings, end = wanted
        try:
            if take:
                path, info = self._prepare_take(track, take, settings, ready)
            else:
                first, last = self._frames(track, start, end)
                if track.lined_up:
                    sound = self._line_up(wanted, first, last, ready)
                else:
                    sound = track.recording.audio[first:last]
                    if track.view == "muted":
                        sound = sound * self._openings(track, first, last, settings)
                # One file will do for tracks, which can be large.
                path, info = self.folder / "track.wav", {}
                self._write(path, sound, track.sr)
        except Cancelled:
            pass
        except Exception as exc:
            self.threads.tell(self._failed, wanted, str(exc))
        else:
            self.threads.tell(self._prepared, wanted, path, info)

    def _prepare_take(self, track: Track, take: Take, settings: Settings,
                      ready: dict) -> tuple[Path, dict]:
        """Write a take the way a run would, unless that's `ready`. Returns the file, and what
        processing did."""
        key = self._key(track, take, settings)
        if key not in ready:
            path, info = self.folder / f"take {next(self.numbers)}.wav", {}
            self._write(path, processing.process_take(
                replace(take, processing=info), track.sr, settings, self.log), track.sr)
            ready[key] = path, info
            self.threads.tell(self.ready.__setitem__, key, (path, info))
        return ready[key]

    def _line_up(self, wanted: tuple, first: int, last: int, ready: dict) -> np.ndarray:
        """These frames of a track that's lined up, with every slice as a run would write it."""
        track, _take, _start, settings, _end = wanted
        parts = track.parts(first, last)
        sound = np.zeros((last - first, 1), np.float32)
        for number, (take, there, here) in enumerate(parts, 1):
            if wanted is not self.wanted:  # by now
                raise Cancelled
            if self._key(track, take, settings) not in ready:
                self.threads.tell(self._on_part, wanted, f"{number} of {len(parts)}")
            path, _info = self._prepare_take(track, take, settings, ready)
            part = sf.read(str(path), dtype="float32", always_2d=True)[0]
            if part.shape[1] > sound.shape[1]:
                sound = np.zeros((last - first, part.shape[1]), np.float32)
            part = part[here]  # which pitch correction can have made a bit shorter
            sound[there][:len(part)] = part
        return sound

    @staticmethod
    def _openings(track: Track, first: int, last: int, settings: Settings) -> np.ndarray:
        """What to multiply these frames of a track by to mute all but its slices, which fade
        in and out as those of a run do."""
        gain = np.zeros((last - first, 1), np.float32)
        for take, there, here in track.parts(first, last):
            opening = processing.fade(np.ones((take.end_frame - take.start_frame, 1), np.float32),
                                      track.sr, settings)
            gain[there] = np.maximum(gain[there], opening[here])
        return gain

    @staticmethod
    def _write(path: Path, sound: np.ndarray, sr: int) -> None:
        if sound.shape[1] > 2:
            sound = sound.mean(axis=1, keepdims=True)
        sf.write(str(path), np.clip(sound, -1, 1), sr, subtype="PCM_16")

    def _on_part(self, wanted: tuple, which: str) -> None:
        if wanted is self.wanted:
            self._say(f"Preparing the sound… slice {which}")

    def _failed(self, wanted: tuple, reason: str) -> None:
        if wanted is self.wanted:
            self.wanted = None
            self._say(f"Couldn't prepare the sound: {reason}")

    def _prepared(self, wanted: tuple, path: Path, info: dict) -> None:
        if wanted is self.wanted:
            self._begin(path, info)

    def _begin(self, path: Path, info: dict) -> None:
        self.latest, self.wanted = self.wanted, None
        track, take, start, _settings, end = self.latest
        try:
            self.player.play(path)
        except (OSError, RuntimeError) as exc:
            self._say(f"Couldn't play it: {exc}")
            return
        if take:
            start, end = take.start_frame / track.sr, take.end_frame / track.sr
        else:
            end = self._frames(track, start, end)[1] / track.sr
        self.playing = start, end, time.monotonic()
        self._say(describe_processing(info) if take else "")
