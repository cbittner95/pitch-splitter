"""Hearing notes and recordings."""

import contextlib
import itertools
import os
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import processing
from ..settings import Settings
from ..takes import Take
from .recording import Recording
from .texts import describe_processing
from .threads import Threads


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
    """Prepares the sound of a take, or of a part of a recording, and plays it.

    It calls changed() whenever there's something new to show: whether it's `busy`, or the
    `note`, which is what there is to say about the latest sound."""

    LIMIT_S = 300  # how much of a recording to play at most

    def __init__(self, threads: Threads, folder: Path, log, changed):
        self.threads, self.folder, self.log, self.changed = threads, folder, log, changed
        self.player = Player()
        self.ready: dict[tuple, tuple[Path, dict]] = {}         # the takes that are prepared
        self.numbers = itertools.count()                        # for the names of their files
        self.wanted: tuple | None = None                        # what is being prepared
        self.playing: tuple[float, float, float] | None = None  # from, to, and since when
        self.note = ""

    @property
    def busy(self) -> bool:
        """Whether something is playing, or will be soon."""
        return bool(self.playing or self.wanted)

    def play(self, recording: Recording, take: Take | None, start: float,
             settings: Settings) -> None:
        """Play a take the way a run with these settings would write it, or else the recording
        from `start` on, as soon as it's ready."""
        self.stop()
        if not self.player.available:
            self._say("Found no audio player. Install ffmpeg: it comes with ffplay.")
            return
        self.wanted = recording, take, start, settings
        self._say("Preparing the sound…")
        self._go_on()

    def stop(self) -> None:
        """Stop the sound, or preparing it."""
        self.player.stop()
        if self.wanted:
            self.note = ""
        self.playing = self.wanted = None
        self.changed()

    def follow(self) -> float | None:
        """Where in the recording the sound is by now, or None if it has just ended."""
        start, end, since = self.playing
        now, fault = start + time.monotonic() - since, self.player.fault()
        if not fault and (now < end or self.player.busy):
            return min(now, end)
        self.playing = None
        if fault:
            self.note = f"Couldn't play it: {fault}"
        self.changed()
        return None

    def _say(self, note: str) -> None:
        self.note = note
        self.changed()

    def _go_on(self) -> None:
        """Play what's wanted if it's ready. If not, prepare it as soon as the thread is free."""
        if not self.wanted:
            return
        recording, take, _start, settings = self.wanted
        key = take and (recording.path, recording.version, take.source, take.start_frame,
                        take.end_frame, str(settings))
        if key in self.ready:
            self._begin(*self.ready[key])
        elif "sound" not in self.threads.busy:
            # One file will do for parts of the recording, which can be large.
            path = self.folder / (f"take {next(self.numbers)}.wav" if take else "recording.wav")
            self.threads.start("sound", self._prepare, self.wanted, key, path, then=self._go_on)

    def _prepare(self, wanted: tuple, key: tuple | None, path: Path) -> None:
        """Write a sound to a file (on the sound thread)."""
        recording, take, start, settings = wanted
        info: dict = {}
        try:
            if take:
                sound = processing.process_take(replace(take, processing=info), recording.sr,
                                                settings, self.log)
            else:
                first = round(start * recording.sr)
                sound = recording.audio[first:first + self.LIMIT_S * recording.sr]
            if sound.shape[1] > 2:
                sound = sound.mean(axis=1, keepdims=True)
            sf.write(str(path), np.clip(sound, -1, 1), recording.sr, subtype="PCM_16")
        except Exception as exc:
            self.threads.tell(self._failed, wanted, str(exc))
        else:
            self.threads.tell(self._prepared, wanted, key, path, info)

    def _failed(self, wanted: tuple, reason: str) -> None:
        if wanted is self.wanted:
            self.wanted = None
            self._say(f"Couldn't prepare the sound: {reason}")

    def _prepared(self, wanted: tuple, key: tuple | None, path: Path, info: dict) -> None:
        if key:
            self.ready[key] = path, info
        while len(self.ready) > 30:
            old, _info = self.ready.pop(next(iter(self.ready)))
            with contextlib.suppress(OSError):
                old.unlink()
        if wanted is self.wanted:
            self._begin(path, info)

    def _begin(self, path: Path, info: dict) -> None:
        recording, take, start, _settings = self.wanted
        self.wanted = None
        try:
            self.player.play(path)
        except (OSError, RuntimeError) as exc:
            self._say(f"Couldn't play it: {exc}")
            return
        if take:
            start, end = take.start_frame / recording.sr, take.end_frame / recording.sr
        else:
            end = min(recording.duration, start + self.LIMIT_S)
        self.playing = start, end, time.monotonic()
        self._say(describe_processing(info) if take else "")
