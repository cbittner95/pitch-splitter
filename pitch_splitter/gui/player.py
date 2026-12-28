"""Playing sounds: with sounddevice, or else with a player that the system has.

A sound is an array (frames, channels). `since` is the moment, by time.monotonic(), when the
first frame of the latest one was heard, or would have been if it was swapped in later."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import speaker


class LivePlayer:
    """Plays through sounddevice, in a program of its own: see speaker.py. Sounds start and
    stop at once, and can change while they play.

    Making one raises a RuntimeError if sounddevice isn't installed. If it doesn't work, a
    `fault` tells so later, and the player is `broken`."""
    COMMAND = (sys.executable, speaker.__file__)
    gapless = True

    def __init__(self, folder: Path):
        if importlib.util.find_spec("sounddevice") is None:
            raise RuntimeError("it isn't installed")
        self.folder = folder  # for sounds on their way
        self.number, self.since, self.latency = 0, 0.0, 0.0
        self.busy = self.broken = self.leaving = False
        self.trouble = ""
        self.process = subprocess.Popen(
            self.COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._listen, daemon=True).start()

    def play(self, sound: np.ndarray, sr: int, soft: bool = False,
             frames: int | None = None) -> None:
        """Play a sound instead of what is playing. If it's `soft`, it fades in, for sounds
        that start in the middle of something. If this is only the beginning of it, `frames`
        says how long it will be: swap in the rest before that is heard."""
        self.since = time.monotonic() + self.latency  # until it's known better
        self._send_sound("play", sound, frames, sr, soft)

    def swap(self, sound: np.ndarray, sr: int, shift: int, frames: int | None = None) -> None:
        """Go over to another version of what's playing, without a gap. Frame n + `shift` of it
        comes where frame n of the old one would have."""
        self.since -= shift / sr
        self._send_sound("swap", sound, frames, shift)

    def stop(self) -> None:
        self.busy = False
        self._send("stop")

    def close(self) -> None:
        """Let go of the sound card. The next sound takes a moment longer to start."""
        self.busy = False
        self._send("close")

    def quit(self) -> None:
        self.busy, self.leaving = False, True
        try:
            self.process.stdin.close()
            self.process.wait(2)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()

    def fault(self) -> str:
        """What went wrong since the last time, if anything."""
        trouble, self.trouble = self.trouble, ""
        return trouble

    def _send_sound(self, command: str, sound: np.ndarray, frames: int | None,
                    *details) -> None:
        file = self.folder / f"sound {self.number + 1}.npy"
        np.save(file, sound)
        self.number += 1
        self.busy = True
        self._send(command, self.number, str(file), frames or len(sound), *details)

    def _send(self, *command) -> None:
        try:
            self.process.stdin.write(json.dumps(command) + "\n")
            self.process.stdin.flush()
        except (OSError, ValueError):  # it's gone, which _listen() notices too
            self.busy = False

    def _listen(self) -> None:
        """Take in what the other program tells (on a thread of its own)."""
        for line in self.process.stdout:
            told = json.loads(line)
            if "fault" in told:
                self.trouble, self.broken, self.busy = told["fault"], told["broken"], False
            elif told.get("begun") == self.number:
                self.since, self.latency = told["at"], told["latency"]
            elif told.get("ended") == self.number:
                self.busy = False
        if not self.leaving and not self.broken:
            self.trouble, self.broken, self.busy = "it stopped working", True, False


class SystemPlayer:
    """Plays one sound at a time, by starting a player that the system already has."""
    COMMANDS = (("afplay",), ("pw-play",), ("paplay",), ("aplay", "-q"),
                ("ffplay", "-nodisp", "-autoexit", "-loglevel", "error"), ("play", "-q"))
    broken = gapless = False

    def __init__(self, folder: Path):
        self.file, self.since = folder / "sound.wav", 0.0
        found = ([shutil.which(name), *options] for name, *options in self.COMMANDS)
        self.command = next((command for command in found if command[0]), None)
        self.process: subprocess.Popen | None = None

    def __str__(self) -> str:
        return self.command[0] if self.command else "Windows"

    @property
    def available(self) -> bool:
        return os.name == "nt" or self.command is not None

    def play(self, sound: np.ndarray, sr: int, soft: bool = False,
             frames: int | None = None) -> None:
        self.stop()
        if not self.available:
            raise RuntimeError("found no audio player. Install sounddevice with pip, or ffmpeg, "
                               "which comes with ffplay.")
        sf.write(str(self.file), sound, sr, subtype="PCM_16")
        self.since = time.monotonic()  # or a bit later, but it doesn't say
        if os.name == "nt":
            import winsound
            winsound.PlaySound(str(self.file), winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            self.process = subprocess.Popen(
                [*self.command, str(self.file)], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def swap(self, sound: np.ndarray, sr: int, shift: int, frames: int | None = None) -> None:
        """Go over to another version of what's playing, with a short gap: see LivePlayer."""
        first = max(0, round((time.monotonic() - self.since) * sr) + shift)
        self.play(sound[first:], sr)
        self.since -= first / sr

    def stop(self) -> None:
        if os.name == "nt":
            import winsound
            winsound.PlaySound(None, 0)
        elif self.process:
            self.process.kill()
            self.process.communicate()
            self.process = None

    close = quit = stop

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
