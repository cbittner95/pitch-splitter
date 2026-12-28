"""Getting sounds to the speakers: with sounddevice, or else a player that the system has."""

import contextlib
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

FADE_S = 0.005    # how long a sound takes to stop, so that it doesn't click
LATENCY_S = 0.03  # how far ahead sound is made: less is quicker, but has gaps sooner
PATIENCE_S = 1.0  # how long the sound card may be quiet before it counts as gone


class Voice:
    """One sound that is playing."""

    def __init__(self, sound: np.ndarray, fade_in: int = 0):
        self.sound, self.place = sound, 0
        self.fade_in = fade_in           # how many frames it takes to get to full level
        self.fade_out: int | None = None  # how many it takes to end from now on, if it should
        self.faded = 0                   # how many of those are over

    @property
    def done(self) -> bool:
        return self.place >= len(self.sound) or (
            self.fade_out is not None and self.faded >= self.fade_out)

    def next(self, frames: int) -> np.ndarray:
        part = self.sound[self.place:self.place + frames]
        if self.place < self.fade_in:
            ramp = np.arange(self.place, self.place + len(part)) / self.fade_in
            part = part * np.minimum(1, ramp, dtype=np.float32)[:, np.newaxis]
        fade_out = self.fade_out  # which the window may set at any time
        if fade_out is not None:
            ramp = 1 - np.arange(self.faded, self.faded + len(part)) / max(1, fade_out)
            part = part * np.maximum(0, ramp, dtype=np.float32)[:, np.newaxis]
            self.faded += len(part)
        self.place += len(part)
        return part


class Mixer:
    """Adds up any number of sounds, piece by piece.

    The window starts and ends sounds while the sound card's own thread asks for the next
    piece. So only the window changes the list of voices, and always for a new one."""

    def __init__(self):
        self.voices: tuple[Voice, ...] = ()

    @property
    def busy(self) -> bool:
        return any(not voice.done for voice in self.voices)

    def start(self, sound: np.ndarray, fade_in: int = 0) -> Voice:
        """Play a sound (frames, channels), along with those that are playing already."""
        voice = Voice(sound, fade_in)
        self.voices = (*(each for each in self.voices if not each.done), voice)
        return voice

    def end(self, voice: Voice, frames: int) -> None:
        """Fade a sound out."""
        if voice.fade_out is None:
            voice.fade_out = frames

    def fill(self, piece: np.ndarray) -> None:
        """Write what comes next to a piece (frames, channels) of the output."""
        piece.fill(0)
        for voice in self.voices:
            if not voice.done:
                part = voice.next(len(piece))
                if piece.shape[1] == 1:
                    part = part.mean(axis=1, keepdims=True)
                piece[:len(part)] += part  # mono goes to both sides
        np.clip(piece, -1, 1, out=piece)


class LivePlayer:
    """Plays through sounddevice, which starts and stops at once.

    Making one raises a RuntimeError if sounddevice, or the PortAudio library that it uses,
    isn't there or doesn't work."""

    def __init__(self):
        try:
            import sounddevice
        except Exception as exc:  # its own kind of error, if the system's sound isn't running
            raise RuntimeError(exc.args[0] if exc.args else repr(exc)) from exc
        self.device = sounddevice
        self.mixer, self.stream, self.sr = Mixer(), None, 0
        self.asked = 0.0  # when the sound card last asked for a piece

    @property
    def delay(self) -> float:
        """How many seconds after it's made a sound is heard."""
        return self.stream.latency if self.stream else 0.0

    def play(self, sound: np.ndarray, sr: int, soft: bool = False) -> None:
        """Play a sound instead of those that are playing. If it's `soft`, it fades in, for
        sounds that start in the middle of something."""
        if self.stream and (self.sr != sr or not self._alive):
            self.close()
        fade = round(FADE_S * sr)
        for voice in self.mixer.voices:
            self.mixer.end(voice, fade)
        self.mixer.start(sound, fade if soft else 0)
        if not self.stream:
            self.sr = sr
            try:
                self._open()
            except self.device.PortAudioError as exc:
                self.close()
                raise RuntimeError(exc.args[0]) from exc

    def _open(self) -> None:
        # PortAudio only looks for devices when it starts, so it would miss new headphones.
        with contextlib.suppress(self.device.PortAudioError):  # if it didn't start last time
            self.device._terminate()
        self.device._initialize()
        channels = self.device.query_devices(kind="output")["max_output_channels"]
        self.stream = self.device.OutputStream(
            self.sr, channels=min(2, channels), dtype="float32", latency=LATENCY_S,
            callback=self._fill)
        self.asked = time.monotonic()
        self.stream.start()

    def _fill(self, piece: np.ndarray, *_about) -> None:
        self.asked = time.monotonic()
        self.mixer.fill(piece)

    @property
    def _alive(self) -> bool:
        """Whether the sound card still takes sound. When headphones are disconnected, it may
        just never ask again."""
        return bool(self.stream and self.stream.active
                    and time.monotonic() - self.asked < PATIENCE_S)

    def stop(self) -> None:
        for voice in self.mixer.voices:
            self.mixer.end(voice, round(FADE_S * self.sr))

    def close(self) -> None:
        """Let go of the sound card. The next sound takes a moment longer to start."""
        stream, self.stream, self.mixer = self.stream, None, Mixer()
        if stream:
            stream.close()

    @property
    def busy(self) -> bool:
        return self.mixer.busy and self._alive

    def fault(self) -> str:
        """What went wrong, if it stopped by itself."""
        if self.mixer.busy and self.stream and not self._alive:
            self.close()
            return "the sound output is gone. Try again to use another one."
        return ""


class SystemPlayer:
    """Plays one sound at a time, by starting a player that the system already has."""
    COMMANDS = (("afplay",), ("pw-play",), ("paplay",), ("aplay", "-q"),
                ("ffplay", "-nodisp", "-autoexit", "-loglevel", "error"), ("play", "-q"))
    delay = 0.0  # is unknown

    def __init__(self, folder: Path):
        self.file = folder / "sound.wav"
        found = ([shutil.which(name), *options] for name, *options in self.COMMANDS)
        self.command = next((command for command in found if command[0]), None)
        self.process: subprocess.Popen | None = None

    def __str__(self) -> str:
        return self.command[0] if self.command else "Windows"

    @property
    def available(self) -> bool:
        return os.name == "nt" or self.command is not None

    def play(self, sound: np.ndarray, sr: int, soft: bool = False) -> None:
        self.stop()
        if not self.available:
            raise RuntimeError("found no audio player. Install sounddevice with pip, or ffmpeg, "
                               "which comes with ffplay.")
        sf.write(str(self.file), sound, sr, subtype="PCM_16")
        if os.name == "nt":
            import winsound
            winsound.PlaySound(str(self.file), winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            self.process = subprocess.Popen(
                [*self.command, str(self.file)], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def stop(self) -> None:
        if os.name == "nt":
            import winsound
            winsound.PlaySound(None, 0)
        elif self.process:
            self.process.kill()
            self.process.communicate()
            self.process = None

    close = stop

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
