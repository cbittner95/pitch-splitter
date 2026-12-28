"""The program that hands sounds to the sound card. LivePlayer in player.py starts it.

It's a program of its own because Python does one thing at a time: in the window's program,
the sound would break off whenever the window is busy for a moment. It starts quickly, as it
uses nothing else of this package.

Commands come in as lines of JSON, such as ["stop"], which calls that method of Speaker. What
there is to tell goes out as lines of JSON too."""

import contextlib
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

FADE_S = 0.005    # how long a sound takes to stop, so that it doesn't click
SWAP_S = 0.02     # how long it takes to change into another version of it
LATENCY_S = 0.03  # how far ahead sound is made: less is quicker, but has gaps sooner
PATIENCE_S = 1.0  # how long the sound card may be quiet before it counts as gone
CHECK_S = 0.02    # how often to look whether a sound has begun or ended


class Voice:
    """One sound that is playing."""

    def __init__(self, sound: np.ndarray, fade_in: int = 0, place: int = 0):
        self.sound, self.place = sound, place  # which frame of it comes next
        self.fade_in, self.age = fade_in, 0    # how many frames it takes to get to full level
        self.fade_out: int | None = None       # how many to end from now on, if it should
        self.faded = 0                         # how many of those are over
        self.zero: float | None = None         # when its first frame was, or would have been, due

    @property
    def done(self) -> bool:
        return self.place >= len(self.sound) or (
            self.fade_out is not None and self.faded >= self.fade_out)

    def next(self, frames: int) -> np.ndarray:
        part = self.sound[self.place:self.place + frames]
        if self.age < self.fade_in:
            ramp = np.arange(self.age, self.age + len(part)) / self.fade_in
            part = part * np.minimum(1, ramp, dtype=np.float32)[:, np.newaxis]
        if self.fade_out is not None:
            ramp = 1 - np.arange(self.faded, self.faded + len(part)) / max(1, self.fade_out)
            part = part * np.maximum(0, ramp, dtype=np.float32)[:, np.newaxis]
            self.faded += len(part)
        self.place += len(part)
        self.age += len(part)
        return part


class Mixer:
    """Adds up any number of sounds, piece by piece. The sound card asks for the pieces on a
    thread of its own, so there's a lock."""

    def __init__(self):
        self.voices: list[Voice] = []
        self.lock = threading.Lock()

    def start(self, sound: np.ndarray, fade_in: int = 0) -> Voice:
        """Play a sound (frames, channels), along with those that are playing already."""
        voice = Voice(sound, fade_in)
        with self.lock:
            self.voices.append(voice)
        return voice

    def end(self, voice: Voice, frames: int) -> None:
        """Fade a sound out."""
        with self.lock:
            if voice.fade_out is None:
                voice.fade_out = frames

    def swap(self, voice: Voice, sound: np.ndarray, shift: int, frames: int) -> Voice:
        """Go over to another sound without a gap. Frame n + `shift` of it comes where frame n
        of the old one would have."""
        with self.lock:
            new = Voice(sound, frames, max(0, voice.place + shift))
            if voice.done:
                new.place = len(sound)
            elif voice.fade_out is None:
                voice.fade_out = frames
            self.voices.append(new)
        return new

    def fill(self, piece: np.ndarray, sr: int = 1) -> None:
        """Write what comes next to a piece (frames, channels) of the output."""
        now = time.monotonic()
        piece.fill(0)
        with self.lock:
            for voice in self.voices:
                if voice.zero is None:
                    voice.zero = now - voice.place / sr
                if voice.done:
                    continue
                part = voice.next(len(piece))
                if piece.shape[1] == 1:
                    part = part.mean(axis=1, keepdims=True)
                piece[:len(part)] += part  # mono goes to both sides
            self.voices = [voice for voice in self.voices if not voice.done]
        np.clip(piece, -1, 1, out=piece)


class Speaker:
    """Plays one sound after another. Each has a number, for telling when it begins and ends."""

    def __init__(self, device, tell):
        self.device, self.tell = device, tell  # the sounddevice module, and what to tell with
        self.mixer, self.stream, self.sr = Mixer(), None, 0
        self.voice: Voice | None = None        # the latest sound, until it has ended
        self.number, self.begun = 0, False
        self.asked = 0.0                       # when the sound card last asked for a piece

    def play(self, number: int, file: str, frames: int, sr: int, soft: bool) -> None:
        """Play a sound instead of what is playing. If it's `soft`, it fades in, for sounds that
        start in the middle of something. If it will be longer than the file, `frames` says how
        long."""
        sound = self._load(file, frames)
        if self.stream and (self.sr != sr or not self._alive):
            self.close()
        self.sr = sr
        self.stop()
        self.voice = self.mixer.start(sound, round(FADE_S * sr) if soft else 0)
        self.number, self.begun = number, False
        if not self.stream:
            try:
                self._open()
            except self.device.PortAudioError as exc:
                self.close()
                self.tell(fault=str(exc.args[0]), broken=True)

    def swap(self, number: int, file: str, frames: int, shift: int) -> None:
        """Go over to another version of what's playing: see Mixer."""
        sound = self._load(file, frames)
        self.number = number
        if self.voice:
            self.voice, self.begun = self.mixer.swap(
                self.voice, sound, shift, round(SWAP_S * self.sr)), False
        else:
            self.tell(ended=number)

    def stop(self) -> None:
        if self.voice:
            self.mixer.end(self.voice, round(FADE_S * self.sr))
            self.voice = None

    def close(self) -> None:
        """Let go of the sound card. The next sound takes a moment longer to start."""
        stream, self.stream, self.voice, self.mixer = self.stream, None, None, Mixer()
        if stream:
            stream.close()

    def check(self) -> None:
        """Tell what has happened."""
        if self.voice and not self.begun and self.voice.zero is not None:
            self.begun = True
            latency = self.stream.latency
            self.tell(begun=self.number, at=self.voice.zero + latency, latency=latency)
        if self.voice and self.voice.done:
            self.voice = None
            self.tell(ended=self.number)
        if self.voice and not self._alive:
            self.close()
            self.tell(fault="the sound output is gone. Try again to use another one.",
                      broken=False)

    @staticmethod
    def _load(file: str, frames: int) -> np.ndarray:
        sound = np.load(file)
        Path(file).unlink()
        if len(sound) == frames:
            return sound
        whole = np.zeros((frames, sound.shape[1]), np.float32)
        whole[:len(sound)] = sound
        return whole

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
        self.mixer.fill(piece, self.sr)

    @property
    def _alive(self) -> bool:
        """Whether the sound card still takes sound. When headphones are disconnected, it may
        just never ask again."""
        return self.stream.active and time.monotonic() - self.asked < PATIENCE_S


def main() -> None:
    def tell(**what) -> None:
        print(json.dumps(what), flush=True)

    def listen() -> None:
        for line in sys.stdin:
            commands.put(json.loads(line))
        commands.put(None)  # the window is gone

    try:
        import sounddevice
    except Exception as exc:  # its own kind of error, if the system's sound isn't running
        tell(fault=str(exc.args[0] if exc.args else repr(exc)), broken=True)
        return
    speaker, commands = Speaker(sounddevice, tell), queue.SimpleQueue()
    threading.Thread(target=listen, daemon=True).start()
    while True:
        with contextlib.suppress(queue.Empty):
            command = commands.get(timeout=CHECK_S if speaker.voice else None)
            if command is None:
                break
            name, *details = command
            getattr(speaker, name)(*details)
        speaker.check()
    speaker.close()


if __name__ == "__main__":
    main()
