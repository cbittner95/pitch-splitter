import os
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import sine
from pitch_splitter.gui.player import FADE_S, LivePlayer, Mixer, SystemPlayer


def pieces(mixer, count, frames=100, channels=2):
    """What the sound card gets when it asks for a few pieces."""
    found = []
    for _ in range(count):
        found.append(np.full((frames, channels), 9, np.float32))  # whatever was there before
        mixer.fill(found[-1])
    return np.concatenate(found)


def steady(level, frames, channels=1):
    return np.full((frames, channels), level, np.float32)


def test_mixing_several_sounds():
    mixer = Mixer()
    assert not mixer.busy and not pieces(mixer, 2).any()
    mixer.start(steady(0.25, 250))  # mono, so on both sides
    first = pieces(mixer, 1)
    mixer.start(np.tile(np.float32([[0.5, 0.125]]), (100, 1)))
    assert mixer.busy and np.all(first == 0.25)
    both = pieces(mixer, 2)
    assert np.all(both[:100] == [0.75, 0.375]) and np.all(both[100:150] == 0.25)
    assert not both[150:].any() and not mixer.busy
    mixer.start(steady(0.8, 100))
    assert len(mixer.voices) == 1  # it forgets those that are over
    mixer.start(steady(0.8, 100))
    assert pieces(mixer, 1).max() == 1  # no louder than that
    mixer.start(np.tile(np.float32([[0.5, 0.25]]), (100, 1)))
    assert np.all(pieces(mixer, 1, channels=1) == 0.375)


def test_fading_does_not_click():
    mixer = Mixer()
    sound = steady(0.5, 1000)
    voice = mixer.start(sound, fade_in=200)
    heard = pieces(mixer, 3)
    mixer.end(voice, 150)
    mixer.end(voice, 9999)  # it's ending already
    heard = np.concatenate([heard, pieces(mixer, 3)])
    assert heard[0, 0] == 0 and np.all(heard[200:300] == 0.5) and not heard[450:].any()
    assert np.abs(np.diff(heard[:, 0])).max() < 0.5 / 140
    assert not mixer.busy and np.all(sound == 0.5)  # the sound itself is left alone
    mixer.end(mixer.start(sound), 0)
    assert not mixer.busy and not pieces(mixer, 1).any()


@pytest.fixture
def sounddevice(monkeypatch):
    """Stand-in for sounddevice (CI has no sound card, and no PortAudio)."""
    module = types.ModuleType("sounddevice")
    module.streams, module.looked, module.broken = [], [], ""

    class PortAudioError(Exception):
        pass

    class OutputStream:
        latency = 0.02

        def __init__(self, samplerate, channels, dtype, latency, callback):
            if module.broken:
                raise PortAudioError(module.broken, -1)
            self.samplerate, self.channels, self.callback = samplerate, channels, callback
            self.active, self.closed = False, False
            module.streams.append(self)

        def start(self):
            self.active = True

        def close(self):
            self.active, self.closed = False, True

        def ask(self, frames):
            piece = np.zeros((frames, self.channels), np.float32)
            self.callback(piece, frames, None, None)
            return piece

    module.PortAudioError, module.OutputStream = PortAudioError, OutputStream
    module._terminate, module._initialize = (lambda: None), (lambda: module.looked.append(1))
    module.query_devices = lambda kind: {"max_output_channels": 8}
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    return module


def test_live_player(sounddevice, monkeypatch):
    player, sr = LivePlayer(), 44100
    fade = round(FADE_S * sr)
    player.stop()  # there's nothing to stop yet
    assert not player.busy and player.delay == 0
    player.play(steady(0.5, sr), sr)
    stream, = sounddevice.streams
    assert (stream.samplerate, stream.channels) == (sr, 2) and player.delay == 0.02
    assert player.busy and np.all(stream.ask(100) == 0.5)

    # The next one takes its place at once, without opening anything.
    player.play(steady(-0.25, sr), sr, soft=True)
    change = stream.ask(fade + 100)
    assert np.all(change[fade:] == -0.25) and change[0, 0] == 0.5
    assert np.abs(np.diff(change[:, 0])).max() < 1.01 * 0.75 / fade
    player.stop()
    assert not stream.ask(fade + 100)[fade:].any()
    assert not player.busy and not player.fault() and len(sounddevice.streams) == 1

    # Another sample rate needs another stream. So does a stream that broke off.
    player.play(steady(0.5, 48000), 48000)
    assert stream.closed and sounddevice.streams[-1].samplerate == 48000
    assert len(sounddevice.looked) == 2  # for new headphones, for example
    sounddevice.streams[-1].active = False
    assert not player.busy and player.fault().startswith("the sound output is gone")
    assert not player.fault()
    player.play(steady(0.5, 48000), 48000)
    assert player.busy and len(sounddevice.streams) == 3
    monkeypatch.setattr("pitch_splitter.gui.player.PATIENCE_S", 0.05)
    time.sleep(0.1)  # or one that never asks for more
    assert not player.busy and player.fault().startswith("the sound output is gone")
    player.play(steady(0.5, 48000), 48000)
    assert len(sounddevice.streams) == 4
    player.close()
    assert sounddevice.streams[-1].closed and not player.busy

    sounddevice.broken = "Invalid sample rate"
    with pytest.raises(RuntimeError, match="^Invalid sample rate$"):
        player.play(steady(0.5, 48000), 48000)
    assert not player.busy and not player.fault()

    # It can recover, even if PortAudio itself had failed to start.
    def not_started():
        raise sounddevice.PortAudioError("PortAudio not initialized", -10000)

    sounddevice.broken, sounddevice._terminate = "", not_started
    player.play(steady(0.5, 48000), 48000)
    assert player.busy


@pytest.mark.parametrize("problem", [
    "OSError('PortAudio library not found')",
    "type('PortAudioError', (Exception,), {})('no server', -9999)"])
def test_sounddevice_that_does_not_load(tmp_path: Path, monkeypatch, problem):
    (tmp_path / "sounddevice.py").write_text(f"raise {problem}")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    with pytest.raises(RuntimeError, match="^(PortAudio library not found|no server)$"):
        LivePlayer()


def test_real_sounddevice_has_what_is_used():
    try:
        sounddevice = LivePlayer().device
    except RuntimeError as exc:
        pytest.skip(str(exc))
    for name in ("_terminate", "_initialize", "query_devices", "OutputStream", "PortAudioError"):
        assert hasattr(sounddevice, name)


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script as the player")
def test_system_player(tmp_path: Path, monkeypatch):
    script, sound = tmp_path / "paplay", sine(440)
    monkeypatch.setattr(shutil, "which", lambda name: str(script) if name == "paplay" else None)
    player = SystemPlayer(tmp_path)
    assert player.available and player.command == [str(script)]
    script.write_text('#!/bin/sh\necho "$1" > "$0.played"\nexec sleep 30\n')
    script.chmod(0o755)
    player.play(sound, 44100)
    deadline = time.monotonic() + 10
    while not (tmp_path / "paplay.played").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert np.allclose(sf.read(str(tmp_path / "sound.wav"))[0], sound, atol=1e-4)
    assert player.busy and player.fault() == ""
    process = player.process
    player.stop()
    assert process.returncode is not None and not player.busy  # and no zombie is left

    script.write_text('#!/bin/sh\necho "first line" >&2\necho "no speakers" >&2\nexit 1\n')
    player.play(sound, 44100)
    player.process.wait(10)
    assert player.fault() == "no speakers" and player.fault() == ""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    player = SystemPlayer(tmp_path)
    assert not player.available
    with pytest.raises(RuntimeError, match="Install sounddevice"):
        player.play(sound, 44100)
