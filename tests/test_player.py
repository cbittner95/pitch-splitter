import importlib.util
import os
import shutil
import time
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import sine
from pitch_splitter.gui.player import LivePlayer, SystemPlayer
from pitch_splitter.gui.speaker import FADE_S, Mixer, Speaker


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
    assert not pieces(mixer, 2).any()
    mixer.start(steady(0.25, 250))  # mono, so on both sides
    first = pieces(mixer, 1)
    mixer.start(np.tile(np.float32([[0.5, 0.125]]), (100, 1)))
    assert np.all(first == 0.25)
    both = pieces(mixer, 2)
    assert np.all(both[:100] == [0.75, 0.375]) and np.all(both[100:150] == 0.25)
    assert not both[150:].any() and not mixer.voices  # it forgets those that are over
    mixer.start(steady(0.8, 100))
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
    assert not mixer.voices and np.all(sound == 0.5)  # the sound itself is left alone
    mixer.end(mixer.start(sound), 0)
    assert not pieces(mixer, 1).any()


def test_swapping_a_sound_for_another_version():
    """The same moment goes on: nobody can hear a change where there is none."""
    mixer = Mixer()
    tone = 0.5 * np.sin(np.arange(4000, dtype=np.float32) / 16)[:, np.newaxis]
    voice = mixer.start(tone)
    heard = pieces(mixer, 5)
    voice = mixer.swap(voice, tone[300:], -300, 200)
    heard = np.concatenate([heard, pieces(mixer, 1)])
    # In the middle of that, the level can rise by 6% for a moment, but smoothly.
    voice = mixer.swap(voice, np.concatenate([steady(0, 50), tone]), 350, 200)
    heard = np.concatenate([heard, pieces(mixer, 10)])
    assert np.allclose(heard[:600], tone[:600], atol=1e-6)
    assert np.allclose(heard[600:800], tone[600:800], atol=0.5 * 0.0625)
    assert np.allclose(heard[800:], tone[800:1600], atol=1e-6) and len(mixer.voices) == 1
    assert np.abs(np.diff(heard[:, 0])).max() < 1.1 * np.abs(np.diff(tone[:, 0])).max()
    louder = mixer.swap(voice, np.concatenate([steady(0, 50), tone * 1.5]), 0, 200)
    heard = pieces(mixer, 3)
    assert np.allclose(heard[200:], tone[1800:1900] * 1.5, atol=1e-6)
    mixer.end(louder, 0)
    pieces(mixer, 1)
    assert mixer.swap(louder, tone, 0, 200).done  # it's over


@pytest.fixture
def sounddevice():
    """Stand-in for sounddevice (CI has no sound card)."""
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
    return module


def test_speaker(sounddevice, monkeypatch, tmp_path: Path):
    told, sr = [], 44100
    fade = round(FADE_S * sr)
    speaker = Speaker(sounddevice, lambda **what: told.append(what))

    def saved(level, frames=sr):
        np.save(tmp_path / "sound.npy", steady(level, frames))
        return str(tmp_path / "sound.npy")

    speaker.stop()  # there's nothing to stop yet
    speaker.check()
    speaker.play(1, saved(0.5), sr, sr, False)
    assert not list(tmp_path.iterdir())  # the file isn't needed any more
    stream, = sounddevice.streams
    assert (stream.samplerate, stream.channels) == (sr, 2)
    speaker.check()
    assert not told
    assert np.all(stream.ask(100) == 0.5)
    speaker.check()
    assert told[0]["begun"] == 1 and told[0]["at"] == pytest.approx(time.monotonic() + 0.02, abs=1)

    # The next one takes its place at once, without opening anything.
    speaker.play(2, saved(-0.25), sr, sr, True)
    change = stream.ask(fade + 100)
    assert np.all(change[fade:] == -0.25) and change[0, 0] == 0.5
    assert np.abs(np.diff(change[:, 0])).max() < 1.01 * 0.75 / fade
    told.clear()
    speaker.swap(3, saved(0.25, 1500), 3000, 1000)  # with 1500 more to come
    stream.ask(500)
    speaker.check()
    assert [list(what)[0] for what in told] == ["begun"] and told[0]["begun"] == 3
    stream.ask(500)
    speaker.check()
    assert not stream.ask(3000 - 1000 - fade - 100 - 1000).any() and len(told) == 1
    speaker.check()
    assert told[1:] == [{"ended": 3}]
    speaker.swap(4, saved(0.25), sr, 0)  # too late
    assert told[2:] == [{"ended": 4}]
    speaker.play(5, saved(0.5), sr, sr, False)
    speaker.stop()
    assert not stream.ask(fade + 100)[fade:].any() and len(sounddevice.streams) == 1

    # Another sample rate needs another stream. So does a stream that broke off.
    speaker.play(6, saved(0.5), sr, 48000, False)
    assert stream.closed and sounddevice.streams[-1].samplerate == 48000
    assert len(sounddevice.looked) == 2  # for new headphones, for example
    told.clear()
    sounddevice.streams[-1].active = False
    speaker.check()
    speaker.check()
    assert len(told) == 1 and told[0]["fault"].startswith("the sound output is gone")
    speaker.play(7, saved(0.5), sr, 48000, False)
    monkeypatch.setattr("pitch_splitter.gui.speaker.PATIENCE_S", 0.05)
    time.sleep(0.1)  # or one that never asks for more
    speaker.check()
    assert len(told) == 2 and not told[1]["broken"] and len(sounddevice.streams) == 3
    speaker.play(8, saved(0.5), sr, 48000, False)
    assert len(sounddevice.streams) == 4
    speaker.close()
    assert sounddevice.streams[-1].closed

    sounddevice.broken = "Invalid sample rate"
    speaker.play(9, saved(0.5), sr, 48000, False)
    speaker.check()
    assert told[2:] == [{"fault": "Invalid sample rate", "broken": True}]

    # It can recover, even if PortAudio itself had failed to start.
    def not_started():
        raise sounddevice.PortAudioError("PortAudio not initialized", -10000)

    sounddevice.broken, sounddevice._terminate = "", not_started
    speaker.play(10, saved(0.5), sr, 48000, False)
    assert len(sounddevice.streams) == 5


SOUNDDEVICE = """
import threading, time
import numpy as np

class PortAudioError(Exception):
    pass

class OutputStream:
    latency = 0.01
    def __init__(self, sr, channels, dtype, latency, callback):
        self.sr, self.channels, self.callback, self.active = sr, channels, callback, True
    def start(self):
        threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        with open(__file__ + ".heard", "ab") as heard:
            while self.active:
                piece = np.zeros((441, self.channels), np.float32)
                self.callback(piece, 441, None, None)
                heard.write(piece.tobytes())
                heard.flush()
                time.sleep(441 / self.sr)
    def close(self):
        self.active = False

_terminate = _initialize = lambda: None
query_devices = lambda kind: {"max_output_channels": 2}
"""


def until(condition):
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


@pytest.fixture
def make_player(tmp_path: Path, monkeypatch):
    """Factory for a LivePlayer whose program finds this as its sounddevice."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    players = []

    def make(module):
        (tmp_path / "sounddevice.py").write_text(module)
        players.append(LivePlayer(tmp_path))
        return players[-1]

    yield make
    for player in players:
        player.quit()
        assert player.process.returncode is not None


def test_live_player(make_player, tmp_path: Path):
    player, sr = make_player(SOUNDDEVICE), 44100
    began = time.monotonic()
    player.play(steady(0.5, sr * 20), sr)
    assert player.busy
    until(lambda: player.latency)
    assert began < player.since < time.monotonic() + 0.02
    since = player.since
    player.swap(steady(0.25, sr * 5), sr, sr)  # one second further
    assert player.since == pytest.approx(since - 1, abs=0.01)
    time.sleep(0.2)
    assert player.since == pytest.approx(since - 1, abs=0.1) and player.busy
    player.stop()
    assert not player.busy
    player.play(steady(0.75, 4410), sr)
    until(lambda: not player.busy)  # it notices the end
    assert not player.fault() and not list(tmp_path.glob("*.npy"))
    player.quit()
    heard = np.fromfile(tmp_path / "sounddevice.py.heard", np.float32)
    assert [level for level in (0.5, 0.25, 0.75) if level in heard] == [0.5, 0.25, 0.75]
    assert not player.fault()


@pytest.mark.parametrize("module, why", [
    ("raise OSError('PortAudio library not found')", "PortAudio library not found"),
    ("class PortAudioError(Exception): pass\nraise PortAudioError('no server')", "no server"),
    ("import os; os._exit(1)", "it stopped working")])
def test_sounddevice_that_does_not_work(make_player, module, why):
    player = make_player(module)
    until(lambda: player.broken)
    assert player.fault() == why and not player.fault()
    player.play(steady(0.5, 100), 44100)
    player.stop()
    assert not player.busy


def test_live_player_needs_sounddevice(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="isn't installed"):
        LivePlayer(tmp_path)


def test_real_sounddevice_has_what_is_used():
    try:
        import sounddevice
    except Exception as exc:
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
    player.since -= 0.01
    since = player.since
    player.swap(sound, 44100, -100)  # goes on from there, after a gap
    assert player.since == pytest.approx(since + 100 / 44100, abs=0.2)
    assert 0 < len(sound) - len(sf.read(str(tmp_path / "sound.wav"))[0]) < 44100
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
