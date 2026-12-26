import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import pump, settle
from pitch_splitter import processing
from pitch_splitter.gui.sounds import Player
from pitch_splitter.processing import measure_lufs, process_take


def test_hearing_notes(live_gui, tmp_path: Path, monkeypatch):
    gui = live_gui
    player, recording = gui.sounds.player, sf.read(str(tmp_path / "clip.wav"), always_2d=True)[0]
    gui.panel.vars["normalize_lufs"].set("-30")

    def hear(source):
        gui.select(gui.takes[source])
        pump(gui, until=lambda: gui.sounds.playing)
        return player.played[-1]

    processed = hear((60, 0.1))
    assert measure_lufs(processed.astype(np.float32), 44100) == pytest.approx(-30, abs=0.2)
    assert gui.play_btn["text"] == "Stop"
    assert re.fullmatch(r"Processing: -\d+\.\d dB of gain, compressed by up to .*",
                        gui.v_details.get().splitlines()[1])
    prepared = list(gui.sounds.ready)
    hear((60, 0.1))  # needn't be prepared again,
    assert list(gui.sounds.ready) == prepared and len(player.played) == 2
    gui.panel.vars["compress"].set(False)
    hear((60, 0.1))  # but has to be with other settings.
    assert len(gui.sounds.ready) == 2

    gui.v_processed.set(False)
    take = gui.takes[67, 1.6]
    untouched = hear((67, 1.6))  # one that isn't a slice can be heard too
    middle = slice(500, -500)  # away from the fades
    assert untouched.shape == take.audio.shape
    assert np.allclose(untouched[middle], take.audio[middle], atol=1e-4)
    assert gui.v_details.get().splitlines()[1] == "Without processing"

    # The playhead follows the sound.
    start, end = take.start_frame / 44100, take.end_frame / 44100
    assert gui.sounds.playing[:2] == (start, end)
    pump(gui, until=lambda: gui.map.playhead and gui.map.playhead > start + 0.05)
    assert gui.map.canvas.find_withtag("playhead")
    pump(gui, until=lambda: not gui.sounds.playing)
    assert gui.map.playhead is None and gui.play_btn["text"] == "Play"
    assert not gui.map.canvas.find_withtag("playhead")

    gui.select(None)
    gui.listen(2.0)
    pump(gui, until=lambda: gui.sounds.playing)
    assert np.allclose(player.played[-1], recording[88200:], atol=1e-4)
    gui.play_or_stop()
    assert not gui.sounds.playing
    gui.map.look_at(1.0, 1.0)
    gui.play_or_stop()  # with nothing selected: from the left edge of the picture
    pump(gui, until=lambda: gui.sounds.playing)
    assert len(player.played[-1]) == 88200

    gui.v_play.set(False)
    count = len(player.played)
    gui.select(gui.takes[64, 0.6])
    settle(gui)
    assert len(player.played) == count
    player.broken = "no speakers"
    gui.play_or_stop()  # stops the recording
    gui.play_or_stop()
    pump(gui, until=lambda: "Preparing" not in gui.v_details.get())
    assert gui.v_details.get().endswith("Couldn't play it: no speakers") and not gui.sounds.playing
    player.broken = ""

    # When one can't be prepared, that doesn't matter to another that's wanted by then.

    def fail_for_c3(take, *args):
        if take.note_name == "C3":
            time.sleep(0.1)
            raise RuntimeError("a riddle")
        return process_take(take, *args)

    monkeypatch.setattr(processing, "process_take", fail_for_c3)
    gui.sounds.ready.clear()
    gui.v_play.set(True)
    gui.select(gui.takes[60, 0.1])
    pump(gui, until=lambda: "Preparing" not in gui.v_details.get())
    assert gui.v_details.get().endswith("Couldn't prepare the sound: a riddle")
    gui.select(gui.takes[60, 1.1])
    gui.select(gui.takes[64, 0.6])
    pump(gui, until=lambda: gui.sounds.playing)
    assert gui.sounds.playing[0] == gui.takes[64, 0.6].start_frame / 44100

    player.available = False
    gui.play_or_stop()
    gui.play_or_stop()
    assert "ffplay" in gui.v_details.get()


def test_sounds_that_come_too_late(live_gui):
    gui = live_gui
    gui.listen(0.0)
    gui.play_or_stop()  # while it's still being prepared
    settle(gui)
    assert not gui.sounds.player.played
    for start in (2.0, 0.0):  # which share a file
        gui.listen(start)
        pump(gui, until=lambda: gui.sounds.playing)
        assert len(gui.sounds.player.played[-1]) == round((3.0 - start) * 44100)

    # What's said about a sound belongs to the note that it's for.
    gui.v_play.set(False)
    gui.select(gui.takes[60, 0.1])
    gui.sounds.stop()
    gui.play_or_stop()
    gui.select(gui.takes[64, 0.6])
    pump(gui, until=lambda: gui.sounds.playing)
    assert gui.v_details.get().splitlines()[1:] == []
    gui.select(gui.takes[60, 0.1])
    assert gui.v_details.get().splitlines()[1].startswith("Processing: ")


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script as the player")
def test_player(tmp_path: Path, monkeypatch):
    script, sound = tmp_path / "paplay", tmp_path / "sound.wav"
    monkeypatch.setattr(shutil, "which", lambda name: str(script) if name == "paplay" else None)
    player = Player()
    assert player.available and player.command == [str(script)]
    script.write_text('#!/bin/sh\necho "$1" > "$0.played"\nexec sleep 30\n')
    script.chmod(0o755)
    player.play(sound)
    deadline = time.monotonic() + 10
    while not (tmp_path / "paplay.played").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert player.busy and player.fault() == ""
    process = player.process
    player.stop()
    assert process.returncode is not None and not player.busy  # and no zombie is left

    script.write_text('#!/bin/sh\necho "first line" >&2\necho "no speakers" >&2\nexit 1\n')
    player.play(sound)
    player.process.wait(10)
    assert player.fault() == "no speakers" and player.fault() == ""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert os.name == "nt" or not Player().available
