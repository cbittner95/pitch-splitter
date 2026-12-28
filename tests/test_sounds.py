import re
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import pump, settle
from pitch_splitter import processing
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
    player.trouble = "no speakers"
    gui.play_or_stop()  # stops the recording
    gui.play_or_stop()
    pump(gui, until=lambda: "Preparing" not in gui.v_details.get())
    assert gui.v_details.get().endswith("Couldn't play it: no speakers") and not gui.sounds.playing
    player.trouble = ""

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


def test_sounds_that_come_too_late(live_gui):
    gui = live_gui
    gui.listen(0.0)
    gui.play_or_stop()  # while it's still being prepared
    settle(gui)
    assert not gui.sounds.player.played
    for start in (2.0, 0.0):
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


def test_hearing_only_the_slices(live_gui, tmp_path: Path):
    gui = live_gui
    player, recording = gui.sounds.player, sf.read(str(tmp_path / "clip.wav"), always_2d=True)[0]
    gui.panel.vars["takes_per_pitch"].set("0")
    settle(gui)
    takes = [gui.takes[source] for source in ((60, 0.1), (60, 1.1), (64, 0.6))]

    def hear(start=0.0):
        gui.listen(start)
        pump(gui, until=lambda: gui.sounds.playing)
        return player.played[-1]

    # In their places, with silence instead of everything else
    gui.switch_view("muted")
    sound = hear()
    assert sound.shape == recording.shape
    silent = np.ones(len(sound), bool)
    for take in takes:
        silent[take.start_frame:take.end_frame] = False
        middle = slice(take.start_frame + 500, take.end_frame - 500)  # away from the fades
        assert np.allclose(sound[middle], recording[middle], atol=1e-4)
        assert abs(sound[take.start_frame]) < 1e-4 and abs(sound[take.end_frame - 1]) < 1e-4
    assert not sound[silent].any()
    assert np.allclose(hear(0.7), sound[30870:], atol=1e-4)
    assert not gui.sounds.ready  # nothing had to be processed

    # Lined up by pitch, as a run would write them
    gui.switch_view("up")
    sound = hear()
    settings = gui.panel.settings()
    pause, first = np.zeros((4410, 1)), 0
    for take in takes:
        written = process_take(take, 44100, settings)
        assert np.allclose(sound[first:first + len(written)], np.clip(written, -1, 1), atol=1e-4)
        first += len(written)
        assert np.array_equal(sound[first:first + 4410], pause[:len(sound) - first])
        first += 4410
    assert len(sound) == first - 4410 and len(gui.sounds.ready) == 3
    # The playhead goes on to where the next slice is in the picture.
    pump(gui, until=lambda: gui.map.playhead and gui.map.playhead > 0.55)
    assert gui.sounds.spot[0] == (60, 1.1) and gui.sounds.spot[1] > 1.1
    assert np.allclose(hear(0.7), sound[30870:], atol=1e-4)  # from the middle of one
    gui.switch_view("down")
    pump(gui, until=lambda: gui.sounds.playing)
    assert len(hear()) == len(sound) and len(gui.sounds.ready) == 3  # they were ready
    last = takes[2].end_frame - takes[2].start_frame
    assert np.array_equal(player.played[-1][:last], sound[-last:])

    # Without processing. Clicking one plays only that.
    gui.v_processed.set(False)
    middle = slice(500, 10000)
    assert np.allclose(hear()[middle], takes[2].audio[middle], atol=1e-4)
    gui.select(takes[0])
    pump(gui, until=lambda: gui.sounds.playing)
    assert len(player.played[-1]) == len(takes[0].audio) and gui.sounds.spot is None
    pump(gui, until=lambda: gui.map.playhead)
    assert gui.map.playhead >= gui.track.start_of(takes[0])


def test_slices_that_pitch_correction_made_shorter(live_gui, monkeypatch):
    """They can still be lined up: there's a bit more silence after them."""
    gui, player = live_gui, live_gui.sounds.player
    monkeypatch.setattr(processing, "process_take", lambda take, *_: take.audio[:-900] * 0 + 0.5)
    gui.switch_view("up")
    gui.listen(0.0)
    pump(gui, until=lambda: gui.sounds.playing)
    first = min(gui.track.slices, key=gui.track.start_of)
    end = first.end_frame - first.start_frame
    sound = player.played[-1]
    assert np.allclose(sound[:end - 900], 0.5, atol=1e-4) and not sound[end - 900:end].any()
    assert len(sound) == gui.track.frames
    gui.select(first)  # by itself
    pump(gui, until=lambda: gui.sounds.playing and len(player.played[-1]) == end - 900)


def test_changing_the_view_while_it_plays(live_gui):
    gui = live_gui
    player = gui.sounds.player
    gui.listen(0.7)
    pump(gui, until=lambda: gui.sounds.playing)
    gui.switch_view("muted")  # goes on from there
    pump(gui, until=lambda: len(player.played) == 2)
    assert player.shifts[1] == 30870 - round(gui.sounds.playing[0] * 44100)
    assert 0.7 < gui.sounds.playing[0] < 2
    assert len(player.played[1]) == round((3 - gui.sounds.playing[0]) * 44100)
    gui.switch_view("up")  # where the same moment can be in several slices, or in none
    assert not gui.sounds.busy

    gui.listen(0.6)
    pump(gui, until=lambda: gui.sounds.playing)
    assert gui.sounds.spot[0] == (64, 0.6)
    count = len(player.played)
    gui.switch_view("all")
    pump(gui, until=lambda: len(player.played) > count)
    assert 0.6 < gui.sounds.playing[0] < 1.2  # where that slice comes from

    # A note that's left out by now is no longer in the picture, but its sound goes on.
    gui.switch_view("up")
    gui.listen(0.0)
    pump(gui, until=lambda: gui.sounds.playing)
    gui.toggle(gui.takes[60, 0.1])
    count = len(player.played)
    settle(gui)
    assert gui.track.find(((60, 0.1), 0.2)) is None and gui.track.find(((60, 1.1), 1.2)) < 0.2
    assert gui.sounds.latest[0] is not gui.track and len(player.played) == count


def test_preparing_many_slices(live_gui, monkeypatch):
    gui = live_gui
    gui.panel.vars["takes_per_pitch"].set("0")
    settle(gui)
    gui.switch_view("up")
    begun, go_on = [], threading.Event()

    def slowly(take, *args):
        begun.append(take.source)
        assert go_on.wait(20)
        return process_take(take, *args)

    monkeypatch.setattr(processing, "process_take", slowly)
    gui.play_or_stop()
    pump(gui, until=lambda: "slice 1 of 3" in gui.v_details.get())
    assert gui.play_btn["text"] == "Stop"
    gui.play_or_stop()  # no need for the others then
    assert "Preparing" not in gui.v_details.get()
    go_on.set()
    settle(gui)
    assert begun == [(60, 0.1)] and not gui.sounds.player.played
    gui.play_or_stop()  # and that one is ready by now
    pump(gui, until=lambda: gui.sounds.playing)
    assert begun == [(60, 0.1), (60, 1.1), (64, 0.6)]
    # More are kept than usual if they're all needed, and those that aren't go first.
    gui.sounds.KEEP = 1
    gui.panel.vars["compress"].set(False)
    for _ in range(2):
        gui.listen(0.0)
        pump(gui, until=lambda: gui.sounds.playing)
    assert len(begun) == 6
    gui.select(gui.takes[67, 1.6])
    pump(gui, until=lambda: gui.sounds.playing)
    assert len(gui.sounds.ready) == 2


def test_closing_does_not_wait_for_every_slice(live_gui, monkeypatch):
    gui = live_gui
    begun, go_on, destroyed = [], threading.Event(), []

    def slowly(take, *_args):
        begun.append(take.source)
        assert go_on.wait(20)
        return take.audio

    monkeypatch.setattr(processing, "process_take", slowly)
    gui.switch_view("up")
    gui.listen(0.0)
    pump(gui, until=lambda: begun)
    destroy = gui.root.destroy
    monkeypatch.setattr(gui.root, "destroy", lambda: destroyed.append(1))
    gui.close()
    go_on.set()
    pump(gui, until=lambda: destroyed)
    assert len(begun) == 1
    monkeypatch.setattr(gui.root, "destroy", destroy)


def test_comparing_with_and_without_processing(live_gui):
    gui = live_gui
    player = gui.sounds.player
    box = next(box for box in gui.play_btn.master.winfo_children()
               if box.winfo_class() == "TCheckbutton" and box["text"] == "With processing")
    gui.select(gui.takes[60, 0.1])
    pump(gui, until=lambda: gui.sounds.playing)
    for number in (2, 3):  # the note plays again, the other way
        box.invoke()
        pump(gui, until=lambda number=number: len(player.played) == number)
        assert gui.sounds.playing[0] == gui.takes[60, 0.1].start_frame / 44100
    assert np.array_equal(player.played[0], player.played[2])
    assert not np.allclose(player.played[0], player.played[1], atol=0.01)
    gui.sounds.stop()
    gui.v_play.set(False)
    box.invoke()
    settle(gui)
    assert len(player.played) == 3

    # Slices that are lined up go on from the same moment.
    gui.switch_view("up")
    gui.root.update()
    gui.listen(0.2)
    pump(gui, until=lambda: gui.sounds.playing)
    pump(gui, until=lambda: gui.sounds._time_now() > 0.3)
    box.invoke()
    assert gui.sounds.playing  # the old sound goes on until the new one is there
    pump(gui, until=lambda: len(player.played) == 5)
    start = gui.sounds.playing[0]
    assert 0.3 < start < 0.8
    assert len(player.played[4]) == pytest.approx((gui.track.duration - start) * 44100, abs=2)
    assert player.shifts[4] == 8820 - round(start * 44100)
    assert gui.sounds._time_now() > start

    # The recording itself isn't processed, so there's nothing to switch.
    gui.switch_view("all")
    pump(gui, until=lambda: len(player.played) == 6)
    box.invoke()
    settle(gui)
    assert len(player.played) == 6 and gui.sounds.playing


def test_settings_that_change_while_it_plays(live_gui):
    """What's playing goes on from the same moment, with the new settings."""
    gui = live_gui
    player, settings = gui.sounds.player, gui.panel.vars
    gui.switch_view("up")
    gui.listen(0.1)
    pump(gui, until=lambda: gui.sounds.playing)
    settings["comp_threshold_db"].set("-50")
    pump(gui, until=lambda: len(player.played) == 2)
    start = gui.sounds.playing[0]
    assert 0.1 <= start and player.shifts[1] == 4410 - round(start * 44100)
    take = min(gui.track.slices, key=gui.track.start_of)
    written = np.clip(process_take(take, 44100, gui.panel.settings()), -1, 1)
    first = round(start * 44100)
    assert np.allclose(player.played[1][:len(written) - first], written[first:], atol=1e-4)
    # Those that make no difference to the sound change nothing.
    settings["zone_mode"].set("root")
    settings["min_confidence" if "min_confidence" in settings else "onset_threshold"].set("0.31")
    settle(gui)
    assert len(player.played) <= 3 and gui.sounds.playing

    # A single note, too
    gui.sounds.stop()
    gui.select(gui.takes[60, 0.1])
    pump(gui, until=lambda: gui.sounds.playing)
    count, before = len(player.played), gui.sounds._time_now()
    settings["compress"].set(False)
    pump(gui, until=lambda: len(player.played) > count)
    assert player.shifts[-1] == 0 and gui.sounds._time_now() >= before

    # Processing has nothing to do with the recording itself.
    gui.sounds.stop()
    gui.switch_view("all")
    gui.listen(0.0)
    pump(gui, until=lambda: gui.sounds.playing)
    count = len(player.played)
    settings["compress"].set(True)
    settle(gui)
    assert len(player.played) == count and gui.sounds.playing

    # With all but the slices muted, more slices can be heard as soon as there are more.
    gui.switch_view("muted")
    pump(gui, until=lambda: len(player.played) == count + 1)
    settings["takes_per_pitch"].set("0")
    pump(gui, until=lambda: len(player.played) == count + 2)
    assert np.count_nonzero(player.played[-1]) > np.count_nonzero(player.played[-2])


def test_playing_before_everything_is_ready(live_gui, monkeypatch):
    gui, player, allowed = live_gui, live_gui.sounds.player, threading.Semaphore(1)
    gui.panel.vars["takes_per_pitch"].set("0")
    settle(gui)
    gui.sounds.AHEAD_S, player.gapless = 0.1, True
    seen = []

    def slowly(take, _sr, settings, _log):
        assert allowed.acquire(timeout=20)
        seen.append(settings.comp_threshold_db)
        return take.audio * 0 + settings.comp_threshold_db / -100

    monkeypatch.setattr(processing, "process_take", slowly)
    slider = gui.panel.vars["comp_threshold_db"]
    slider.set("-10")
    gui.switch_view("up")
    gui.listen(0.0)
    pump(gui, until=lambda: gui.sounds.playing)  # with one of three slices
    assert len(player.played) == 1 and np.allclose(player.played[0][:1000], 0.1)
    assert len(player.played[0]) < gui.track.frames / 2

    # Changes go on with the first slices too. One that's on its way isn't given up for the
    # next, or a slider would have no effect until it's let go.
    for value in ("-20", "-30", "-40"):
        slider.set(value)
        pump(gui, until=lambda value=value: gui.settings.comp_threshold_db == float(value))
    allowed.release(2)
    pump(gui, until=lambda: len(player.played) == 2)
    assert np.allclose(player.played[1][:1000], 0.2)
    allowed.release(10)
    pump(gui, until=lambda: len(player.played[-1]) > gui.track.frames * 0.6)
    settle(gui)
    assert np.allclose(player.played[-1][:1000], 0.4) and -30 not in seen
    assert np.allclose(player.played[-1][-1000:], 0.4)
    assert player.shifts[-1] == 0  # the rest just takes its place


def test_change_that_is_ready_too_late(live_gui, monkeypatch):
    gui, go_on = live_gui, threading.Event()
    gui.select(gui.takes[60, 0.1])
    pump(gui, until=lambda: gui.sounds.playing)
    monkeypatch.setattr(processing, "process_take", lambda take, *_: go_on.wait(20) and take.audio)
    gui.panel.vars["compress"].set(False)
    pump(gui, until=lambda: not gui.sounds.playing)
    assert not gui.sounds.busy and gui.play_btn["text"] == "Play"
    go_on.set()
    settle(gui)
    assert len(gui.sounds.player.played) == 1


def test_when_the_better_player_fails(live_gui):
    gui = live_gui
    spare = gui.sounds.spare
    better = gui.sounds.player = type(spare)()
    spare.available = True
    gui.select(gui.takes[60, 0.1])
    pump(gui, until=lambda: gui.sounds.playing)
    better.broken, better.fault = True, lambda: "Error querying device -1"
    pump(gui, until=lambda: spare.played)  # the same sound again
    assert np.array_equal(spare.played[0], better.played[0]) and gui.sounds.player is spare
    pump(gui, until=lambda: "as sounddevice failed: Error querying device -1" in
         gui.log_box.get("1.0", "end"))

    # That can show before anything has been played.
    gui.sounds.stop()
    gui.sounds.player = better
    pump(gui, until=lambda: gui.sounds.player is spare)


def test_letting_go_of_the_sound_card(live_gui, monkeypatch):
    gui, closed = live_gui, []
    monkeypatch.setattr(gui.sounds.player, "close", lambda: closed.append(1), raising=False)
    gui.sounds.REST_S = 0.2
    gui.select(gui.takes[60, 0.1])
    pump(gui, until=lambda: gui.sounds.playing)
    closed.clear()
    pump(gui, until=lambda: not gui.sounds.playing)
    assert not closed
    pump(gui, until=lambda: closed)
    before = time.monotonic()
    pump(gui, until=lambda: time.monotonic() > before + 0.5)
    assert len(closed) == 1
