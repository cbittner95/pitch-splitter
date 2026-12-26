import itertools
import shutil
import threading
import types
from pathlib import Path

import pytest
import soundfile as sf

from conftest import FOUND
from helpers import at, click, pump, rows_of, settle, sine, slices_of
from pitch_splitter import detection, processing
from pitch_splitter.gui import window
from pitch_splitter.gui.window import collect_inputs
from pitch_splitter.settings import Settings


def test_collect_inputs(tmp_path: Path):
    for name in ("b.wav", "a.MP3", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    names = [p.name for p in collect_inputs(str(tmp_path))]
    assert names == ["a.MP3", "b.wav"]
    pair = f"{tmp_path / 'b.wav'}; {tmp_path / 'a.MP3'}"
    assert [p.name for p in collect_inputs(pair)] == ["b.wav", "a.MP3"]
    assert collect_inputs(" ; ") == []
    with pytest.raises(FileNotFoundError):
        collect_inputs(str(tmp_path / "missing.wav"))


def test_collect_inputs_skips_hidden_files(tmp_path: Path):
    for name in ("song.wav", "._song.wav"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in collect_inputs(str(tmp_path))] == ["song.wav"]


def test_gui_form_and_batch_run(make_gui, tmp_path: Path, monkeypatch):
    for name in ("one.wav", "two.wav"):
        sf.write(str(tmp_path / name), sine(261.63), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [(0.0, 0.4, 60, 0.9, [])])
    gui = make_gui(prefill=tmp_path)
    panel = gui.panel
    panel.normalize.set(False)
    panel.vars["pitch_correct"].set(False)
    panel.vars["note_naming"].set("standard")
    panel.vars["min_duration_s"].set("nan")
    with pytest.raises(ValueError, match="finite"):
        panel.settings()
    panel.vars["min_duration_s"].set("100")
    assert panel.settings().min_duration_s == 0.1

    gui.run()
    pump(gui, until=lambda: not gui.running)
    assert len(gui.outputs) == 2
    for stem in ("one", "two"):
        assert (tmp_path / f"{stem}_slices" / "060_C4_001.wav").is_file()
    assert "2 folder(s) written" in gui.v_status.get()


@pytest.fixture
def working_gui(make_gui, monkeypatch, tmp_path: Path):
    """A GUI set up to process one.wav and two.wav. Detection of two.wav waits
    for gui.release, so a test can act while the run is in progress."""
    for name in ("one.wav", "two.wav"):
        sf.write(str(tmp_path / name), sine(261.63), 44100)
    gui = make_gui()
    gui.v_inputs.set(str(tmp_path))
    gui.panel.normalize.set(False)
    for name in ("compress", "pitch_correct"):
        gui.panel.vars[name].set(False)
    gui.waiting, gui.release = threading.Event(), threading.Event()

    def detect(path, _settings, progress):
        progress(0.5)
        if path.name == "two.wav":
            gui.waiting.set()
            assert gui.release.wait(20)
            progress(0.6)
        return [(0.0, 0.3, 60, 0.9, []), (0.3, 0.5, 64, 0.9, [])]

    monkeypatch.setattr(detection, "detect_notes", detect)
    return gui


def test_gui_preview_then_run(working_gui, tmp_path: Path):
    gui = working_gui
    gui.release.set()
    gui.preview_btn.invoke()
    assert gui.running and gui.run_btn.instate(["disabled"])
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Preview: a run would write 4 slice(s) from 2 file(s)"
    log = gui.log_box.get("1.0", "end")
    assert log.count("064_E3_002.wav") == 2 and "conf 0.90" in log
    assert not list(tmp_path.glob("*_slices")) and gui.open_btn.instate(["disabled"])

    gui.run_btn.invoke()
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Done: 2 folder(s) written"
    assert gui.progress["value"] == 1 and gui.stop_btn.instate(["disabled"])
    folders = [str(tmp_path / f"{stem}_slices") for stem in ("one", "two")]
    assert gui.outputs == folders and gui.open_btn.instate(["!disabled"])
    gui.preview()  # keeps the last run's folders within reach
    pump(gui, until=lambda: not gui.running)
    assert gui.outputs == folders and gui.open_btn.instate(["!disabled"])


def test_gui_stop_keeps_finished_files(working_gui, tmp_path: Path):
    gui = working_gui
    gui.run()
    # File 1 of 2 is done and file 2 is halfway through detection, 40% of its work.
    pump(gui, until=lambda: gui.progress["value"] == pytest.approx((1 + 0.5 * 0.4) / 2))
    gui.stop_btn.invoke()
    assert gui.v_status.get() == "Stopping…" and gui.stop_btn.instate(["disabled"])
    gui.release.set()
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Stopped: 1 folder(s) written"
    assert [p.name for p in tmp_path.glob("*_slices")] == ["one_slices"]
    assert gui.run_btn.instate(["!disabled"]) and gui.progress["value"] == 0

    gui.run()  # and it can run again
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Done: 2 folder(s) written"


def test_gui_asks_before_closing_during_a_run(working_gui, monkeypatch, tmp_path: Path):
    gui = working_gui
    answers = [False, True]
    monkeypatch.setattr(gui.messagebox, "askokcancel", lambda *_a, **_k: answers.pop(0))
    destroyed = []
    destroy = gui.root.destroy
    monkeypatch.setattr(gui.root, "destroy", lambda: destroyed.append(1))
    gui.run()
    pump(gui, until=gui.waiting.is_set)
    gui.close()
    assert not gui.stopping.is_set()
    gui.close()
    assert gui.stopping.is_set() and not destroyed  # the worker still has to clean up
    gui.release.set()
    pump(gui, until=lambda: destroyed)
    assert [p.name for p in tmp_path.glob("*_slices")] == ["one_slices"]
    gui.close()  # nothing running: closes without asking
    assert len(destroyed) == 2 and not answers
    monkeypatch.setattr(gui.root, "destroy", destroy)


def test_a_run_comes_before_a_look(working_gui, monkeypatch, tmp_path: Path):
    """Only one of them works at a time, because they share what the detector has found."""
    gui = working_gui
    at_work, most = [], []
    detect = detection.detect_notes  # the fixture's

    def counted(path, *args):
        at_work.append(path)
        most.append(len(at_work))
        try:
            return detect(path, *args)
        finally:
            at_work.remove(path)

    monkeypatch.setattr(detection, "detect_notes", counted)
    settle(gui)
    gui._show_file(gui.files[1])  # two.wav, which waits to be released
    pump(gui, until=gui.waiting.is_set)
    gui.waiting.clear()
    gui.run()
    assert gui.running and gui.waiting_run  # it has to wait for the look to stop
    gui.release.set()
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Done: 2 folder(s) written"
    settle(gui)
    assert gui.plan and gui.shown.name == "two.wav"  # and the look was made up for
    assert max(most) == 1


def test_closing_waits_for_a_look(working_gui, monkeypatch):
    gui = working_gui
    destroyed = []
    destroy = gui.root.destroy
    monkeypatch.setattr(gui.root, "destroy", lambda: destroyed.append(1))
    settle(gui)
    gui._show_file(gui.files[1])
    pump(gui, until=gui.waiting.is_set)
    gui.close()  # without asking, as nothing gets lost
    assert not gui.root.winfo_viewable() and not destroyed
    gui.release.set()
    pump(gui, until=lambda: destroyed)
    assert not gui.threads.busy
    monkeypatch.setattr(gui.root, "destroy", destroy)


def test_space_bar_plays_and_stops(live_gui):
    gui = live_gui
    number, box = (gui.panel.controls[name][1] for name in ("min_confidence", "audible_only"))
    for widget in (gui.map.canvas, number.slider, number.field):
        widget.focus_force()
        gui.root.update()
        widget.event_generate("<space>")
        pump(gui, until=lambda: gui.sounds.playing)
        widget.event_generate("<space>")
        assert not gui.sounds.busy
    assert number.field.get() == "0.3"
    box.focus_force()  # which has a use of its own for it
    gui.root.update()
    box.event_generate("<space>")
    assert not gui.sounds.busy


def test_window_cleans_up_after_itself(live_gui):
    gui = live_gui
    folder = Path(gui.temp.name)
    gui.select(gui.takes[60, 0.1])
    pump(gui, until=lambda: gui.sounds.playing)
    assert list(folder.glob("*.wav"))
    stopped = []
    gui.sounds.player.stop = lambda: stopped.append(1)
    gui._clean_up(types.SimpleNamespace(widget=gui.root))
    assert stopped and not folder.exists()


def test_gui_opens_output_without_a_common_folder(make_gui, monkeypatch):
    gui = make_gui()
    opened = []
    monkeypatch.setattr(window, "open_folder", opened.append)
    for outputs in (["/a/x/one", "/a/x/two"], ["relative/one", "/absolute/two"]):
        gui.outputs = outputs
        gui.open_output()
    assert opened == ["/a/x", "relative/one"]


def test_empty_window_asks_for_files(make_gui, monkeypatch, tmp_path: Path):
    sf.write(str(tmp_path / "clip.wav"), sine(261.63), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [(0.0, 0.4, 60, 0.9, [])])
    gui = make_gui()
    settle(gui)
    assert "choose" in gui.map.message and gui.v_details.get().strip() == ""
    click(gui.map.canvas, 200, 100)  # the user changes their mind in the dialog
    monkeypatch.setattr(gui.filedialog, "askopenfilenames",
                        lambda **_kw: (str(tmp_path / "clip.wav"),))
    click(gui.map.canvas, 400, 100)
    settle(gui)
    assert gui.v_inputs.get() == str(tmp_path / "clip.wav") and slices_of(gui) == [(60, 0.0)]


def test_files(live_gui, tmp_path: Path, monkeypatch):
    gui = live_gui
    gui.toggle(gui.takes[72, 2.1])
    settle(gui)
    sf.write(str(tmp_path / "second.wav"), sine(440, duration_s=2.5), 48000)
    (tmp_path / "notes.txt").write_text("not audio")
    gui._choose_inputs([str(tmp_path)])
    settle(gui)
    assert gui.file_box["values"] == ("clip.wav", "second.wav") and gui.file_box.winfo_ismapped()
    assert gui.shown.name == gui.file_box.get() == "clip.wav"  # stays with the shown file
    assert gui.run_btn["text"] == "Export from 2 files" and gui.preview_btn.winfo_ismapped()

    gui.file_box.current(1)
    gui.file_box.event_generate("<<ComboboxSelected>>")
    assert gui.root.title() == "Pitch Splitter – second.wav" and gui.map.track.recording is None
    settle(gui)
    assert gui.recording.path.name == "second.wav" and "48 kHz stereo" in gui.v_about.get()
    assert (72, 2.1) not in slices_of(gui) and gui.undo_btn.instate(["disabled"])
    gui._show_file(gui.files[0])
    settle(gui)
    assert (72, 2.1) in slices_of(gui)  # remembers the choices for each file

    # A file that's saved again while another window is in use
    sf.write(str(tmp_path / "clip.wav"), sine(440, duration_s=2.5), 44100)
    gui.root.event_generate("<FocusIn>")
    settle(gui)
    assert gui.recording.duration == 2.5 and "stereo" in gui.v_about.get()

    for text, message in ((tmp_path / "missing.wav", "Not found: "), ("", "choose")):
        gui.v_inputs.set(str(text))
        settle(gui)
        assert message in gui.map.message
        assert not gui.takes and gui.root.title() == "Pitch Splitter"
        assert gui.run_btn["text"] == "Export" and gui.play_btn.instate(["disabled"])
    monkeypatch.setattr(shutil, "which", lambda _name: None)  # ffmpeg may not be there
    (tmp_path / "broken.wav").write_bytes(b"RIFF")
    gui.v_inputs.set(str(tmp_path / "broken.wav"))
    settle(gui)
    assert "broken.wav" in gui.map.message and not gui.plan


def test_window_shows_what_a_run_would_do(live_gui, tmp_path: Path):
    gui = live_gui
    panel = gui.panel
    assert slices_of(gui) == [(60, 0.1), (64, 0.6)]
    assert [take.source for take in gui.map.drawn if not take.left_out] == slices_of(gui)
    assert gui.tables.tab(0, "text") == "Slices (2)" and gui.tables.tab(1, "text") == "Left out (3)"
    assert [row[:4] for row in rows_of(gui.slice_table)] == [
        (True, "060_C3_001.wav", "C3", "0:00.10"), (True, "064_E3_002.wav", "E3", "0:00.60")]
    assert [(row[1], row[-1]) for row in rows_of(gui.other_table)] == [
        ("C3", "ranked 2 of 2 takes of C3, and Takes per pitch keeps 1"),
        ("G3", "confidence 0.20 is below Min confidence (0.3)"),
        ("C4", "shorter than Min duration (150 ms)")]
    texts = [gui.map.canvas.itemcget(item, "text") for item in gui.map.canvas.find_all()
             if gui.map.canvas.type(item) == "text"]
    assert "2 slices" in texts
    assert "3 left out: 1 unsure, 1 too short, 1 lower-ranked" in texts
    assert gui.v_about.get().startswith("5 notes") and gui.v_about.get().endswith("44.1 kHz mono")
    assert gui.run_btn["text"] == "Export 2 slices" and not gui.preview_btn.winfo_ismapped()
    assert gui.v_destination.get() == f"Slices go to {tmp_path / 'clip_slices'}"

    # Every change of the settings shows at once...
    panel.vars["takes_per_pitch"].set("0")
    panel.vars["min_duration_s"].set("50")
    settle(gui)
    assert slices_of(gui) == [(60, 0.1), (60, 1.1), (64, 0.6), (72, 2.1)]
    assert gui.run_btn["text"] == "Export 4 slices"
    # ... except those that only matter to the sound,
    plan = gui.plan
    panel.vars["normalize_lufs"].set("-20")
    panel.vars["fade_out_ms"].set("20")
    settle(gui)
    assert gui.plan is plan
    # ... and a run does what the window said.
    gui.run()
    pump(gui, until=lambda: not gui.running)
    settle(gui)
    assert sorted(path.name for path in (tmp_path / "clip_slices").glob("*.wav")) == [
        take.filename for take in plan.slices]
    assert gui.v_destination.get() == f"Slices go to {tmp_path / 'clip_slices_2'}"


def test_live_preview_can_be_turned_off(live_gui):
    gui = live_gui
    gui.v_live.set(False)
    gui._switch_live()
    settle(gui)
    assert not gui.takes and gui.map.message.startswith("Live preview is off")
    assert gui.run_btn["text"] == "Export" and gui.preview_btn.winfo_ismapped()
    gui.panel.vars["takes_per_pitch"].set("0")
    settle(gui)
    assert gui.plan is None
    canvas = gui.map.canvas
    assert str(canvas["cursor"]) == "hand2"
    click(canvas, canvas.winfo_width() // 2, round(gui.map.bottom) - 20)  # on the message
    settle(gui)
    assert gui.v_live.get() and len(slices_of(gui)) == 3 and not str(canvas["cursor"])


def test_notes_added_and_left_out_by_hand(live_gui, tmp_path: Path):
    gui = live_gui
    canvas, slices, others = gui.map.canvas, gui.slice_table, gui.other_table
    gui.v_play.set(False)
    assert gui.undo_btn.instate(["disabled"]) and gui.toggle_btn.instate(["disabled"])

    click(canvas, **at(gui, (67, 1.6)), times=2)  # in the picture
    settle(gui)
    assert slices_of(gui) == [(60, 0.1), (64, 0.6), (67, 1.6)] and gui.selected == (67, 1.6)
    assert gui.v_details.get().splitlines()[0].endswith("the only take of G3, added by you")
    assert gui.toggle_btn["text"] == "Leave out" and gui.undo_btn.instate(["!disabled"])
    # It stays where it was, ticked. So does one that's left out, in the list of slices.
    assert [(row[0], row[1], row[-1]) for row in rows_of(others)][1] == (True, "G3", "added by you")
    gui.root.focus_force()
    row = slices.tree.get_children()[1]
    click(slices.tree, 10, slices.tree.bbox(row)[1] + 5)  # its tick box
    settle(gui)
    assert slices_of(gui) == [(60, 0.1), (67, 1.6)]
    assert [row[:3] for row in rows_of(slices)] == [
        (True, "060_C3_001.wav", "C3"), (False, "left out by you", "E3"),
        (True, "067_G3_002.wav", "G3")]
    assert gui.tables.tab(0, "text") == "Slices (2)" and gui.tables.tab(1, "text") == "Left out (3)"

    # When the best take is left out, the next best takes its place.
    gui.select(gui.takes[60, 0.1])
    gui.toggle_btn.invoke()
    settle(gui)
    assert slices_of(gui) == [(60, 1.1), (67, 1.6)] and gui.toggle_btn["text"] == "Add"
    # Changing back leaves no trace, unless it takes a choice of its own by now.
    picks = gui.picks[tmp_path / "clip.wav"]
    gui.toggle_btn.invoke()
    settle(gui)
    assert slices_of(gui) == [(60, 0.1), (67, 1.6)] and (60, 0.1) not in picks
    gui.panel.vars["min_confidence"].set("0.1")
    settle(gui)
    gui.toggle(gui.takes[67, 1.6])  # was added, but now the settings would do that too
    settle(gui)
    assert slices_of(gui) == [(60, 0.1)] and picks == {(64, 0.6): False, (67, 1.6): False}
    # Twice in a row is the same as not at all, however fast that is.
    click(canvas, **at(gui, (72, 2.1)), times=4)
    settle(gui)
    assert slices_of(gui) == [(60, 0.1)] and gui.selected == (72, 2.1) and (72, 2.1) not in picks
    row = others.tree.selection()[0]
    column = others.tree.bbox(row, "start")
    click(others.tree, column[0] + 5, column[1] + 5, times=4)
    settle(gui)
    assert slices_of(gui) == [(60, 0.1)] and gui.selected == (72, 2.1) and (72, 2.1) not in picks

    # Three times is the same as once, also for a note that was changed before.
    for number, source in itertools.product((1, 2, 3, 4), ((60, 0.1), (67, 1.6), (72, 2.1))):
        before = source in slices_of(gui)
        for _ in range(number):
            gui.toggle(gui.takes[source])  # before the picture has caught up
        settle(gui)
        assert (source in slices_of(gui)) == (before != bool(number % 2)), (number, source)
    gui.toggle(gui.takes[60, 1.1])
    gui.undo_btn.invoke()  # right after it
    settle(gui)
    assert not gui.picks and slices_of(gui) == [(60, 0.1), (64, 0.6), (67, 1.6)]
    for source in ((64, 0.6), (67, 1.6)):
        gui.toggle(gui.takes[source])
    settle(gui)

    gui.run()
    pump(gui, until=lambda: not gui.running)
    assert [path.name for path in (tmp_path / "clip_slices").glob("*.wav")] == ["060_C3_001.wav"]
    gui.undo_btn.invoke()
    settle(gui)
    assert slices_of(gui) == [(60, 0.1), (64, 0.6), (67, 1.6)] and not gui.picks


def test_note_names_change_everywhere(live_gui):
    gui = live_gui
    panel = gui.panel
    panel.vars["min_note"].set("C3")
    panel.vars["max_note"].set("72")
    settle(gui)
    tab, ableton = panel.controls["note_naming"]
    standard = tab.winfo_children()[1]
    for button, low in ((standard, "C4"), (standard, "C4"), (ableton, "C3"), (ableton, "C3")):
        button.invoke()  # a second click on the same one changes nothing
        settle(gui)
        assert (panel.vars["min_note"].get(), panel.vars["max_note"].get()) == (low, "72")
        assert panel.settings().min_note == 60
        assert rows_of(gui.slice_table)[0][2] == low
    # A preset brings its own names.
    panel.fill(Settings(min_note=60, note_naming="standard"))
    standard.invoke()
    assert panel.vars["min_note"].get() == "C4" and panel.settings().min_note == 60


def test_notes_that_are_filled_in(live_gui, monkeypatch):
    gui, moved = live_gui, []
    monkeypatch.setattr(processing, "rubberband_shift", lambda x, _sr, semitones, _log: (
        moved.append(semitones), x)[1])
    gui.panel.vars["fill_missing"].set(True)
    settle(gui)
    # Between C3 and E3, which are the slices
    assert [take.key for take in gui.plan.slices] == [
        (60, 0.1), (60, 0.1, 61), (60, 0.1, 62), (64, 0.6, 63), (64, 0.6)]
    assert gui.tables.tab(0, "text") == "Slices (5)"
    assert gui.run_btn.cget("text") == "Export 5 slices"
    assert gui.v_about.get().startswith("5 notes")  # that were found
    tree = gui.slice_table.tree
    assert [tree.set(row, "rank") for row in tree.get_children()] == [
        "1 of 2", "from C3", "from C3", "from E3", "1 of 1"]
    assert {take.key for take in gui.map.drawn} == set(FOUND)  # the picture is about the recording

    # They can be heard, but not left out one by one.
    copy = gui.takes[60, 0.1, 61]
    gui.select(copy)
    pump(gui, until=lambda: gui.sounds.playing)
    assert moved == [1] and gui.toggle_btn.instate(["disabled"])
    assert "filled in with C3" in gui.v_details.get()
    gui.toggle(copy)
    settle(gui)
    assert gui.takes[60, 0.1, 61] and not gui.picks.get(gui.shown)

    gui.switch_view("up")
    gui.root.update()
    settle(gui)
    assert [take.pitch for take in gui.track.takes] == [60, 61, 62, 63, 64]
    assert len(gui.map.drawn) == 5

    # When a note is left out, it's filled in from others.
    gui.toggle(gui.takes[60, 0.1])
    settle(gui)
    gui.toggle(gui.takes[60, 1.1])
    settle(gui)
    assert slices_of(gui) == [(64, 0.6)]
    gui.panel.vars["fill_range"].set("octaves")
    settle(gui)
    assert [take.pitch for take in gui.plan.slices] == [*range(60, 73)]
    gui.panel.vars["fill_low"].set("D3")
    gui.panel.vars["fill_high"].set("F3")
    settle(gui)
    assert [take.pitch for take in gui.plan.slices] == [62, 63, 64, 65]
    gui.panel.vars["fill_high"].set("C3")
    assert gui.panel.read()[1] == {"fill_low": "Fill from must be <= Fill to"}
