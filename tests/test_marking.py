"""Marking parts of a recording in the picture, to ignore or to keep."""

from pathlib import Path

import pytest

from helpers import at, click, pump, rows_of, settle, slices_of
from pitch_splitter.sections import Section


def drag(gui, start, end, let_go=True):
    """Drag over the waveform, from one time to another."""
    picture, canvas = gui.map, gui.map.canvas
    x, to = (round(picture.x_of(seconds)) for seconds in (start, end))
    y = picture.ruler + 10
    canvas.event_generate("<Button-1>", x=x, y=y)
    canvas.event_generate("<B1-Motion>", x=(x + to) // 2, y=y)
    canvas.event_generate("<B1-Motion>", x=to, y=y)
    if let_go:
        canvas.event_generate("<ButtonRelease-1>", x=to, y=y)
    gui.root.update()


def sections(gui):
    return [(section.start, section.end, section.on)
            for section in gui.sections.get(gui.shown, ())]


def about(*wanted):
    """The same sections, give or take the time that a pixel stands for."""
    return [(pytest.approx(start, abs=0.01), pytest.approx(end, abs=0.01), on)
            for start, end, on in wanted]


def fits(gui, *buttons):
    """Whether these are the buttons for what's selected."""
    return [button for button in (gui.toggle_btn, gui.why_btn, gui.ignore_btn, gui.keep_btn,
                                  gui.switch_btn, gui.remove_btn)
            if button.winfo_manager()] == list(buttons)


def test_ignoring_a_part_and_changing_it(live_gui):
    gui = live_gui
    gui.v_play.set(False)
    left = gui.map.left, gui.map.right
    before = slices_of(gui)
    assert before == [(60, 0.1), (64, 0.6)] and fits(gui, gui.toggle_btn, gui.why_btn)

    drag(gui, 0.55, 0.05)  # backwards is fine
    assert (gui.map.left, gui.map.right) == left  # it didn't move the picture
    assert fits(gui, gui.ignore_btn, gui.keep_btn) and "Marked: 0:00.0" in gui.v_details.get()
    settle(gui)
    assert slices_of(gui) == before and not sections(gui)  # nothing has changed yet
    gui.ignore_btn.invoke()
    assert fits(gui, gui.switch_btn, gui.remove_btn) and "Ignored: 0:00.0" in gui.v_details.get()
    settle(gui)
    assert sections(gui) == about((0.05, 0.55, True))
    assert slices_of(gui) == [(60, 1.1), (64, 0.6)]  # the next best take
    assert gui.takes[60, 0.1].left_out == "ignored"
    assert any("ignored section" in row[-1] for row in rows_of(gui.other_table))
    texts = [gui.map.canvas.itemcget(item, "text") for item in gui.map.canvas.find_all()
             if gui.map.canvas.type(item) == "text"]
    assert "ignored" in texts and "1 ignored" in texts

    gui.switch_btn.invoke()
    settle(gui)
    assert slices_of(gui) == before and gui.switch_btn["text"] == "Switch on"
    assert "Switched off" in gui.v_details.get()
    gui.switch_btn.invoke()
    settle(gui)
    assert slices_of(gui) != before and gui.switch_btn["text"] == "Switch off"

    # Its edges can be dragged, also when it isn't selected.
    gui.select(None)
    drag(gui, gui.sections[gui.shown][0].end, 1.3, let_go=False)
    assert gui.map.shown_sections[0].end == pytest.approx(1.3, abs=0.01)
    assert sections(gui) == about((0.05, 0.55, True))  # until the mouse lets go
    gui.map.canvas.event_generate("<ButtonRelease-1>", x=round(gui.map.x_of(1.3)), y=30)
    settle(gui)
    assert sections(gui) == about((0.05, 1.3, True)) and slices_of(gui) == []
    gui.remove_btn.invoke()
    settle(gui)
    assert not sections(gui) and slices_of(gui) == before
    assert fits(gui, gui.toggle_btn, gui.why_btn)


def test_trimming(live_gui, tmp_path: Path):
    gui = live_gui
    drag(gui, 0.5, 1.05)
    gui.keep_btn.invoke()
    settle(gui)
    assert sections(gui) == about((0, 0.5, True), (1.05, 3, True))
    assert slices_of(gui) == [(64, 0.6)] and gui.run_btn["text"] == "Export 1 slice"
    original = (tmp_path / "clip.wav").read_bytes()
    gui.run()
    pump(gui, until=lambda: not gui.running)
    assert [path.name for path in (tmp_path / "clip_slices").glob("*.wav")] == ["064_E3_001.wav"]
    assert (tmp_path / "clip.wav").read_bytes() == original
    # The recording's own ends are no edges to drag, so a new part can be marked from there.
    drag(gui, 0, 0.4)
    assert gui.marked.start == 0 and gui.marked not in gui.sections[gui.shown]


def test_undo_and_redo(live_gui):
    gui = live_gui
    canvas = gui.map.canvas
    gui.v_play.set(False)
    states = [([(60, 0.1), (64, 0.6)], [])]

    def note():
        settle(gui)
        states.append((slices_of(gui), sections(gui)))

    gui.toggle(gui.takes[67, 1.6])
    note()
    drag(gui, 0.5, 1.05)
    gui.ignore_marked()
    note()
    gui.toggle(gui.takes[60, 0.1])
    note()
    gui.undo_btn.invoke()  # takes back everything
    note()
    assert states[-1] == states[0] and gui.undo_btn.instate(["disabled"])
    assert len({str(state) for state in states}) == 4

    canvas.focus_force()
    gui.root.update()
    for state in states[-2::-1]:
        canvas.event_generate("<Control-z>")
        settle(gui)
        assert (slices_of(gui), sections(gui)) == state
    canvas.event_generate("<Control-z>")  # there's nothing left to undo
    settle(gui)
    for state in states[1:]:
        canvas.event_generate("<Control-Z>")
        settle(gui)
        assert (slices_of(gui), sections(gui)) == state
    canvas.event_generate("<Control-z>")
    settle(gui)
    gui.toggle(gui.takes[67, 1.6])
    settle(gui)
    now = slices_of(gui)
    gui.redo()  # is over once something else has changed
    settle(gui)
    assert slices_of(gui) == now

    # While someone types, it's not about the notes.
    field = gui.panel.controls["min_confidence"][1].field
    field.focus_force()
    gui.root.update()
    field.event_generate("<Control-z>")
    settle(gui)
    assert slices_of(gui) == now


def test_notes_in_an_ignored_section(live_gui):
    gui = live_gui
    gui.v_play.set(False)
    drag(gui, 0.5, 1.05)
    gui.ignore_marked()
    settle(gui)
    click(gui.map.canvas, **at(gui, (64, 0.6)))
    assert gui.selected == (64, 0.6) and not gui.marked
    assert gui.toggle_btn.instate(["disabled"]) and "ignored section" in gui.v_details.get()
    gui.toggle(gui.takes[64, 0.6])
    settle(gui)
    assert not gui.picks and (64, 0.6) not in slices_of(gui)
    gui.switch_view("up")
    gui.select(gui.takes[64, 0.6])
    gui.why_btn.invoke()  # goes to the section
    settle(gui)
    assert gui.marked == gui.sections[gui.shown][0] and gui.view == "all"
    assert fits(gui, gui.switch_btn, gui.remove_btn)


def test_keys_for_a_marked_part(live_gui):
    gui = live_gui
    canvas = gui.map.canvas
    drag(gui, 0.5, 1.05)
    canvas.focus_force()
    gui.root.update()
    canvas.event_generate("<Escape>")
    assert not gui.marked and not sections(gui)
    drag(gui, 0.5, 1.05)
    for key, wanted in (("Return", [True]), ("Return", [False]), ("Return", [True]),
                        ("Delete", [])):
        canvas.event_generate(f"<{key}>")
        settle(gui)
        assert [section[2] for section in sections(gui)] == wanted


def test_playing_a_marked_part(live_gui):
    gui = live_gui
    player = gui.sounds.player
    drag(gui, 0.5, 1.0)
    gui.play_btn.invoke()
    pump(gui, until=lambda: player.played)
    length = gui.marked.end - gui.marked.start
    assert len(player.played[0]) == pytest.approx(length * 44100, abs=2)
    assert gui.sounds.playing[1] == pytest.approx(gui.marked.end, abs=0.001)
    # A click plays from there, and selects the section that's there.
    gui.ignore_marked()
    y = gui.map.ruler + 10
    click(gui.map.canvas, round(gui.map.x_of(2.0)), y)
    assert gui.marked is None
    click(gui.map.canvas, round(gui.map.x_of(0.7)), y)
    pump(gui, until=lambda: len(player.played) > 1)
    assert gui.marked == gui.sections[gui.shown][0]


def test_sections_belong_to_a_file(live_gui, tmp_path: Path):
    gui = live_gui
    gui.sections[gui.shown] = (Section(0.0, 0.55),)
    (tmp_path / "second.wav").write_bytes((tmp_path / "clip.wav").read_bytes())
    gui._choose_inputs([str(tmp_path)])
    settle(gui)
    first = slices_of(gui)
    gui._show_file(tmp_path / "second.wav")
    settle(gui)
    assert not gui.map.sections and slices_of(gui) == [(60, 0.1), (64, 0.6)] != first
    gui.run()
    pump(gui, until=lambda: not gui.running)
    names = [sorted(path.name for path in (tmp_path / f"{stem}_slices").glob("*.wav"))
             for stem in ("clip", "second")]
    assert len(names[0]) == len(names[1]) == 2
    assert "Ignored:       0:00.00 to 0:00.55" in gui.log_box.get("1.0", "end")
    gui._show_file(tmp_path / "clip.wav")
    settle(gui)
    assert slices_of(gui) == first and len(gui.map.sections) == 1


def test_no_marking_among_slices_lined_up(live_gui):
    gui = live_gui
    gui.switch_view("up")
    gui.root.update()
    drag(gui, 0.2, 0.4)
    assert not gui.marked and fits(gui, gui.toggle_btn, gui.why_btn)
