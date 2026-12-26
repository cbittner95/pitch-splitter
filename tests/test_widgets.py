import pytest

from helpers import click, rows_of, settle, slices_of
from pitch_splitter.gui.widgets import SliderRow
from pitch_splitter.settings import Settings, is_off


def test_sliders(live_gui):
    gui = live_gui
    panel = gui.panel
    row = panel.controls["min_confidence"][1]
    row.slider.set(0.5)
    assert panel.vars["min_confidence"].get() == "0.5" and row.field.get() == "0.5"
    panel.vars["min_confidence"].set("0.75")  # typing moves the slider
    assert row.position.get() == 0.75
    row.slider.set(0.123)
    assert panel.vars["min_confidence"].get() == "0.12"
    gui.root.update()
    row._reset(None)
    assert panel.vars["min_confidence"].get() == "0.3"
    row._nudge("<<Increment>>", None)
    assert panel.vars["min_confidence"].get() == "0.35"

    # Nothing happens to one that's switched off.
    row = panel.controls["comp_ratio"][1]
    panel.notebook.select(2)
    gui.root.update()
    panel.vars["compress"].set(False)
    click(row.slider, row.slider.winfo_width() // 2, 8)
    assert panel.vars["comp_ratio"].get() == "2"
    panel.vars["compress"].set(True)
    click(row.slider, row.slider.winfo_width() - 2, 8)
    assert panel.vars["comp_ratio"].get() == "20"
    panel.vars["compress"].set(False)
    row._reset(None)
    assert panel.vars["comp_ratio"].get() == "20"
    panel.vars["compress"].set(True)
    row._reset(None)
    assert panel.vars["comp_ratio"].get() == "2"

    # All of them reach both ends, stay within what's allowed, and go back to their defaults.
    for step in panel.parts:
        panel.switch(step).set(True)
    for name, (_tab, row) in panel.controls.items():
        if isinstance(row, SliderRow):
            for position in (0, 0.37, 1):
                row.slider.state(["!disabled"])
                row.slider.set(position)
                settings, problems = panel.read()
                assert not problems.get(name), name
                assert row.position.get() == pytest.approx(position, abs=0.08)
            assert row.show(row.high) == row.var.get()
            row._reset(None)
    for step in panel.parts:
        panel.switch(step).set(not is_off(getattr(Settings(), step)))
    assert panel.settings() == Settings()

    # Settings that can be off have a tick box, which remembers the value.
    row = panel.controls["min_note"][1]
    settle(gui)
    assert not row.ticked.get() and row.slider.instate(["disabled"]) and row.note["text"] == "any"
    row.label.invoke()
    assert panel.vars["min_note"].get() == "C3"  # the lowest slice's note, so nothing changes yet
    row.slider.set(row.position.get() + 4 / 87)
    assert panel.vars["min_note"].get() == "E3"
    settle(gui)
    assert slices_of(gui) == [(64, 0.6)]
    row.label.invoke()
    assert panel.vars["min_note"].get() == "" and panel.settings().min_note is None
    row.label.invoke()
    assert panel.vars["min_note"].get() == "E3"
    # The noise gate starts out above the noise of this recording.
    panel.controls["gate_threshold_db"][1].label.invoke()
    noise = gui.recording.quietest_db
    assert float(panel.vars["gate_threshold_db"].get()) == pytest.approx(noise + 10, abs=1)


def test_lists_can_be_sorted(live_gui):
    gui = live_gui
    tree = gui.other_table.tree
    gui.select(gui.takes[72, 2.1])
    gui.v_play.set(False)

    def order(column):
        tree.tk.call(tree.heading(column, "command"))
        return [gui.other_table.takes[row].source for row in tree.get_children()]

    assert order("confidence") == [(67, 1.6), (60, 1.1), (72, 2.1)]
    assert order("confidence") == [(72, 2.1), (60, 1.1), (67, 1.6)]
    assert tree.heading("confidence", "text") == "Confidence ↓"
    gui.panel.vars["min_duration_s"].set("50")  # and stay like that
    settle(gui)
    assert [row[1] for row in rows_of(gui.other_table)] == ["C3", "G3"]
    tree.selection_set("60 1.1")
    gui.root.update()
    assert gui.selected == (60, 1.1)

    # The arrow keys go on from the same place after a change by keyboard.
    tree.focus_force()
    gui.root.update()
    tree.event_generate("<Return>")
    settle(gui)
    assert (60, 1.1) in slices_of(gui)
    tree.event_generate("<Down>")
    gui.root.update()
    assert gui.selected == (67, 1.6)
