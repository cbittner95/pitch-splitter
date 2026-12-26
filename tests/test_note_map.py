import math

import pytest

from helpers import at, click, settle, slices_of


def test_picture_answers_to_mouse_and_keyboard(live_gui):
    gui = live_gui
    picture, canvas = gui.map, gui.map.canvas
    gui.v_play.set(False)
    heard = []
    picture.listen = heard.append

    canvas.event_generate("<Motion>", **at(gui, (72, 2.1)))
    shown = canvas.itemcget(max(canvas.find_withtag("pointed"), key=lambda item:
                                canvas.type(item) == "text"), "text")
    assert shown.splitlines() == ["C4 at 0:02.10, 0.11 s long", "confidence 0.90, 0% overlapped",
                                  "No slice: shorter than Min duration (150 ms)"]
    canvas.event_generate("<Motion>", x=picture.keys + 5, y=picture.ruler + 5)
    assert not canvas.find_withtag("pointed")

    click(canvas, **at(gui, (64, 0.6)))
    assert gui.selected == (64, 0.6) and gui.slice_table.tree.selection() == ("64 0.6",)
    gui.root.update()
    assert picture.selected_take() is gui.takes[64, 0.6]
    click(canvas, **at(gui, (67, 1.6)))  # is in the other list
    assert gui.tables.index("current") == 1 and gui.other_table.tree.selection() == ("67 1.6",)
    assert not gui.slice_table.tree.selection()
    click(canvas, x=round(picture.x_of(1.5)), y=picture.ruler + 10)
    assert heard == [pytest.approx(1.5, abs=0.01)]
    click(canvas, x=round(picture.x_of(0.05)), y=round(picture.bottom) - 2)  # beside the notes
    assert gui.selected is None and len(heard) == 1

    canvas.focus_force()
    gui.root.update()
    chosen = []
    for key in ("Right", "Right", "Right", "Left", "Up", "Up", "Down"):
        canvas.event_generate(f"<{key}>")
        chosen.append(gui.selected)
    assert chosen == [(60, 0.1), (64, 0.6), (60, 1.1), (64, 0.6), (67, 1.6), (72, 2.1), (67, 1.6)]
    canvas.event_generate("<Return>")
    settle(gui)
    assert (67, 1.6) in slices_of(gui)
    canvas.event_generate("<Delete>")
    settle(gui)
    assert (67, 1.6) not in slices_of(gui)

    # The wheel zooms around the pointer, and dragging moves the picture.
    x = round(picture.x_of(2.0))
    for _ in range(4):
        canvas.event_generate("<Button-4>", x=x, y=200)
    span = picture.right - picture.left
    assert span == pytest.approx(3 * 0.85 ** 4) and picture.time_at(x) != 2.0
    gui.root.update()
    assert picture.x_of(2.0) == pytest.approx(x, abs=1)
    before, second = picture.left, picture.scale
    canvas.event_generate("<Button-1>", x=500, y=round(picture.bottom) - 2)
    canvas.event_generate("<B1-Motion>", x=600, y=200)
    canvas.event_generate("<ButtonRelease-1>", x=600, y=200)
    assert picture.left == pytest.approx(before - 100 / second)
    canvas.event_generate("<Button-5>", x=x, y=200, state=1)  # with Shift: sideways
    assert picture.right - picture.left == pytest.approx(span) and picture.left > before - 0.9
    gui.root.update()
    # A note that's selected elsewhere comes into view.
    picture.look_at(0, 0.5)
    gui.root.update()
    gui.select(gui.takes[67, 1.6])
    assert picture.left < 1.6 < picture.right and picture.right - picture.left == 0.5
    picture.zoom(math.inf)
    assert (picture.left, picture.right) == (0, 3)
    picture.zoom(1e-9)
    assert picture.right - picture.left == 0.25  # close enough
    for position in (-1, 99):
        picture.look_at(position, 1)
        assert 0 <= picture.left and picture.right <= 3
    picture._scroll("moveto", "0.5")
    assert picture.left == 1.5
    picture._scroll("scroll", "-1", "units")
    assert picture.left == pytest.approx(1.4)


def test_views_of_the_slices(live_gui):
    gui = live_gui
    picture, canvas = gui.map, gui.map.canvas
    gui.v_play.set(False)
    gui.panel.vars["takes_per_pitch"].set("0")
    settle(gui)

    def texts():
        return [canvas.itemcget(item, "text") for item in canvas.find_all()
                if canvas.type(item) == "text"]

    def choose(number):
        gui.view_box.current(number)
        gui.view_box.event_generate("<<ComboboxSelected>>")
        gui.root.update()

    def fills():
        return {canvas.itemcget(item, "fill") for item in canvas.find_all()
                if canvas.type(item) == "polygon"}

    colors = picture.colors
    assert gui.view_box.get() == "Whole recording" and fills() == {colors["rest"]}
    gui.select(gui.takes[64, 0.6])
    picture.look_at(0.5, 1)
    choose(1)
    assert gui.view_box.get() == "Mute all but slices"
    assert gui.selected is None  # so that Play plays what the picture shows
    assert (picture.left, picture.right) == (0.5, 1.5)  # the same moments are in the same places
    assert fills() == {colors["muted"], colors["slice"]} and len(picture.takes) == 5
    assert "2 left out: 1 unsure, 1 too short" in texts()

    choose(2)
    assert gui.view_box.get() == "Slices, low to high" and fills() == {colors["slice"]}
    assert picture.left == 0 and picture.right == picture.duration == pytest.approx(1.43, abs=0.01)
    assert [take.source for take in picture.drawn] == [(60, 0.1), (60, 1.1), (64, 0.6)]
    assert "3 slices" in texts() and "2 left out, which this view hides" in texts()
    lefts = [round(box[0]) for box in picture.boxes]
    assert lefts == sorted(lefts) and lefts[0] == picture.keys
    choose(3)
    assert [take.source for take in picture.drawn] == [(64, 0.6), (60, 0.1), (60, 1.1)]

    # The keys go from one to the next, as they are in the picture.
    canvas.focus_force()
    gui.root.update()
    chosen = []
    for key in ("Right", "Right", "Right", "Right", "Up", "Down", "Left"):
        canvas.event_generate(f"<{key}>")
        chosen.append(gui.selected)
    assert chosen == [(64, 0.6), (60, 0.1), (60, 1.1), (60, 1.1), (64, 0.6), (60, 0.1), (64, 0.6)]

    # Leaving one out takes it away, and Add brings it back.
    click(canvas, **at(gui, (60, 0.1)), times=2)
    settle(gui)
    assert [take.source for take in picture.drawn] == [(64, 0.6), (60, 1.1)]
    assert picture.right == picture.duration == pytest.approx(0.92, abs=0.01)  # still all of it
    assert gui.selected == (60, 0.1) and gui.toggle_btn["text"] == "Add"
    gui.toggle_btn.invoke()
    settle(gui)
    assert len(picture.drawn) == 3 and picture.selected_take() is gui.takes[60, 0.1]

    gui.panel.vars["min_confidence"].set("1")
    gui.select(None)
    settle(gui)
    assert picture.message.startswith("None of the notes is a slice")
    assert gui.play_btn.instate(["disabled"])
    gui.play_or_stop()
    assert not gui.sounds.busy
    click(canvas, canvas.winfo_width() // 2, canvas.winfo_height() // 2)
    gui.root.update()
    assert gui.view_box.get() == "Whole recording" and len(picture.drawn) == 5
    assert gui.play_btn.instate(["!disabled"])


def test_a_view_needs_the_live_preview(live_gui):
    gui = live_gui
    gui.switch_view("up")
    settle(gui)
    assert gui.map.duration < 1 and gui.view_box.instate(["!disabled"])
    gui.live_box.invoke()
    settle(gui)
    assert gui.map.duration == 3 and gui.view_box.instate(["disabled"])
    assert gui.map.message.startswith("Live preview is off")
    gui.live_box.invoke()
    settle(gui)
    assert gui.map.duration < 1 and gui.view_box.get() == "Slices, low to high"
