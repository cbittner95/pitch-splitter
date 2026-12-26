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
