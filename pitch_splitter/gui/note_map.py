"""The picture of a recording and its notes."""

import math
from collections import Counter

import numpy as np

from ..config import NOTE_NAMING
from ..notes import NOTE_NAMES, midi_to_note_name
from ..sections import Section, clock
from ..settings import OPTIONS
from ..takes import Take
from .style import DARK, LIGHT
from .texts import count_of, describe_take
from .track import Track


class NoteMap:
    """A picture of a Track: its waveform, and below that every note in it, by time and
    pitch. Notes that become slices are blue, the others gray, and those that the user left
    out are hollow. If some of the track is muted, the waveform is blue where it isn't.
    Sections that are ignored are pale.

    It shows the seconds from `left` to `right`. Its callbacks are select(take) for a click
    on a note (or beside them: None), toggle(take) for a double click, listen(seconds) for
    a click on the waveform, mark(section) after dragging over it, and move(section, new)
    after dragging one of a section's edges."""
    TICKS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600)
    REACH = 5  # how many pixels from an edge it can still be grabbed

    def __init__(self, parent, select, toggle, listen, mark, move):
        import tkinter as tk
        from tkinter import font, ttk
        self.select, self.toggle, self.listen = select, toggle, listen
        self.mark, self.move = mark, move
        self.frame = ttk.Frame(parent)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self.frame, width=400, height=170, highlightthickness=1,
                                takefocus=True)
        self.canvas.grid(sticky="nsew")
        self.scrollbar = ttk.Scrollbar(self.frame, orient="horizontal", command=self._scroll)
        self.scrollbar.grid(sticky="ew")
        # The sizes of what's around the notes: ruler, waveform, keyboard and legend
        small = font.nametofont("TkSmallCaptionFont", parent)
        line = small.metrics("linespace")
        self.ruler, self.wave, self.legend = line + 4, 4 * line, line + 10
        self.keys = small.measure("C#-2") + 14
        self.on_a_mac = self.canvas.tk.call("tk", "windowingsystem") == "aqua"
        self.notch = 1 if self.on_a_mac and tk.TkVersion < 8.7 else 120  # of the mouse wheel
        self.redrawing = None  # the redraw that is due, if any
        self.grabbed = None    # where the picture was grabbed to move it
        self.dragged: tuple[Section | None, float, float] | None = None  # see _press()
        self.new: Section | None = None     # what that part is by now
        self.sections: tuple[Section, ...] = ()
        self.marked: Section | None = None  # one of those, or a part that may become one
        self.playhead: float | None = None
        # What draw() has drawn: how big the picture is, where the notes end, the takes and
        # their boxes, and the take that the pointer is at
        self.width, self.bottom = 600, 0.0
        self.drawn: list[Take] = []
        self.boxes = np.zeros((0, 4))
        self.pointed: Take | None = None
        self.track = Track(None, [])
        self.left, self.right = 0.0, 0.0
        self.naming = NOTE_NAMING
        self.selected: tuple[int, float] | None = None  # a take's source
        self.message, self.progress, self.action = "", None, None
        self.redraw()
        for event, action in (
                ("<Configure>", lambda _event: self.redraw()),
                ("<<LightAqua>>", lambda _event: self.redraw()),  # when a Mac's colors change
                ("<<DarkAqua>>", lambda _event: self.redraw()), ("<Motion>", self._point),
                ("<Leave>", lambda _event: self._point_at(None)), ("<Button-1>", self._press),
                ("<B1-Motion>", self._drag), ("<ButtonRelease-1>", self._release),
                ("<Double-Button-1>", self._double_click), ("<Triple-Button-1>", self._press),
                ("<Quadruple-Button-1>", self._double_click), ("<MouseWheel>", self._wheel),
                ("<Button-4>", self._wheel), ("<Button-5>", self._wheel),
                ("<Left>", lambda _event: self._step(later=-1)),
                ("<Right>", lambda _event: self._step(later=1)),
                ("<Down>", lambda _event: self._step(higher=-1)),
                ("<Up>", lambda _event: self._step(higher=1))):
            self.canvas.bind(event, action)

    # -- what it shows
    @property
    def takes(self) -> list[Take]:
        return self.track.takes

    @property
    def duration(self) -> float:
        return self.track.duration

    def show(self, track: Track, naming: str, selected) -> None:
        """Show a track: all of it, or the same part as before if it's still about the same."""
        before, whole = self.track, (self.left, self.right) == (0.0, self.duration)
        self.track, self.naming, self.selected = track, naming, selected
        if whole or track.recording is not before.recording or (
                track.view != before.view and (track.lined_up or before.lined_up)):
            self.left, self.right = 0.0, self.duration
            self.redraw()
        else:
            self.look_at(self.left, self.right - self.left)

    @property
    def shown_sections(self) -> tuple[Section, ...]:
        """The sections as they'd be if the edge that's being dragged stayed where it is."""
        return tuple(self.new if self.new and section == self.dragged[0] else section
                     for section in self.sections)

    def show_sections(self, sections: tuple[Section, ...], marked: Section | None) -> None:
        if (sections, marked) != (self.sections, self.marked):
            self.sections, self.marked = sections, marked
            self.redraw()

    def say(self, message: str, progress: float | None = None, action=None) -> None:
        """Show a message while there are no notes, and how far finding them is. `action` is
        what a click on it does, if anything."""
        self.message, self.progress, self.action = message, progress, action
        self.redraw()

    def highlight(self, key: tuple | None) -> None:
        """Mark a take as selected, and move there if it's out of sight."""
        self.selected = key
        take = self.selected_take()
        if take:
            start, _y, end, _y = self._sides_of(take, 0, 0)
            if end < self.keys or start > self.width:
                span = self.right - self.left
                self.look_at(self.track.start_of(take) - span / 4, span)
        self.redraw()

    def selected_take(self) -> Take | None:
        return next((take for take in self.takes if take.key == self.selected), None)

    def look_at(self, left: float, span: float) -> None:
        span = min(self.duration, max(0.25, span))
        self.left = min(max(0.0, left), self.duration - span)
        self.right = self.left + span
        self.redraw()

    def zoom(self, factor: float, around: float | None = None) -> None:
        """Show `factor` times as much time, without moving the moment `around`."""
        span = self.right - self.left
        if span > 0:
            around = (self.left + self.right) / 2 if around is None else around
            wanted = min(self.duration, max(0.25, span * factor))
            self.look_at(around - (around - self.left) * wanted / span, wanted)

    def move_playhead(self, seconds: float | None) -> None:
        """Show where the sound is. Follow it when it leaves the picture."""
        before, self.playhead = self.playhead, seconds
        self.canvas.delete("playhead")
        if seconds is not None and self.left <= seconds <= self.right:
            x = self.x_of(seconds)
            self.canvas.create_line(x, self.ruler, x, self.bottom, width=2, tags="playhead",
                                    fill=self.colors["ink"])
        elif None not in (before, seconds) and self.left <= before <= self.right < seconds:
            self.look_at(seconds, self.right - self.left)

    # -- drawing
    @property
    def colors(self) -> dict[str, str]:
        from tkinter import ttk
        background = ttk.Style(self.canvas).lookup("TFrame", "background") or "white"
        return DARK if sum(self.canvas.winfo_rgb(background)) < 3 * 0x8000 else LIGHT

    @property
    def scale(self) -> float:
        """How many pixels a second takes."""
        return max(1, self.width - self.keys) / max(1e-9, self.right - self.left)

    def x_of(self, seconds: float) -> float:
        return self.keys + (seconds - self.left) * self.scale

    def time_at(self, x: float) -> float:
        return self.left + (x - self.keys) / self.scale

    def redraw(self) -> None:
        """Draw it anew as soon as everything else is done."""
        if not self.redrawing:
            self.redrawing = self.canvas.after_idle(self.draw)

    def draw(self) -> None:
        self.redrawing = None
        canvas, colors = self.canvas, self.colors
        self.width = width = canvas.winfo_width()
        height = canvas.winfo_height()
        top, self.bottom = self.ruler + self.wave, height - self.legend
        self.pointed, self.drawn, self.boxes = None, [], np.zeros((0, 4))
        canvas.delete("all")
        canvas.configure(background=colors["surface"], highlightbackground=colors["axis"],
                         highlightcolor=colors["slice"],
                         cursor="sb_h_double_arrow" if self.dragged and self.dragged[0]
                         else "hand2" if self.action and not self.takes else "")
        if not self.duration:
            self.scrollbar.set(0, 1)
            canvas.create_text(width / 2, height / 2, text=self.message, fill=colors["dim"],
                               width=max(100, width - 60), justify="center")
            return
        self.scrollbar.set(self.left / self.duration, self.right / self.duration)

        # The rows: from just below the lowest note to just above the highest, but at
        # least two octaves.
        pitches = [take.pitch for take in self.takes] or [60]
        low, high = min(pitches) - 2, max(pitches) + 2
        more = max(0, 24 - (high - low))
        low, high = low - more // 2, high + more - more // 2
        row = (self.bottom - top) / (high - low + 1)
        black_keys = [pitch for pitch in range(low, high + 1)
                      if NOTE_NAMES[pitch % 12].endswith("#")]
        for pitch in black_keys:
            y = top + (high - pitch) * row
            canvas.create_rectangle(self.keys, y, width, y + row, fill=colors["shade"], width=0)
        shown, marked = ((), None) if self.track.lined_up else (
            self.shown_sections, self.new or self.marked)
        for section in sorted((*shown, *([marked] if marked else [])),
                              key=lambda section: section is marked):  # that one on top
            if section.on or section is marked:
                canvas.create_rectangle(
                    self.x_of(section.start), self.ruler, self.x_of(section.end), self.bottom,
                    fill=colors["glow" if section is marked else "ignored"], width=0)
        selected = self.selected_take()
        if selected:
            canvas.create_rectangle(*self._sides_of(selected, self.ruler, self.bottom),
                                    fill=colors["glow"], width=0)
        self._draw_times(colors)
        self._draw_waveform(colors)
        for section in shown:
            self._draw_edges(section, colors["dim"], (2, 3))
        if marked:
            self._draw_edges(marked, colors["ink"])

        thickness = min(14.0, max(3.0, row * 0.8))
        boxes = []
        for take in sorted(self.takes, key=lambda take: not take.left_out):  # slices on top
            y = top + (high - take.pitch + 0.5) * row - thickness / 2
            start, _y, end, _y = self._sides_of(take, y, y)
            if end < self.keys or start > width:
                continue
            box = max(self.keys, start), y, max(start + 3, end - 2), y + thickness
            if take.left_out == "picks":
                canvas.create_rectangle(box, outline=colors["slice"], fill=colors["surface"])
            else:
                canvas.create_rectangle(box, width=0, fill=colors[
                    "muted" if take.left_out == "ignored" else
                    "rest" if take.left_out else "filled" if take.shift else "slice"])
            self.drawn.append(take)
            boxes.append(box)
        self.boxes = np.array(boxes).reshape(-1, 4)
        for take, box in zip(self.drawn, boxes):
            if take is selected:
                self._draw_ring(box, 2)

        # The keyboard covers what sticks out of the picture on the left.
        canvas.create_rectangle(0, 0, self.keys, height, fill=colors["surface"], width=0)
        for pitch in black_keys:
            y = top + (high - pitch) * row
            canvas.create_rectangle(self.keys - 9, y, self.keys, y + row, fill=colors["axis"],
                                    width=0)
        canvas.create_line(self.keys, self.ruler, self.keys, self.bottom, fill=colors["axis"])
        for pitch in range(math.ceil(low / 12) * 12, high + 1, 12):
            canvas.create_text(self.keys - 12, top + (high - pitch + 0.5) * row, anchor="e",
                               text=midi_to_note_name(pitch, self.naming), fill=colors["dim"],
                               font="TkSmallCaptionFont")
        if self.progress is not None:
            canvas.create_rectangle(
                self.keys, top - 1, self.keys + self.progress * (width - self.keys), top + 1,
                fill=colors["slice"], width=0)
        if self.takes:
            self._draw_legend(height - self.legend / 2, colors)
        else:
            canvas.create_text((self.keys + width) / 2, (top + self.bottom) / 2, justify="center",
                               text=self.message, fill=colors["dim"], width=max(100, width - 120))
        self.move_playhead(self.playhead)

    def _sides_of(self, take: Take, upper: float, lower: float) -> tuple[float, ...]:
        """The box that a take fills between two heights."""
        start = self.track.start_of(take)
        return (self.x_of(start), upper,
                self.x_of(start + (take.end_frame - take.start_frame) / self.track.sr), lower)

    def _draw_times(self, colors: dict) -> None:
        step = next((step for step in self.TICKS if step * self.scale >= 60), self.TICKS[-1])
        for number in range(math.ceil(self.left / step), int(self.right / step) + 1):
            x = self.x_of(number * step)
            self.canvas.create_line(x, self.ruler, x, self.bottom, fill=colors["grid"])
            if x < self.width - 30:
                self.canvas.create_text(x + 3, self.ruler / 2, anchor="w", fill=colors["dim"],
                                        text=clock(number * step, 0 if step >= 1 else 1),
                                        font="TkSmallCaptionFont")

    def _draw_waveform(self, colors: dict) -> None:
        if self.track.view == "all":
            if any(section.on for section in self.shown_sections):
                self._draw_peaks(self.track.peaks, colors["muted"])
            self._draw_peaks(self.track.peaks, colors["rest"], but_ignored=True)
            return
        if not self.track.lined_up:
            self._draw_peaks(self.track.recording.peaks, colors["muted"])
        self._draw_peaks(self.track.peaks, colors["slice"])

    def _draw_edges(self, section: Section, color: str, dash=()) -> None:
        """Where a section starts and ends, and what it is if there's room to say so."""
        start, end = self.x_of(section.start), self.x_of(section.end)
        for x in (start, end):
            if self.keys <= x <= self.width:
                self.canvas.create_line(x, self.ruler, x, self.bottom, fill=color, dash=dash)
        left, text = max(self.keys, start), "" if section not in self.shown_sections else (
            "ignored" if section.on else "switched off")
        label = self.canvas.create_text(left + 4, self.bottom - 1, anchor="sw", text=text,
                                        fill=color, font="TkSmallCaptionFont")
        if self.canvas.bbox(label)[2] > min(end, self.width) - 2:
            self.canvas.delete(label)

    def _draw_peaks(self, peaks: np.ndarray, color: str, but_ignored: bool = False) -> None:
        loudest, peak_s = self.track.recording.peaks.max(), self.track.recording.peak_s
        first = int(self.left / peak_s)
        shown = peaks[first:math.ceil(self.right / peak_s)]
        if but_ignored and self.shown_sections:
            shown = shown.copy()
            for section in self.shown_sections:
                if section.on:
                    shown[max(0, round(section.start / peak_s) - first):
                          max(0, round(section.end / peak_s) - first)] = 0
        columns = min(self.width - self.keys, shown.size)
        if columns < 2:
            return
        levels = np.maximum.reduceat(shown, np.arange(columns) * shown.size // columns)
        reach = 0.5 + levels / max(1e-9, float(loudest)) * (self.wave / 2 - 5)
        x, middle = np.linspace(self.keys, self.width, columns), self.ruler + self.wave / 2
        above, below = np.stack([x, middle - reach], axis=1), np.stack([x, middle + reach], axis=1)
        self.canvas.create_polygon(np.concatenate([above, below[::-1]]).ravel().tolist(),
                                   fill=color, outline="")

    def _draw_legend(self, y: float, colors: dict) -> None:
        """How many notes become slices, and why the others don't."""
        reasons = Counter(take.left_out for take in self.takes if take.left_out)
        by_hand, ignored = reasons.pop("picks", 0), reasons.pop("ignored", 0)
        rest = sum(reasons.values())
        filled = self.track.filled if self.track.lined_up else 0
        entries = [("slice", "slice", count_of(
            len(self.takes) - filled - by_hand - ignored - rest, "slice"))]
        if filled:
            entries.append(("filled", "filled", f"{filled} filled in"))
        if by_hand:
            entries.append(("surface", "slice", f"{by_hand} left out by you"))
        if rest:
            entries.append(("rest", "rest", f"{rest} left out: " + ", ".join(
                f"{number} {OPTIONS[name].leaves_out}" for name, number in reasons.most_common())))
        if ignored:
            entries.append(("muted", "muted", f"{ignored} ignored"))
        x = self.keys
        if self.track.hidden:
            entries.append(("", "", f"{self.track.hidden} left out, which this view hides"))
        if self.track.filled > filled:
            entries.append(("", "", f"{self.track.filled} filled in: see Slices, low to high"))
        for fill, outline, text in entries:
            if fill:
                self.canvas.create_rectangle(x, y - 4, x + 8, y + 4, fill=colors[fill],
                                             outline=colors[outline])
                x += 13
            label = self.canvas.create_text(x, y, anchor="w", text=text, fill=colors["dim"],
                                            font="TkSmallCaptionFont")
            x = self.canvas.bbox(label)[2] + 16

    def _draw_ring(self, box, thickness: int, tags: str = "") -> None:
        left, upper, right, lower = box
        self.canvas.create_rectangle(left - 2, upper - 2, right + 2, lower + 2, width=thickness,
                                     outline=self.colors["ink"], tags=tags)

    # -- the mouse and the keyboard
    def take_at(self, x: float, y: float) -> Take | None:
        """The take at or near this point. Slices come before notes that were left out."""
        gaps = np.maximum(self.boxes[:, :2] - (x, y), (x, y) - self.boxes[:, 2:])
        gaps = np.maximum(gaps, 0).sum(axis=1)
        near = np.flatnonzero(gaps <= 8)
        if not near.size:
            return None
        return self.drawn[min(near, key=lambda i: (
            gaps[i], bool(self.drawn[i].left_out), self.boxes[i, 2] - self.boxes[i, 0]))]

    def _on_waveform(self, event) -> bool:
        return bool(self.duration and event.y < self.ruler + self.wave and event.x >= self.keys)

    def _edge_at(self, x: float) -> tuple[Section, float, float] | None:
        """The section with an edge near here, when that edge is, and when its other one is."""
        found = []
        for section in {*self.sections, *([self.marked] if self.marked else [])}:
            for edge, other in ((section.start, section.end), (section.end, section.start)):
                away = abs(self.x_of(edge) - x)
                # The recording's own ends stay free, to mark a part from there.
                if away <= self.REACH and 0 < edge < self.duration:
                    found.append((away, section is not self.marked, other, edge, section))
        if not found or self.track.lined_up:
            return None
        *_order, other, edge, section = min(found, key=lambda each: each[:4])
        return section, edge, other

    def _point(self, event) -> None:
        if self._on_waveform(event):
            self._point_at(None)
            self.canvas.configure(
                cursor="sb_h_double_arrow" if self._edge_at(event.x) else "")
        else:
            self._point_at(self.take_at(event.x, event.y), event.x)
            if not self.pointed:
                self.canvas.configure(cursor="")

    def _point_at(self, take: Take | None, x: float = 0) -> None:
        """Show what there is to say about the take at the pointer, next to it."""
        if take is self.pointed:
            return
        self.pointed = take
        self.canvas.delete("pointed")
        self.canvas.configure(cursor="hand2" if take else "")
        if take is None:
            return
        box = next(box for other, box in zip(self.drawn, self.boxes) if other is take)
        self._draw_ring(box, 1, "pointed")
        label = self.canvas.create_text(
            0, 0, anchor="nw", text=describe_take(take, self.track.sr, "\n"), width=400,
            fill=self.colors["surface"], font="TkSmallCaptionFont", tags="pointed")
        _left, _upper, wide, tall = self.canvas.bbox(label)
        left = min(max(self.keys + 6, x - wide / 2), self.width - wide - 8)
        upper = box[3] + 12
        if upper + tall > self.canvas.winfo_height():
            upper = box[1] - tall - 12
        self.canvas.coords(label, left, upper)
        self.canvas.tag_raise(label, self.canvas.create_rectangle(
            left - 6, upper - 4, left + wide + 6, upper + tall + 4, fill=self.colors["ink"],
            width=0, tags="pointed"))

    def _press(self, event) -> None:
        """Grab an edge of a section, or the picture itself. In the waveform, that marks a
        part of it instead of moving it.

        What is `dragged` is one edge of a part: of which section (None if it's a new part),
        where its other edge is, and how far the pointer was from the edge."""
        self.canvas.focus_set()
        waveform = self._on_waveform(event)
        take = None if waveform else self.take_at(event.x, event.y)
        if take:
            self.select(take)
            return
        self.grabbed = event.x, self.left, False
        if waveform and not self.track.lined_up:
            edge = self._edge_at(event.x)
            self.dragged = ((edge[0], edge[2], self.x_of(edge[1]) - event.x) if edge
                            else (None, self._time_near(event.x), 0.0))

    def _time_near(self, x: float) -> float:
        """The time at a point of the picture, or the recording's start or end if that's near."""
        x = min(max(x, self.keys), self.width)
        return next((end for end in (0.0, self.duration)
                     if abs(self.x_of(end) - x) <= self.REACH), self.time_at(x))

    def _dragged_to(self, x: float) -> Section | None:
        section, other, off = self.dragged
        start, end = sorted((other, self._time_near(x + off)))
        return Section(start, end, section.on if section else True) if start < end else None

    def _drag(self, event) -> None:
        if self.grabbed:
            x, left, moved = self.grabbed
            if moved or abs(event.x - x) > 3:
                self.grabbed = x, left, True
                if self.dragged:
                    self.new = self._dragged_to(event.x)
                    self.redraw()
                    return
                self.look_at(left - (event.x - x) / self.scale, self.right - self.left)

    def _release(self, event) -> None:
        grabbed, self.grabbed = self.grabbed, None
        dragged, new, self.dragged, self.new = self.dragged, self.new, None, None
        if not grabbed:  # it was on a note
            return
        if new:
            self.redraw()
            if dragged[0] in self.sections:
                self.move(dragged[0], new)
            else:
                self.mark(new)
        elif grabbed[2]:  # it wasn't a click
            return
        elif self._on_waveform(event):
            if not self.track.lined_up:
                self.mark(self._section_at(self.time_at(event.x)))
            self.listen(self.time_at(event.x))
        elif self.action and not self.takes:
            self.action()
        else:
            self.select(None)

    def _section_at(self, seconds: float) -> Section | None:
        """The marked part if it's there, or else the shortest section that is."""
        there = [section for section in ((self.marked,) if self.marked else ()) + self.sections
                 if section.start <= seconds < section.end]
        return self.marked if self.marked in there else min(
            there, key=lambda section: section.end - section.start, default=None)

    def _double_click(self, event) -> None:
        if self._on_waveform(event):  # where it means nothing special
            self._press(event)
        elif take := self.take_at(event.x, event.y):
            self.toggle(take)

    def _wheel(self, event) -> None:
        """Zoom in or out at the pointer, or move sideways with Shift."""
        if not self.duration:
            return
        steps = {4: 1, 5: -1}.get(event.num) or event.delta / self.notch
        steps, span = max(-4.0, min(4.0, steps)), self.right - self.left
        if event.state & 1:
            self.look_at(self.left - steps * span / 12, span)
        else:
            self.zoom(0.85 ** steps, self.time_at(max(self.keys, event.x)))

    def _scroll(self, action: str, amount: str, what: str = "") -> None:
        """Do what the scrollbar asks for."""
        span = self.right - self.left
        if action == "moveto":
            self.look_at(float(amount) * self.duration, span)
        else:
            self.look_at(self.left + int(amount) * span * (0.9 if what == "pages" else 0.1), span)

    def _step(self, later: int = 0, higher: int = 0) -> None:
        """Select the note before or after the selected one, or the nearest of those that
        are higher or lower."""
        now = self.selected_take()
        if not self.takes:
            return
        start_of = self.track.start_of
        in_order = sorted(self.takes, key=lambda take: (start_of(take), take.pitch))
        if now is None:
            take = next((take for take in in_order if start_of(take) >= self.left), in_order[-1])
        elif later:
            place = next(i for i, take in enumerate(in_order) if take is now) + later
            take = in_order[min(max(place, 0), len(in_order) - 1)]
        else:
            def far(take: Take) -> tuple:
                apart = abs(start_of(take) - start_of(now))
                return apart > 0.5, abs(take.pitch - now.pitch), apart
            take = min((take for take in self.takes if (take.pitch - now.pitch) * higher > 0),
                       key=far, default=now)
        self.select(take)
