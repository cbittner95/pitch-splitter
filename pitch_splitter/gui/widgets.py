"""Parts of the window: lists of notes, the Info box, and the rows of the settings form."""

import contextlib
import functools

from ..settings import Slider
from ..takes import Take
from .texts import clock, format_number


def show_error(window, message: str) -> None:
    from tkinter import messagebox
    messagebox.showerror("Pitch Splitter", message, parent=window)


class TakeTable:
    """A list of takes that can be sorted by any column. Each has a tick box that says
    whether it becomes a slice: gray for notes that are filled in, which can't be changed.

    Its callbacks are select(take), for choosing a row, and toggle(take), for its tick box
    or a double click."""

    # Heading, width, what a take shows there, and what to sort by
    COLUMNS = {
        "file": ("File", 130, lambda take, _sr: take.filename or "left out by you",
                 lambda take: take.filename),
        "note": ("Note", 55, lambda take, _sr: take.note_name, lambda take: take.pitch),
        "start": ("Start", 65, lambda take, sr: clock(take.start_frame / sr),
                  lambda take: take.start_frame),
        "length": ("Length", 65,
                   lambda take, sr: f"{(take.end_frame - take.start_frame) / sr:.2f} s",
                   lambda take: take.end_frame - take.start_frame),
        "level": ("Level", 65, lambda take, _sr: f"{take.rms_db:.0f} dB"
                  if take.takes_at_pitch else "", lambda take: take.rms_db),
        "confidence": ("Confidence", 85, lambda take, _sr: f"{take.confidence:.2f}",
                       lambda take: take.confidence),
        "overlap": ("Overlap", 65, lambda take, _sr: "" if take.overlap_ratio is None
                    else f"{take.overlap_ratio:.0%}", lambda take: take.overlap_ratio or 0.0),
        "rank": ("Take", 65, lambda take, _sr: f"from {take.filled_from}" if take.shift
                 else f"{take.take_rank} of {take.takes_at_pitch}"
                 if take.takes_at_pitch else "", lambda take: take.take_rank),
        "why": ("Why", 330, lambda take, _sr: take.why, lambda take: take.why),
    }

    def __init__(self, parent, columns: tuple[str, ...], boxes: dict, select, toggle):
        from tkinter import ttk
        self.boxes, self.select, self.toggle = boxes, select, toggle
        self.takes: dict[str, Take] = {}  # by the name of their row
        self.rows: list[tuple] = []
        self.sr = 1
        self.sort_by, self.descending = "", False
        self.selected = ""
        self.frame = ttk.Frame(parent)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(self.frame, columns=columns, style="Takes.Treeview",
                                 selectmode="browse", height=4)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(self.frame, command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.column("#0", width=30, minwidth=30, stretch=False)
        for name in columns:
            heading, width, *_ = self.COLUMNS[name]
            self.tree.heading(name, text=heading, anchor="w",
                              command=functools.partial(self._sort, name))
            self.tree.column(name, width=width, minwidth=40, stretch=name in ("file", "why"))
        self.tree.tag_configure("off", foreground="gray")
        for clicks, action in (("", self._click), ("Double-", self._double_click),
                               ("Triple-", self._click), ("Quadruple-", self._double_click)):
            self.tree.bind(f"<{clicks}Button-1>", action)
        self.tree.bind("<<TreeviewSelect>>", self._choose)

    @staticmethod
    def name_of(key: tuple | None) -> str:
        return " ".join(map(repr, key)) if key else ""

    def show(self, takes: list[Take], sr: int, selected: tuple | None) -> None:
        """List these takes, without moving away from the ones that can be seen."""
        if self.sort_by:
            takes = sorted(takes, key=self.COLUMNS[self.sort_by][-1], reverse=self.descending)
        self.sr, self.takes = sr, {self.name_of(take.key): take for take in takes}
        self.selected = self.name_of(selected) if self.name_of(selected) in self.takes else ""
        rows = [(name, "filled" if take.shift else not take.left_out,
                 [self.COLUMNS[column][2](take, sr) for column in self.tree["columns"]])
                for name, take in self.takes.items()]
        if rows != self.rows:
            place = self.tree.yview()[0]
            self.tree.delete(*self.tree.get_children())
            for name, on, values in rows:
                self.tree.insert("", "end", iid=name, image=self.boxes[on], values=values,
                                 tags=() if on else ("off",))
            self.tree.yview_moveto(place)
            self.rows = rows
        self.tree.selection_set(self.selected or ())
        self.tree.focus(self.selected)  # where the arrow keys go on from

    def highlight(self, key: tuple | None) -> bool:
        """Select this take's row. Returns whether it's in this table."""
        name = self.name_of(key)
        self.selected = name if name in self.takes else ""
        self.tree.selection_set(self.selected or ())
        self.tree.focus(self.selected)
        if self.selected:
            self.tree.see(self.selected)
        return bool(self.selected)

    def _sort(self, column: str) -> None:
        self.descending = self.sort_by == column and not self.descending
        self.sort_by = column
        for name in self.tree["columns"]:
            arrow = (" ↓" if self.descending else " ↑") if name == column else ""
            self.tree.heading(name, text=self.COLUMNS[name][0] + arrow)
        chosen = self.takes.get(self.selected)
        self.show(list(self.takes.values()), self.sr, chosen.key if chosen else None)

    def _choose(self, _event) -> None:
        name = next(iter(self.tree.selection()), "")
        if name != self.selected and name in self.takes:  # so it's the user who selected it
            self.selected = name
            self.select(self.takes[name])

    def _click(self, event) -> str | None:
        name = self.tree.identify_row(event.y)
        if name and self.tree.identify_column(event.x) == "#0":
            self.toggle(self.takes[name])
            return "break"
        if name and name == self.selected:
            self.select(self.takes[name])  # to hear it again
        return None

    def _double_click(self, event) -> str | None:
        name = self.tree.identify_row(event.y)
        if not name:
            return None
        self.toggle(self.takes[name])
        return "break"


class InfoBox:
    """Explains whatever the pointer or the keyboard is at. Otherwise it says what's wrong
    with the settings, or else gives tips."""

    def __init__(self, root, title: str, tips: str):
        import tkinter as tk
        self.title, self.text = tk.StringVar(root), tk.StringVar(root)
        self.usual = title, tips
        self.longest = tips
        self.problems: list[str] = []
        self.show()

    def build(self, parent, width: int):
        """Make its frame, which always has room for the longest text there is by now."""
        from tkinter import ttk
        frame = ttk.LabelFrame(parent, text="Info", padding=(8, 2, 8, 6))
        ttk.Label(frame, textvariable=self.title, font="TkHeadingFont").grid(sticky="w")
        text = ttk.Label(frame, text=self.longest, justify="left", wraplength=width)
        frame.rowconfigure(1, minsize=text.winfo_reqheight())
        text.configure(textvariable=self.text)
        text.grid(sticky="nw")
        return frame

    def explain(self, widgets, title: str, text: str) -> None:
        """Show this while the pointer or the keyboard is at one of these widgets."""
        self.longest = max(self.longest, text, key=len)
        for widget in widgets:
            for event in ("<Enter>", "<FocusIn>"):
                widget.bind(event, lambda _event: self.show(title, text), add="+")
            for event in ("<Leave>", "<FocusOut>"):
                widget.bind(event, lambda _event: self.show(), add="+")

    def show(self, title: str = "", text: str = "") -> None:
        if not title:
            title, text = (("Please check", "\n".join(self.problems)) if self.problems
                           else self.usual)
        self.title.set(title)
        self.text.set(text)


class SliderRow:
    """One setting of the form: a slider, and a field for typing an exact value.

    default() is the text that a double click on the slider brings back. A setting that can
    be off has a tick box for its label. While it's off, its field is blank. suggest() is
    the text to start with when it's switched on, if that isn't always the same. For whoever
    switches the whole step on and off, a row works like a ttk widget: see state()."""

    def __init__(self, parent, label: str, var, spec: Slider, default, suggest=None,
                 notes=None, indent: int = 0):
        import tkinter as tk
        from tkinter import ttk
        self.var, self.default = var, default
        self.low, self.high, self.bend, self.off = spec.low, spec.high, spec.bend, spec.off
        self.grain = spec.grain or spec.step
        self.unit = spec.unit if callable(spec.unit) else lambda _text: spec.unit
        self.suggest = suggest or (lambda: format_number(spec.start))
        # Notes are shown by name, everything else as a number
        self.read, self.show = notes or (float, format_number)
        self.allowed = True  # whether the step that it belongs to is on
        self.before = None   # its value before it was switched off
        self.ticked = tk.BooleanVar(parent)
        self.position = tk.DoubleVar(parent)
        self.label = (ttk.Checkbutton(parent, text=label, variable=self.ticked, command=self._tick)
                      if self.off else ttk.Label(parent, text=label))
        self.slider = ttk.Scale(parent, variable=self.position, command=self._slide, length=110)
        self.field = ttk.Spinbox(parent, textvariable=var, width=7, increment=spec.step,
                                 from_=spec.low,
                                 to=spec.high * 10 if spec.high > 1 else spec.high)
        if notes:  # Tk can't count with their names
            for change, step in (("<<Increment>>", 1), ("<<Decrement>>", -1)):
                self.field.bind(change, functools.partial(self._next_note, step))
        self.note = ttk.Label(parent, width=6, style="Dim.TLabel")
        self.widgets = (self.label, self.slider, self.field, self.note)
        row = parent.grid_size()[1]
        for column, widget in enumerate(self.widgets):
            widget.grid(row=row, column=column, sticky="w" if column in (0, 3) else "ew",
                        padx=(0 if column else indent, 8 if column < 2 else 4), pady=1)
        self.slider.bind("<Button-1>", self._press)
        self.slider.bind("<Double-Button-1>", self._reset)
        for keys, change in ((("<Left>", "<Down>"), "<<Decrement>>"),
                             (("<Right>", "<Up>"), "<<Increment>>")):
            for key in keys:
                self.slider.bind(key, functools.partial(self._nudge, change))
        self.field.bind("<FocusOut>", self.sync, add="+")
        var.trace_add("write", self.sync)

    def sync(self, *_) -> None:
        """Show what the setting is, whoever changed it."""
        text = self.var.get().strip()
        # A blank field stays open to someone who is typing in it.
        on = bool(text) or not self.off or self.field.instate(["focus"])
        self.ticked.set(on)
        self.label.state(["!disabled" if self.allowed else "disabled"])
        for widget in (self.slider, self.field):
            widget.state(["!disabled" if on and self.allowed else "disabled"])
        self.note.configure(text=self.unit(text) if on else self.off)
        with contextlib.suppress(ValueError, OverflowError):
            part = (self.read(text) - self.low) / (self.high - self.low)
            self.position.set(min(1.0, max(0.0, part)) ** (1 / self.bend))

    def mark(self, bad: bool) -> None:
        self.field.state(["invalid" if bad else "!invalid"])
        self.note.configure(style="Bad.TLabel" if bad else "Dim.TLabel")

    def state(self, flags: list[str]) -> None:
        self.allowed = "disabled" not in flags
        self.sync()

    def instate(self, flags: list[str]) -> bool:
        return self.label.instate(flags)

    def _slide(self, position: str) -> None:
        value = self.low + (self.high - self.low) * float(position) ** self.bend
        value = round(round(value / self.grain) * self.grain, 6)
        self.var.set(self.show(int(value) if value == int(value) else value))

    def _press(self, event) -> None:
        """Move the slider to where it's clicked. (Tk would only take a step towards it.)"""
        if self.slider.instate(["disabled"]):
            return
        self.slider.focus_set()
        if "slider" not in self.slider.identify(event.x, event.y):
            self.slider.set(self.slider.get(event.x, event.y))
            self.slider.update_idletasks()  # so that Tk finds it there, and drags it from now on

    def _nudge(self, change: str, _event) -> str:
        self.field.event_generate(change)
        return "break"

    def _next_note(self, step: int, _event) -> str:
        with contextlib.suppress(ValueError):
            if self.field.instate(["!disabled"]):
                note = self.read(self.var.get()) + step
                self.var.set(self.show(min(127, max(0, note))))
                self.field.selection_range(0, "end")  # as Tk does with numbers
                self.field.icursor("end")
        return "break"

    def _reset(self, _event) -> str:
        if self.slider.instate(["!disabled"]):
            self.var.set(self.default())
        return "break"

    def _tick(self) -> None:
        if self.ticked.get():
            self.var.set(self.suggest() if self.before is None else self.show(self.before))
        else:
            self.before = None
            with contextlib.suppress(ValueError):
                self.before = self.read(self.var.get())
            self.var.set("")
