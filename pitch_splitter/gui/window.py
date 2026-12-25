"""The window: see PitchSplitterGUI."""

import contextlib
import copy
import functools
import importlib.util
import itertools
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import detection, pipeline, processing
from ..audio import expand_input
from ..config import NORMALIZE_LUFS, NOTE_NAMING
from ..export import unique_output_dir
from ..notes import midi_to_note_name, parse_note_name
from ..pipeline import PICK_SLACK_S, Cancelled, choose_notes, cut_takes
from ..settings import (
    EXPORT_MODES,
    FADE_CURVES,
    NUMBER_RULES,
    RANK_METRICS,
    RAW_SETTINGS,
    Settings,
    check_setting,
    drop_unavailable_steps,
    read_preset,
    setting_label,
    settings_from_dict,
)
from ..takes import Take
from .note_map import NoteMap
from .recording import Plan, Recording, no_log, version_of
from .sounds import Player
from .style import LIGHT
from .texts import HELP, count_of, describe_processing, describe_take, format_number
from .widgets import SliderRow, TakeTable, tick_boxes

AUDIO_FILETYPES = [
    ("Audio files", "*.wav *.aif *.aiff *.flac *.mp3 *.ogg *.oga *.opus "
                    "*.m4a *.aac *.wma *.mp4 *.WAV *.AIF *.AIFF *.FLAC *.MP3 *.M4A"),
    ("WAV / AIFF / FLAC", "*.wav *.aif *.aiff *.flac *.WAV *.AIF *.AIFF *.FLAC"),
    ("MP3 / OGG / Opus", "*.mp3 *.ogg *.oga *.opus *.MP3 *.OGG"),
    ("M4A / AAC / MP4", "*.m4a *.aac *.mp4 *.M4A *.AAC *.MP4"),
    ("All files", "*.*"),
]
PRESET_FILETYPES = [("Pitch Splitter presets", "*.json"), ("All files", "*.*")]


# Starting points for the settings: what they change from the defaults
STARTING_POINTS = {
    "Best take of each note": {},
    "3 takes as round robins": {"takes_per_pitch": 3},
    "4 takes as velocity layers": {"takes_per_pitch": 4, "export_mode": "velocity"},
    "One slice per chord": {"one_per_chord": True, "takes_per_pitch": 0},
    "Every take, untouched": RAW_SETTINGS,
}
# Settings that make no difference to which slices there are, or where they start and end
SOUND_SETTINGS = {
    "fade_in_ms", "fade_out_ms", "fade_curve", "normalize_lufs", "max_gain_db", "compress",
    "comp_threshold_db", "comp_ratio", "comp_attack_ms", "comp_release_ms", "comp_makeup_db",
    "pitch_correct", "pitch_correct_stage", "pitch_tolerance_cents", "skip_bend_cents",
    "peak_ceiling_db", "true_peak", "zone_mode", "export_mode", "ampeg_release_s",
    "write_metadata", "write_sampler_map", "write_sfz", "dry_run",
}


def collect_inputs(text: str) -> list[Path]:
    """Expand the GUI's input field ("; "-separated files and/or folders)."""
    files = []
    for part in text.split(";"):
        part = part.strip().strip('"')
        if part:
            files += expand_input(Path(part).expanduser())
    return files


def open_folder(path: str) -> None:
    if sys.platform == "darwin":
        subprocess.Popen(["open", path])
    elif os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", path])


class PitchSplitterGUI:
    """The window: which files to split, the settings, and a picture of one recording with
    the notes found in it, which always shows what a run would make of them.

    Whatever takes time happens on other threads (see _start). They talk to the window only
    through a queue that the Tk main loop polls: _poll hands each message to the method
    named _on_ and what it's about."""

    TIPS = ("Click a note to hear it. Double-click it to add it or leave it out. Click the "
            "waveform to hear the recording from there. The mouse wheel zooms, and dragging "
            "moves the picture.")
    LISTEN_LIMIT_S = 300  # how much of the recording to play at most
    INDENT = 20           # for the options of a step, below its tick box

    def __init__(self, root, prefill: Path | str | None = None):
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        self.tk, self.ttk, self.filedialog, self.messagebox = tk, ttk, filedialog, messagebox
        self.root = root
        self.queue: queue.Queue = queue.Queue()
        self.busy: set[str] = set()          # the threads at work: see _start
        self.closing = False                 # close the window once they're done
        self.refresh_due = False
        self.typing: str | None = None       # looks for the files once someone stops typing
        self.problems: dict[str, str] = {}   # what's wrong with which settings
        self.settings = Settings()           # the latest ones without problems

        # A run through all files, for real or as a preview
        self.running = False
        self.waiting_run: tuple | None = None
        self.stopping = threading.Event()    # tells it to stop
        self.outputs: list[str] = []

        # The file in the picture, and what a run would make of it
        self.files: list[Path] = []
        self.no_files = ""                   # why there are none, if that's not obvious
        self.shown: Path | None = None
        self.recording: Recording | None = None
        self.plan: Plan | None = None
        self.trouble = ""                    # why there's no plan
        self.waiting_look: tuple | None = None
        self.latest_look: tuple | None = None
        self.look_started = 0.0
        self.leaving = threading.Event()     # tells the look at it to stop
        self.takes: dict[tuple[int, float], Take] = {}  # by source
        self.selected: tuple[int, float] | None = None  # the source of the selected one
        self.picks: dict[Path, dict[tuple[int, float], bool]] = {}  # see choose_notes()
        self.wishes: dict[tuple[int, float], bool] = {}  # see toggle()

        # Sounds
        self.temp = tempfile.TemporaryDirectory(prefix="pitch-splitter-",
                                                ignore_cleanup_errors=True)
        self.player = Player()
        self.sounds: dict[tuple, tuple[Path, dict]] = {}        # what has been prepared
        self.sound_numbers = itertools.count()
        self.wanted_sound: tuple | None = None                  # what is being prepared
        self.playing: tuple[float, float, float] | None = None  # from, to, and since when
        self.sound_note = None, ""           # what to say about the sound of which take

        self.pitch_missing = [
            name for name, found in (
                ("Rubber Band CLI", shutil.which("rubberband")),
                ("librosa", importlib.util.find_spec("librosa")),
            ) if found is None
        ]
        self.have_ln = importlib.util.find_spec("pyloudnorm") is not None
        self.have_scipy = importlib.util.find_spec("scipy") is not None

        root.withdraw()  # until it's complete and has its size
        root.title("Pitch Splitter")
        self._style()
        text = functools.partial(tk.StringVar, root)
        flag = functools.partial(tk.BooleanVar, root)
        self.v_inputs = text(value=str(prefill) if prefill else "")
        self.v_output, self.v_destination = text(), text()
        self.v_status = text(value="Ready")
        self.v_preset, self.v_info_title, self.v_info = text(), text(), text()
        self.v_about, self.v_details = text(), text()
        self.v_live, self.v_play, self.v_processed = (flag(value=True) for _ in range(3))
        self._create_setting_vars()
        self.controls: dict[str, tuple] = {}  # setting -> (its tab, its widget or SliderRow)

        frm = ttk.Frame(root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(1, weight=1)
        self._build_files(frm).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self._build_settings(frm).grid(row=1, column=0, sticky="ns", padx=(0, 10))
        self._build_picture(frm).grid(row=1, column=1, sticky="nsew")
        self._build_run_controls(frm).grid(row=2, column=0, columnspan=2, sticky="ew",
                                           pady=(8, 0))
        self._bind_keys()
        self.can_drop = self._accept_drops(frm)

        self._info()
        self.reset_defaults()
        for toggle in (self.v_norm, self.v_comp, self.v_pitch):
            toggle.trace_add("write", self._sync_states)
        self._sync_states()
        for var in (*self.number_vars.values(), *self.plain_vars.values(), self.v_norm,
                    self.v_lufs, self.v_ableton, self.v_output):
            var.trace_add("write", self._changed)
        self.v_inputs.trace_add("write", self._inputs_changed)
        self._find_files()

        root.update_idletasks()  # which works out how much space everything needs
        width, height = root.winfo_screenwidth() - 40, root.winfo_screenheight() - 80
        needed = root.winfo_reqwidth(), root.winfo_reqheight()
        root.minsize(min(needed[0], width), min(needed[1], height))
        root.geometry(f"{min(max(1180, needed[0]), width)}x{min(max(800, needed[1]), height)}")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Destroy>", self._clean_up, add="+")
        root.deiconify()
        root.after(100, self._poll)

    # -- building the window
    def _style(self) -> None:
        """Windows and macOS have a look of their own. On Linux, replace Tk's gray one."""
        from tkinter import font
        style = self.ttk.Style(self.root)
        self.tick_boxes = tick_boxes(self.root)
        if style.theme_use() == "default":
            style.theme_use("clam")
            plain, edge, ink, blue = "#f4f4f4", "#c9c9c9", LIGHT["ink"], LIGHT["slice"]
            self.root.configure(background=plain)
            style.configure(".", background=plain, foreground=ink, bordercolor=edge,
                            lightcolor=plain, darkcolor=plain, troughcolor="#dedede",
                            selectbackground=blue, selectforeground="#ffffff",
                            insertcolor=ink, arrowcolor="#555555", gripcount=0)
            style.map(".", background=[("disabled", plain), ("active", "#ffffff")])
            style.configure("TButton", padding=(8, 4))
            style.map("TButton", bordercolor=[("alternate", blue)], background=[
                ("disabled", plain), ("pressed", "#dedede"), ("active", "#ffffff")])
            for kind in ("TEntry", "TSpinbox", "TCombobox"):
                style.map(kind, fieldbackground=[("disabled", plain), ("", "#ffffff")])
            style.configure("TScale", sliderlength=16)
            style.configure("TProgressbar", background=blue)
            style.map("TNotebook.Tab", background=[("!selected", "#e4e4e4")])
            style.map("Treeview", background=[("selected", LIGHT["glow"])],
                      foreground=[("selected", ink)])
            for option, value in (
                    ("*Menu.background", "#ffffff"), ("*Menu.activeBackground", LIGHT["glow"]),
                    ("*Menu.activeForeground", ink), ("*Menu.activeBorderWidth", 0),
                    ("*Menu.relief", "solid"), ("*Listbox.selectBackground", LIGHT["glow"]),
                    ("*Listbox.selectForeground", ink), ("*Listbox.background", "#ffffff")):
                self.root.option_add(option, value)
            self.dim_boxes = tick_boxes(self.root, edge, edge)
            style.element_create("tick", "image", self.tick_boxes[False],
                                 ("disabled", "selected", self.dim_boxes[True]),
                                 ("disabled", self.dim_boxes[False]),
                                 ("selected", self.tick_boxes[True]), width=20, sticky="w")
            style.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nswe", "children": [
                ("tick", {"side": "left", "sticky": ""}),
                ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
                    ("Checkbutton.label", {"sticky": "nswe"})]})]})])
        line = font.nametofont("TkDefaultFont", self.root).metrics("linespace")
        style.configure("Takes.Treeview", rowheight=line + 6)
        # Its rows have no branches to open, so leave out the space for the arrow.
        style.layout("Takes.Treeview.Item", [("Treeitem.padding", {"sticky": "nswe", "children": [
            ("Treeitem.image", {"side": "left", "sticky": ""}),
            ("Treeitem.text", {"sticky": "nswe"})]})])
        style.configure("Dim.TLabel", foreground="gray")
        style.configure("Bad.TLabel", foreground="#d03b3b")
        gray = style.lookup("TSpinbox", "foreground", ["disabled"]) or "gray"
        style.map("TSpinbox", foreground=[("disabled", gray), ("invalid", "#d03b3b")])

    def _build_files(self, parent):
        ttk = self.ttk
        io = ttk.Frame(parent)
        io.columnconfigure(1, weight=1)
        ttk.Label(io, text="Input").grid(row=0, column=0, sticky="w")
        ttk.Entry(io, textvariable=self.v_inputs).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(io, text="Files…", command=self.pick_files).grid(row=0, column=2)
        ttk.Button(io, text="Folder…", command=self.pick_input_folder).grid(
            row=0, column=3, padx=(4, 0))
        ttk.Label(io, text="Output").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(io, textvariable=self.v_output).grid(
            row=1, column=1, sticky="ew", padx=6, pady=(6, 0))
        ttk.Button(io, text="Choose…", command=self.pick_output).grid(
            row=1, column=2, pady=(6, 0))
        ttk.Label(io, textvariable=self.v_destination, style="Dim.TLabel").grid(
            row=2, column=1, columnspan=3, sticky="w", padx=6, pady=(2, 0))
        return io

    def _build_settings(self, parent):
        ttk = self.ttk
        panel = ttk.Frame(parent)
        panel.rowconfigure(1, weight=1)
        presets = ttk.Menubutton(panel, textvariable=self.v_preset)
        presets.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        menu = self.tk.Menu(presets, tearoff=False)
        for name in STARTING_POINTS:
            menu.add_command(label=name, command=functools.partial(self._start_from, name))
        menu.add_separator()
        menu.add_command(label="Load preset…", command=self.load_preset)
        menu.add_command(label="Save preset…", command=self.save_preset)
        presets.configure(menu=menu)
        self._explain((presets,), "Presets", "Starting points for all of the settings below. "
                      "You can also save your own settings, and load them again later.")

        self.notebook = ttk.Notebook(panel)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        for title, build in (("Detect", self._build_detect_tab), ("Slice", self._build_slice_tab),
                             ("Level", self._build_level_tab), ("Pitch", self._build_pitch_tab),
                             ("Export", self._build_export_tab)):
            tab = ttk.Frame(self.notebook, padding=(8, 6))
            tab.columnconfigure(1, weight=1)
            self.notebook.add(tab, text=title)
            build(tab)

        info = ttk.LabelFrame(panel, text="Info", padding=(8, 2, 8, 6))
        info.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(info, textvariable=self.v_info_title, font="TkHeadingFont").grid(sticky="w")
        # As wide as the settings, and always high enough for the longest text
        self.root.update_idletasks()
        about = ttk.Label(info, text=max((*HELP.values(), self.TIPS), key=len), justify="left",
                          wraplength=self.notebook.winfo_reqwidth() - 24)
        info.rowconfigure(1, minsize=about.winfo_reqheight())
        about.configure(textvariable=self.v_info)
        about.grid(sticky="nw")
        return panel

    def _slider(self, tab, name: str, low: float, high: float, step: float, unit="",
                label: str = "", **options) -> SliderRow:
        """Add a number setting to a tab."""
        label = label or setting_label(name)
        var = self.v_lufs if name == "normalize_lufs" else self.number_vars[name]
        row = SliderRow(tab, label, var, low, high, step, unit,
                        default=self._text_of(name, getattr(Settings(), name)), **options)
        row.field.bind("<space>", self._space_key)  # a space is of no use in there
        self.controls[name] = tab, row
        self._explain(row.widgets, label, HELP[name])
        return row

    def _tick(self, tab, name: str, label: str, var=None):
        """Add an on/off setting to a tab."""
        box = self.ttk.Checkbutton(tab, text=label, variable=var or self.plain_vars[name])
        box.grid(row=tab.grid_size()[1], column=0, columnspan=4, sticky="w", pady=1)
        self.controls[name] = tab, box
        self._explain((box,), label, HELP[name])
        return box

    def _choice(self, tab, name: str, choices: tuple[str, ...], label: str = ""):
        """Add a setting with a few possible words to a tab."""
        label, row = label or setting_label(name), tab.grid_size()[1]
        text = self.ttk.Label(tab, text=label)
        text.grid(row=row, column=0, sticky="w", pady=1)
        box = self.ttk.Combobox(tab, values=choices, state="readonly", width=14,
                                textvariable=self.plain_vars[name])
        box.grid(row=row, column=1, columnspan=3, sticky="w", pady=1)
        self.controls[name] = tab, box
        self._explain((text, box), label, HELP[name])

    def _radios(self, tab, name: str, var, choices: dict, indent: int = 0, **options) -> list:
        """Add a setting with two possible values to a tab."""
        buttons = []
        for value, label in choices.items():
            buttons.append(self.ttk.Radiobutton(tab, text=label, value=value, variable=var,
                                                **options))
            buttons[-1].grid(row=tab.grid_size()[1], column=0, columnspan=4, sticky="w",
                             padx=(indent, 0), pady=1)
        self.controls[name] = tab, buttons[0]
        self._explain(buttons, setting_label(name), HELP[name])
        return buttons

    def _missing(self, tab, what: str) -> None:
        self.ttk.Label(tab, text=what, style="Dim.TLabel").grid(
            row=tab.grid_size()[1], column=0, columnspan=4, sticky="w")

    def _build_detect_tab(self, tab):
        slider, tick = functools.partial(self._slider, tab), functools.partial(self._tick, tab)
        slider("min_confidence", 0, 1, 0.05, "0–1", grain=0.01)
        slider("onset_threshold", 0.05, 0.95, 0.05, "0–1", grain=0.01)
        slider("frame_threshold", 0.05, 0.95, 0.05, "0–1", grain=0.01)
        slider("min_duration_s", 0, 1000, 10, "ms", bend=2)
        tick("audible_only", "Leave out overtones, rejoin split notes")
        tick("one_per_chord", "One slice per chord: its strongest note")
        notes = (lambda text: parse_note_name(text, self._naming()),
                 lambda pitch: midi_to_note_name(pitch, self._naming()))
        slider("min_note", 21, 108, 1, off="any", notes=notes,
               suggest=lambda: self._edge_note(min, 21))
        slider("max_note", 21, 108, 1, off="any", notes=notes,
               suggest=lambda: self._edge_note(max, 108))
        slider("max_overlap", 0, 1, 0.05, "0–1", grain=0.01, off="off", suggest=lambda: "0.5")
        slider("merge_gap_ms", 0, 500, 5, "ms", bend=2, off="off", suggest=lambda: "50")

    def _build_slice_tab(self, tab):
        slider = functools.partial(self._slider, tab)
        slider("takes_per_pitch", 0, 12, 1, lambda text: "all" if text == "0" else "best")
        self._choice(tab, "rank_by", RANK_METRICS, "Rank takes by")
        self._tick(tab, "snap_edges", "Snap slice edges to note attacks")
        slider("pre_roll_ms", 0, 500, 5, "ms", grain=1, bend=2)
        slider("tail_ms", 0, 500, 5, "ms", grain=1, bend=2)
        slider("fade_in_ms", 0, 500, 1, "ms", bend=2)
        slider("fade_out_ms", 0, 500, 1, "ms", bend=2)
        self._choice(tab, "fade_curve", FADE_CURVES)

    def _build_level_tab(self, tab):
        slider, tick = functools.partial(self._slider, tab), functools.partial(self._tick, tab)
        slider("gate_threshold_db", -100, 0, 1, "dBFS", off="off", suggest=self._gate_to_try)
        normalize = tick("normalize_lufs", "Loudness normalization", self.v_norm)
        if not self.have_ln:
            normalize.state(["disabled"])
            self._missing(tab, "pyloudnorm not installed")
        option = functools.partial(slider, indent=self.INDENT)
        self.norm_widgets = [
            option("normalize_lufs", -40, 0, 1, "LUFS", "Target", grain=0.5),
            option("max_gain_db", 0, 60, 1, "dB", off="no cap", suggest=lambda: "24"),
        ]
        tick("compress", "Compression")
        self.comp_widgets = [
            option("comp_threshold_db", -60, 0, 1, "dB", "Threshold", grain=0.5),
            option("comp_ratio", 1, 20, 0.5, ": 1", "Ratio", grain=0.1, bend=2),
            option("comp_attack_ms", 0, 200, 1, "ms", "Attack", bend=2),
            option("comp_release_ms", 0, 2000, 10, "ms", "Release", bend=2),
            option("comp_makeup_db", -24, 24, 0.5, "dB", "Makeup", off="auto",
                   suggest=lambda: "0"),
        ]
        slider("peak_ceiling_db", -24, 0, 0.5, "dBFS", grain=0.1)
        self.true_peak_check = tick("true_peak", "True peak (4× oversampled)")
        if not self.have_scipy:
            self.true_peak_check.state(["disabled"])
            self._missing(tab, "scipy not installed")

    def _build_pitch_tab(self, tab):
        correct = self._tick(tab, "pitch_correct", "Pitch correction (Rubber Band)")
        if self.pitch_missing:
            correct.state(["disabled"])
            self._missing(tab, " and ".join(self.pitch_missing) + " not found")
        self.pitch_widgets = [
            *self._radios(tab, "pitch_correct_stage", self.v_stage, {
                "after": "After slicing (each slice)",
                "before": "Before slicing (whole recording)"}, indent=self.INDENT),
            self._slider(tab, "pitch_tolerance_cents", 0, 50, 1, "cents", "Tolerance",
                         indent=self.INDENT),
            self._slider(tab, "skip_bend_cents", 0, 1200, 10, "cents", "Skip bends ≥", bend=2,
                         off="off", suggest=lambda: "100", indent=self.INDENT),
        ]

    def _build_export_tab(self, tab):
        self._radios(tab, "note_naming", self.v_ableton, {
            1: "Ableton note names (MIDI 60 = C3)",
            0: "Standard note names (MIDI 60 = C4)"}, command=self._rename_limits)
        self._choice(tab, "zone_mode", ("spread", "root"))
        self._choice(tab, "export_mode", EXPORT_MODES)
        self._slider(tab, "ampeg_release_s", 0, 5, 0.05, "s", "SFZ release", bend=2)
        for name, label in (("write_metadata", "Write metadata.csv"),
                            ("write_sampler_map", "Write sampler_map.json"),
                            ("write_sfz", "Write an .sfz instrument")):
            self._tick(tab, name, label)

    def _build_picture(self, parent):
        """The recording and its notes, and lists of them."""
        ttk = self.ttk
        view = ttk.Frame(parent)
        view.columnconfigure(0, weight=1)
        view.rowconfigure(1, weight=1)
        head = ttk.Frame(view)
        head.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        head.columnconfigure(1, weight=1)
        self.file_box = ttk.Combobox(head, state="readonly", width=26)
        self.file_box.bind("<<ComboboxSelected>>", lambda _event: self._show_file(
            self.files[self.file_box.current()]))
        ttk.Label(head, textvariable=self.v_about).grid(row=0, column=1, sticky="w")
        self.live_box = ttk.Checkbutton(head, text="Live preview", variable=self.v_live,
                                        command=self._switch_live)
        self.live_box.grid(row=0, column=2, padx=8)
        self._explain((self.live_box,), "Live preview", "Looks for notes as soon as you choose "
                      "a file, and shows what every change of the settings does. The first look "
                      "takes a while with long recordings, but a run doesn't have to repeat it.")
        panes = ttk.PanedWindow(view, orient="vertical")
        panes.grid(row=1, column=0, sticky="nsew")
        self.map = NoteMap(panes, self.select, self.toggle, self.listen)
        for column, (text, factor) in enumerate((("−", 1.5), ("+", 1 / 1.5), ("Fit", math.inf)), 3):
            button = ttk.Button(head, text=text, width=3,
                                command=functools.partial(self.map.zoom, factor))
            button.grid(row=0, column=column, padx=(2, 0))
            self._explain((button,), "Zoom", "The mouse wheel zooms too, at the pointer. Fit "
                          "shows the whole recording.")
        lower = ttk.Frame(panes)
        lower.columnconfigure(0, weight=1)
        lower.rowconfigure(1, weight=1)
        panes.add(self.map.frame, weight=4)
        panes.add(lower, weight=1)
        self._build_note_controls(lower).grid(row=0, column=0, sticky="ew", pady=6)

        self.tables = ttk.Notebook(lower)
        self.tables.grid(row=1, column=0, sticky="nsew")
        self.slice_table, self.other_table = (
            TakeTable(self.tables, columns, self.tick_boxes, self.select, self.toggle)
            for columns in (
                ("file", "note", "start", "length", "level", "confidence", "overlap", "rank"),
                ("note", "start", "length", "confidence", "overlap", "why")))
        self.tables.add(self.slice_table.frame, text="Slices")
        self.tables.add(self.other_table.frame, text="Left out")
        log = ttk.Frame(self.tables)
        log.columnconfigure(0, weight=1)
        log.rowconfigure(0, weight=1)
        self.log_box = self.tk.Text(log, height=4, state="disabled", wrap="word", borderwidth=0,
                                    padx=6, pady=4)
        self.log_box.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log, command=self.log_box.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_box.configure(yscrollcommand=scrollbar.set)
        self.tables.add(log, text="Log")
        return view

    def _build_note_controls(self, parent):
        """What can be done with the selected note, and what's known about it."""
        ttk = self.ttk
        strip = ttk.Frame(parent)
        strip.columnconfigure(4, weight=1)
        self.play_btn, self.toggle_btn, self.why_btn, self.undo_btn = buttons = [
            ttk.Button(strip, command=command, width=width, text=text)
            for text, width, command in (
                ("Play", 6, self.play_or_stop), ("Leave out", 9, self._toggle_selected),
                ("Show setting", 12, self._show_reason),
                ("Undo changes", 12, self._forget_picks))]
        for column, (button, title, about) in enumerate(zip(
                buttons, ("Play", "Leave out, or add", "Show setting", "Undo changes"), (
                    "Plays the selected note, or else the recording from the left edge of the "
                    "picture. The space bar does the same.",
                    "Changes whether the selected note becomes a slice, whatever the settings "
                    "say. A double click does the same, and so does the Delete key.",
                    "Goes to the setting that leaves this note out.",
                    "Forgets which notes of this recording you added or left out."))):
            button.grid(row=0, column=column, padx=(0, 6))
            self._explain((button,), title, about)
        for column, (text, var, about) in enumerate((
                ("Play on click", self.v_play, "Plays a note as soon as you select it."),
                ("With processing", self.v_processed, "Plays notes the way a run would write "
                 "them, with the settings under Level and Pitch. Turn this off to hear the "
                 "recording itself.")), 5):
            box = ttk.Checkbutton(strip, text=text, variable=var)
            box.grid(row=0, column=column, padx=(8, 0))
            self._explain((box,), text, about)
        ttk.Label(strip, textvariable=self.v_details, justify="left").grid(
            row=1, column=0, columnspan=7, sticky="w", pady=(4, 0))
        return strip

    def _build_run_controls(self, parent):
        ttk = self.ttk
        bar = ttk.Frame(parent)
        bar.columnconfigure(5, weight=1)
        self.run_btn = ttk.Button(bar, text="Export", width=18, command=self.run,
                                  default="active")
        self.preview_btn = ttk.Button(bar, text="Preview", command=self.preview)
        self.stop_btn = ttk.Button(bar, text="Stop", command=self.stop)
        self.open_btn = ttk.Button(bar, text="Open output folder", command=self.open_output)
        for column, button in enumerate((self.run_btn, self.preview_btn, self.stop_btn,
                                         self.open_btn)):
            button.grid(row=0, column=column, padx=(0, 6))
        self.stop_btn.state(["disabled"])
        self.open_btn.state(["disabled"])
        ttk.Label(bar, textvariable=self.v_status).grid(row=0, column=4, sticky="w", padx=4)
        self.progress = ttk.Progressbar(bar, maximum=1.0, length=220)
        self.progress.grid(row=0, column=5, sticky="e")
        self._explain((self.run_btn,), "Export", "Writes the slices of every input file to a "
                      "new folder. The shortcut is "
                      f"{'Command' if self.map.on_a_mac else 'Ctrl'}+Return.")
        self._explain((self.preview_btn,), "Preview", "Lists the slices of every input file in "
                      "the log, without writing anything.")
        return bar

    def _bind_keys(self) -> None:
        if self.root.tk.call("tk", "windowingsystem") == "x11":
            # Tk still follows Emacs there: it would go to the start of a field.
            self.root.event_delete("<<LineStart>>", "<Control-a>")
            self.root.event_add("<<SelectAll>>", "<Control-a>")
        control = "Command" if self.map.on_a_mac else "Control"
        for key, action in ((f"<{control}-o>", self.pick_files),
                            (f"<{control}-s>", self.save_preset),
                            (f"<{control}-Return>", self.run), ("<Escape>", self._silence)):
            self.root.bind(key, lambda _event, action=action: action())
        self.root.bind("<space>", self._space_key)
        self.root.bind("<FocusIn>", self._come_back, add="+")
        # Don't leave the text highlighted after a choice from a list
        self.root.bind_class("TCombobox", "<<ComboboxSelected>>",
                             lambda event: event.widget.selection_clear(), add="+")
        for widget in (self.map.canvas, self.slice_table.tree, self.other_table.tree):
            for key in ("<Return>", "<Delete>", "<BackSpace>"):
                widget.bind(key, lambda _event: self._toggle_selected())
            # Otherwise this would count as <Return> too.
            widget.bind(f"<{control}-Return>", lambda _event: None)

    def _space_key(self, event) -> str | None:
        """Play or stop, unless the space bar has another job where it was pressed."""
        if event.widget.winfo_class() in ("TEntry", "TCombobox", "TButton", "TCheckbutton",
                                          "TRadiobutton", "TMenubutton"):
            return None
        self.play_or_stop()
        return "break"

    def _accept_drops(self, frame) -> bool:
        """Let files be dropped on the window, if tkinterdnd2 is there to help with that."""
        try:
            from tkinterdnd2 import TkinterDnD
            TkinterDnD._require(self.root)
            frame.drop_target_register("DND_Files")
            frame.dnd_bind("<<Drop>>", lambda event: self._choose_inputs(
                self.root.tk.splitlist(event.data)))
        except Exception:  # not installed, or not made for this system
            return False
        return True

    # -- the Info box
    def _explain(self, widgets, title: str, text: str) -> None:
        """Show this in the Info box while the pointer or the keyboard is at these widgets."""
        for widget in widgets:
            for event in ("<Enter>", "<FocusIn>"):
                widget.bind(event, lambda _event: self._info(title, text), add="+")
            for event in ("<Leave>", "<FocusOut>"):
                widget.bind(event, lambda _event: self._info(), add="+")

    def _info(self, title: str = "", text: str = "") -> None:
        if not title and self.problems:
            title, text = "Please check", "\n".join(self.problems.values())
        self.v_info_title.set(title or "The picture")
        self.v_info.set(text or self.TIPS)

    # -- the settings
    def _create_setting_vars(self):
        """One Tk variable per setting. The dicts map Settings fields to them, so
        filling and reading the form both cover every field."""
        text = functools.partial(self.tk.StringVar, self.root)
        flag = functools.partial(self.tk.BooleanVar, self.root)
        self.v_onset, self.v_frame = text(), text()
        self.v_min_dur, self.v_min_conf = text(), text()
        self.v_min_note, self.v_max_note = text(), text()
        self.v_max_overlap, self.v_merge_gap = text(), text()
        self.v_audible, self.v_chords = flag(), flag()
        self.v_snap, self.v_pre, self.v_tail = flag(), text(), text()
        self.v_fade_in, self.v_fade_out, self.v_fade_curve = text(), text(), text()
        self.v_takes, self.v_rank = text(), text()
        self.v_gate = text()
        self.v_norm, self.v_lufs, self.v_max_gain = flag(), text(), text()
        self.v_comp, self.v_threshold, self.v_ratio = flag(), text(), text()
        self.v_attack, self.v_release, self.v_makeup = text(), text(), text()
        self.v_pitch, self.v_stage = flag(), text()
        self.v_tolerance, self.v_skip_bend = text(), text()
        self.v_ceiling, self.v_true_peak = text(), flag()
        self.v_ableton = flag()
        self.v_zone, self.v_export_mode, self.v_ampeg = text(), text(), text()
        self.v_csv, self.v_map, self.v_sfz = flag(), flag(), flag()

        self.number_vars = {
            "onset_threshold": self.v_onset,
            "frame_threshold": self.v_frame,
            "min_duration_s": self.v_min_dur,  # shown in ms
            "min_confidence": self.v_min_conf,
            "min_note": self.v_min_note,       # MIDI number or note name
            "max_note": self.v_max_note,
            "max_overlap": self.v_max_overlap,
            "merge_gap_ms": self.v_merge_gap,
            "pre_roll_ms": self.v_pre,
            "tail_ms": self.v_tail,
            "fade_in_ms": self.v_fade_in,
            "fade_out_ms": self.v_fade_out,
            "takes_per_pitch": self.v_takes,
            "gate_threshold_db": self.v_gate,
            "max_gain_db": self.v_max_gain,
            "comp_threshold_db": self.v_threshold,
            "comp_ratio": self.v_ratio,
            "comp_attack_ms": self.v_attack,
            "comp_release_ms": self.v_release,
            "comp_makeup_db": self.v_makeup,
            "pitch_tolerance_cents": self.v_tolerance,
            "skip_bend_cents": self.v_skip_bend,
            "peak_ceiling_db": self.v_ceiling,
            "ampeg_release_s": self.v_ampeg,
        }
        # Used as-is. normalize_lufs (v_norm + v_lufs) and note_naming (v_ableton)
        # are the two fields handled separately.
        self.plain_vars = {
            "audible_only": self.v_audible,
            "one_per_chord": self.v_chords,
            "snap_edges": self.v_snap,
            "fade_curve": self.v_fade_curve,
            "rank_by": self.v_rank,
            "compress": self.v_comp,
            "pitch_correct": self.v_pitch,
            "pitch_correct_stage": self.v_stage,
            "true_peak": self.v_true_peak,
            "zone_mode": self.v_zone,
            "export_mode": self.v_export_mode,
            "write_metadata": self.v_csv,
            "write_sampler_map": self.v_map,
            "write_sfz": self.v_sfz,
        }

    def _sync_states(self, *_):
        """Grey out the options of every step that is switched off."""
        for toggle, widgets in ((self.v_norm, self.norm_widgets),
                                (self.v_comp, self.comp_widgets),
                                (self.v_pitch, self.pitch_widgets)):
            for w in widgets:
                w.state(["!disabled" if toggle.get() else "disabled"])

    def _naming(self) -> str:
        return "ableton" if self.v_ableton.get() else "standard"

    @staticmethod
    def _text_of(name: str, value, naming: str = NOTE_NAMING) -> str:
        """What the field of a number setting shows for a value."""
        if value is None:
            return ""
        if name == "min_duration_s":
            # Shift the decimal point as text, so seconds -> ms -> seconds is exact.
            return f"{Decimal(repr(value)).scaleb(3).normalize():f}"
        if name in ("min_note", "max_note"):
            return midi_to_note_name(value, naming)
        return format_number(value)

    def _fill_form(self, settings: Settings) -> list[str]:
        """Show `settings`, switching off steps whose tool is missing (returns the
        warnings for those)."""
        s = replace(settings)
        lufs = s.normalize_lufs
        if lufs is None:  # off: offer the default target for when it's switched on
            lufs = NORMALIZE_LUFS if NORMALIZE_LUFS is not None else -18.0
        warnings = drop_unavailable_steps(s)
        self.v_ableton.set(s.note_naming == "ableton")
        for name, var in self.number_vars.items():
            var.set(self._text_of(name, getattr(s, name), s.note_naming))
        for name, var in self.plain_vars.items():
            var.set(getattr(s, name))
        self.v_lufs.set(format_number(lufs))
        self.v_norm.set(s.normalize_lufs is not None)
        return warnings

    def _read_number(self, name: str, var, naming: str):
        """The checked value of one text field (None if blank and optional)."""
        label, _lo, _hi, optional = NUMBER_RULES[name]
        text = var.get().strip()
        if not text and optional:
            return None
        if name in ("min_note", "max_note"):
            try:
                return parse_note_name(text, naming)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from None
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{label} must be a number") from None
        value = check_setting(name, value)
        if name == "min_duration_s":  # shown in ms; see _text_of
            value = float(Decimal(text).scaleb(-3))
        return value

    def _read_form(self) -> tuple[Settings | None, dict[str, str]]:
        """Every setting in the form, or else what's wrong with which of them.

        Options of a switched-off step are kept (and checked) too, so presets
        remember them."""
        naming = self._naming()
        values = {name: var.get() for name, var in self.plain_vars.items()}
        values["note_naming"] = naming
        values["normalize_lufs"] = None
        number_vars, problems = dict(self.number_vars), {}
        if self.v_norm.get():
            number_vars["normalize_lufs"] = self.v_lufs
        for name, var in number_vars.items():
            try:
                values[name] = self._read_number(name, var, naming)
                if name == "normalize_lufs" and values[name] is None:
                    raise ValueError("Target LUFS must be a number")
            except ValueError as exc:
                step = self._switched_off_step(name)
                problems[name] = f"{exc} (switch on {step} to edit it)" if step else str(exc)
        if not problems:
            try:
                return settings_from_dict(values), {}
            except ValueError as exc:  # each is fine, but not together
                problems["min_note"] = str(exc)
        return None, problems

    def settings_from_form(self) -> Settings:
        """Every setting in the form; raises ValueError naming the first bad field."""
        settings, problems = self._read_form()
        if settings is None:
            raise ValueError(next(iter(problems.values())))
        return settings

    def _switched_off_step(self, name: str) -> str | None:
        """The step whose toggle currently greys out this field, if any."""
        if name == "max_gain_db" and not self.v_norm.get():
            return "Loudness normalization"
        if name.startswith("comp_") and not self.v_comp.get():
            return "Compression"
        if name in ("pitch_tolerance_cents", "skip_bend_cents") and not self.v_pitch.get():
            return "Pitch correction"
        return None

    def _mark_problems(self) -> None:
        """Point out what's wrong in the form, if anything."""
        self.problems = self._read_form()[1]
        for name, (_tab, control) in self.controls.items():
            if isinstance(control, SliderRow):
                control.mark(name in self.problems)
        self._info()

    def _show_setting(self, name: str) -> None:
        """Bring a setting into view, ready to be changed."""
        tab, control = self.controls[name]
        self.notebook.select(tab)
        (control.field if isinstance(control, SliderRow) else control).focus_set()

    def _rename_limits(self) -> None:
        """Keep Min and Max note at the same notes when those get other names."""
        now = self._naming()
        before = "standard" if now == "ableton" else "ableton"
        for var in (self.v_min_note, self.v_max_note):
            with contextlib.suppress(ValueError):
                if not var.get().strip().isdigit():
                    var.set(midi_to_note_name(parse_note_name(var.get(), before), now))

    def _edge_note(self, pick, otherwise: int) -> str:
        """The lowest or highest slice's note, where Min or Max note makes no difference yet."""
        pitches = [take.pitch for take in self.takes.values() if not take.left_out]
        return midi_to_note_name(pick(pitches, default=otherwise), self._naming())

    def _gate_to_try(self) -> str:
        """10 dB above the recording's quietest parts, which are mostly noise."""
        quietest = self.recording.quietest_db if self.recording else -math.inf
        return str(round(min(-20, max(-90, quietest + 10)))) if quietest > -math.inf else "-60"

    # -- presets
    def _error(self, message: str) -> None:
        self.messagebox.showerror("Pitch Splitter", message, parent=self.root)

    def _start_from(self, name: str, settings: Settings | None = None) -> list[str]:
        """Fill the form with these settings, or those of a starting point. Returns warnings."""
        warnings = self._fill_form(settings or Settings(**STARTING_POINTS[name]))
        self.base = name, self._read_form()[0]
        self._changed()
        return warnings

    def reset_defaults(self):
        self._start_from(next(iter(STARTING_POINTS)))

    def load_preset(self, path: Path | None = None):
        path = path or self.filedialog.askopenfilename(
            parent=self.root, title="Load preset", filetypes=PRESET_FILETYPES)
        if not path:
            return
        try:
            settings, warnings = read_preset(Path(path))
        except (ValueError, OSError) as exc:
            self._error(f"Couldn't load {Path(path).name}: {exc}")
            return
        warnings += self._start_from(Path(path).stem, settings)
        self.log(f"Loaded preset {path}")
        for w in warnings:
            self.log(f"Warning: {w}")

    def save_preset(self):
        try:
            settings = self.settings_from_form()
        except ValueError as exc:
            self._error(str(exc))
            return
        path = self.filedialog.asksaveasfilename(
            parent=self.root, title="Save preset", defaultextension=".json",
            filetypes=PRESET_FILETYPES)
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(asdict(settings), indent=2) + "\n", "utf-8")
        except OSError as exc:
            self._error(f"Couldn't save {Path(path).name}: {exc}")
            return
        self.base = Path(path).stem, settings
        self._changed()
        self.log(f"Saved preset {path}")

    # -- files
    def pick_files(self):
        self._choose_inputs(self.filedialog.askopenfilenames(
            parent=self.root, title="Choose audio files", filetypes=AUDIO_FILETYPES))

    def pick_input_folder(self):
        folder = self.filedialog.askdirectory(parent=self.root,
                                              title="Choose a folder of audio files")
        self._choose_inputs([folder] if folder else [])

    def pick_output(self):
        folder = self.filedialog.askdirectory(parent=self.root,
                                              title="Choose the output folder")
        if folder:
            self.v_output.set(folder)

    def _choose_inputs(self, paths) -> None:
        if paths:
            self.v_inputs.set("; ".join(paths))
            self._find_files()

    def _inputs_changed(self, *_) -> None:
        if self.typing:
            self.root.after_cancel(self.typing)
        self.typing = self.root.after(400, self._find_files)

    def _find_files(self) -> None:
        """See which files the input field stands for, and show one of them."""
        if self.typing:
            self.root.after_cancel(self.typing)
            self.typing = None
        text, self.no_files = self.v_inputs.get().strip("; "), ""
        try:
            self.files = collect_inputs(text)
            if text and not self.files:
                self.no_files = f"No audio files in {text}"
        except OSError as exc:
            self.files, self.no_files = [], str(exc)
        self.file_box.configure(values=[path.name for path in self.files])
        if len(self.files) > 1:
            self.file_box.grid(row=0, column=0, padx=(0, 8))
        else:
            self.file_box.grid_remove()
        self._show_file(self.shown if self.shown in self.files else next(iter(self.files), None))

    def _come_back(self, event) -> None:
        """Files may have changed while another window was in use."""
        if event.widget is self.root:
            self._inputs_changed()

    def _show_file(self, path: Path | None) -> None:
        """Turn to this file."""
        if path != self.shown:
            self._silence()
            self._stop_looking()
            self.shown, self.recording, self.plan, self.trouble = path, None, None, ""
            self.wishes.clear()
            self.map.show_recording(None)
        if path:
            self.file_box.current(self.files.index(path))
        self._show_all()
        self._changed()

    # -- what a run would make of the shown file
    def _changed(self, *_) -> None:
        """Something changed that may make a difference to what the window shows. Update it
        soon, but not more often than there's time for."""
        if not self.refresh_due:
            self.refresh_due = True
            self.root.after(30, self._refresh)

    def _refresh(self) -> None:
        self.refresh_due = False
        settings, problems = self._read_form()
        self.settings = settings or self.settings
        if problems:  # which may be because someone is still typing
            self.root.after(600, self._mark_problems)
        elif self.problems:
            self._mark_problems()
        name, base = self.base
        self.v_preset.set(f"Preset: {name}" + ("" if settings == base else " (changed)"))
        self._describe_run()
        if settings and self.shown and self.v_live.get():
            picks = dict(self.picks.get(self.shown, {}))
            look = self.shown, version_of(self.shown), picks, {
                name: value for name, value in asdict(settings).items()
                if name not in SOUND_SETTINGS}
            if look != self.latest_look:
                self.latest_look = look
                self.waiting_look = self.shown, settings, picks
                self._next_job()

    def _look(self, path: Path, settings: Settings, picks: dict) -> None:
        """Find out what a run would make of a file (on the job thread)."""
        def progress(fraction: float) -> None:
            if self.leaving.is_set():
                raise Cancelled
            self.queue.put(("listening", path, fraction))

        try:
            recording = self.recording
            if not recording or (recording.path, recording.version) != (path, version_of(path)):
                recording = Recording(path, Path(self.temp.name))
                self.queue.put(("recording", recording))
            progress(0.0)
            notes = detection.detect_notes(recording.analysis_path, settings, progress)
            choice = choose_notes(notes, recording.listener, settings, no_log, no_log, picks)
            self.queue.put(("plan", Plan(recording, picks, choice, *cut_takes(
                choice, recording.audio, recording.sr, settings, no_log))))
        except Cancelled:
            pass
        except ImportError as exc:
            self.queue.put(("trouble", path, f"Can't look for notes without basic-pitch: {exc}. "
                            "See the README for how to install it."))
        except Exception as exc:
            self.queue.put(("trouble", path, str(exc) or type(exc).__name__))

    def _stop_looking(self) -> None:
        """Stop, and forget what it was about, so that the next look starts afresh."""
        self.leaving.set()
        self.waiting_look = self.latest_look = None

    def _switch_live(self) -> None:
        self._stop_looking()
        self.plan = None
        self._show_all()
        self._changed()

    def _on_recording(self, recording: Recording) -> None:
        if recording.path == self.shown:
            self._silence()
            self.recording, self.plan = recording, None
            self.sounds.clear()
            self.map.show_recording(recording)
            self._show_all()

    def _on_listening(self, path: Path, fraction: float) -> None:
        # What's quick needs no progress bar.
        if path == self.shown and time.monotonic() - self.look_started > 0.3:
            self.map.say(f"Listening for notes… {fraction:.0%}", fraction)

    def _on_trouble(self, path: Path, message: str) -> None:
        if path == self.shown:
            self.plan, self.trouble = None, message
            self._show_all()

    def _on_plan(self, plan: Plan) -> None:
        if plan.recording is not self.recording:
            return
        self.plan, self.trouble = plan, ""
        self._show_all()
        if plan.picks == self.picks.get(self.shown, {}):
            wishes, self.wishes = self.wishes, {}
            for source, wanted in wishes.items():
                take = self.takes.get(source)
                if take and bool(take.left_out) == wanted:
                    self.picks.setdefault(self.shown, {})[source] = wanted
                    self._changed()

    def _show_all(self) -> None:
        """Show what's known about the file: in the picture, the lists and everywhere else."""
        plan = self.plan
        slices, others = (plan.slices, plan.others) if plan else ([], [])
        self.takes = {take.source: take for take in (*slices, *others)}
        if self.selected not in self.takes:
            self.selected = None
        self.map.show_notes([*slices, *others], self._naming(), self.selected)
        message, action = self._message()
        self.map.say(message, action=action)
        # Notes whose boxes the user ticks or clears also stay where they were, to be changed
        # back there.
        by_user = [take for take in others if take.left_out == "picks"]
        rest = [take for take in (*others, *slices) if take.why and take.left_out != "picks"]
        for table, takes in ((self.slice_table, slices + by_user), (self.other_table, rest)):
            takes.sort(key=lambda take: (take.pitch, take.start_frame))
            table.show(takes, self.recording.sr if self.recording else 1, self.selected)
        self.tables.tab(0, text=f"Slices ({len(slices)})" if plan else "Slices")
        self.tables.tab(1, text=f"Left out ({len(others)})" if plan else "Left out")

        about = []
        if plan:
            about.append(count_of(len(self.takes), "note"))
            if plan.choice.keys:
                about.append("Key: " + (plan.choice.keys[0] if plan.choice.key_is_clear
                                        else " or ".join(plan.choice.keys) + "?"))
        if self.recording:  # last, as there isn't always room for all of it
            about.append(str(self.recording))
        self.v_about.set("  ·  ".join(about))
        self.root.title(" – ".join(("Pitch Splitter", *([self.shown.name] if self.shown else []))))
        self._describe_choice()
        self._describe_run()

    def _message(self) -> tuple:
        """What the picture says when there are no notes in it, and what a click there does."""
        if not self.shown:
            return (self.no_files or ("Drop audio files here, or click to choose them"
                                      if self.can_drop else "Click here to choose audio files"),
                    self.pick_files)
        if self.trouble:
            return self.trouble, None
        if self.plan:
            return "No notes found. Lower thresholds find more.", None
        if not self.v_live.get():
            return "Live preview is off. Click here to turn it on.", self.live_box.invoke
        return "Listening for notes…" if self.recording else "Reading the file…", None

    # -- the selected note
    def select(self, take: Take | None) -> None:
        """Select a note everywhere, and play it."""
        self.selected = take.source if take else None
        self.map.highlight(self.selected)
        listed = [table.highlight(self.selected) for table in (self.slice_table, self.other_table)]
        current = self.tables.index("current")
        if True in listed and current < 2 and not listed[current]:  # leave the log in view
            self.tables.select(listed.index(True))
        self._describe_choice()
        if take and self.v_play.get():
            self._hear(take)

    def toggle(self, take: Take) -> None:
        """Make a slice of a note, or leave it out, whatever the settings say."""
        picks = self.picks.setdefault(self.shown, {})
        earlier = [(pitch, start) for pitch, start in picks if pitch == take.pitch
                   and abs(start - take.source[1]) <= PICK_SLACK_S]
        # The choices made just now may not be in the picture yet.
        now = self.wishes.get(take.source, picks[earlier[0]] if earlier else not take.left_out)
        # To take back an earlier choice, forget it. That should do, but the settings may
        # have changed since, so _on_plan makes sure that the user gets what they want.
        for source in earlier:
            del picks[source]
        if not earlier:
            picks[take.source] = not now
        self.wishes[take.source] = not now
        self.latest_look = None  # so that there will be another plan
        self._changed()

    def _toggle_selected(self) -> None:
        if self.selected:
            self.toggle(self.takes[self.selected])

    def _forget_picks(self) -> None:
        self.picks.pop(self.shown, None)
        self.wishes.clear()
        self._changed()

    def _show_reason(self) -> None:
        self._show_setting(self.takes[self.selected].left_out)

    def _describe_choice(self) -> None:
        """Say what's known about the selected note, and offer what can be done with it."""
        take, picks = self.takes.get(self.selected), self.picks.get(self.shown, {})
        for button, possible in ((self.play_btn, self.recording), (self.toggle_btn, take),
                                 (self.why_btn, take and take.left_out in self.controls),
                                 (self.undo_btn, picks)):
            button.state(["!disabled" if possible else "disabled"])
        self.play_btn.configure(text="Stop" if self.playing or self.wanted_sound else "Play")
        self.toggle_btn.configure(text="Add" if take and take.left_out else "Leave out")
        about = (describe_take(take, self.recording.sr) if take
                 else "Select a note to see why it is a slice, or why it isn't." if self.takes
                 else "")
        source, note = self.sound_note
        self.v_details.set(f"{about}\n{note if source == self.selected else ''}")

    # -- sounds
    def play_or_stop(self) -> None:
        if self.playing or self.wanted_sound:
            self._silence()
        elif self.selected:
            self._hear(self.takes[self.selected])
        elif self.recording:
            self.listen(self.map.left)

    def listen(self, start: float) -> None:
        """Play the recording itself, from a moment on."""
        self._hear(None, start)

    def _hear(self, take: Take | None, start: float = 0.0) -> None:
        """Play a take, or the recording from `start` on, as soon as it's ready."""
        self._silence()
        if not self.player.available:
            self._say_of_sound("Found no audio player. Install ffmpeg: it comes with ffplay.")
            return
        settings = self._read_form()[0] or self.settings  # those before a mistake
        if not self.v_processed.get():
            settings = Settings(**RAW_SETTINGS)
        self.wanted_sound = self.recording, take, start, settings
        self._say_of_sound("Preparing the sound…")
        self._next_sound()

    def _say_of_sound(self, note: str) -> None:
        self.sound_note = self.selected, note
        self._describe_choice()

    def _next_sound(self) -> None:
        """Prepare the sound that's wanted, or play it if it is ready."""
        if not self.wanted_sound or "sound" in self.busy:
            return
        recording, take, start, settings = self.wanted_sound
        key = (take.source, take.start_frame, take.end_frame, str(settings)) if take else start
        if key not in self.sounds:
            name = f"take {next(self.sound_numbers)}.wav" if take else "recording.wav"
            self._start("sound", self._render, self.wanted_sound, key,
                        Path(self.temp.name, name))
            return
        self.wanted_sound = None
        path, info = self.sounds[key] if take else self.sounds.pop(key)
        try:
            self.player.play(path)
        except (OSError, RuntimeError) as exc:
            self._say_of_sound(f"Couldn't play it: {exc}")
            return
        if take:
            start, end = take.start_frame / recording.sr, take.end_frame / recording.sr
        else:
            end = min(recording.duration, start + self.LISTEN_LIMIT_S)
        self.playing = start, end, time.monotonic()
        self._say_of_sound(describe_processing(info) if take else "")

    def _render(self, wanted: tuple, key, path: Path) -> None:
        """Prepare a sound (on the sound thread)."""
        recording, take, start, settings = wanted
        info: dict = {}
        try:
            if take:
                sound = processing.process_take(replace(take, processing=info), recording.sr,
                                                settings, self.log)
            else:
                first = round(start * recording.sr)
                sound = recording.audio[first:first + self.LISTEN_LIMIT_S * recording.sr]
            if sound.shape[1] > 2:
                sound = sound.mean(axis=1, keepdims=True)
            sf.write(str(path), np.clip(sound, -1, 1), recording.sr, subtype="PCM_16")
        except Exception as exc:
            self.queue.put(("silence", wanted, f"Couldn't prepare the sound: {exc}"))
        else:
            self.queue.put(("sound", recording, key, path, info))

    def _on_sound(self, recording: Recording, key, path: Path, info: dict) -> None:
        if recording is self.recording:
            self.sounds[key] = path, info  # _next_sound plays it, once the thread has ended
        while len(self.sounds) > 30:
            old, _info = self.sounds.pop(next(iter(self.sounds)))
            with contextlib.suppress(OSError):
                old.unlink()

    def _on_silence(self, wanted: tuple, note: str) -> None:
        if wanted is self.wanted_sound:
            self.wanted_sound = None
            self._say_of_sound(note)

    def _silence(self) -> None:
        """Stop the sound, or preparing it."""
        self.player.stop()
        if self.wanted_sound:
            self.sound_note = None, ""
        self.playing = self.wanted_sound = None
        self.map.move_playhead(None)
        self._describe_choice()

    def _follow_sound(self) -> None:
        """Move the playhead along until the sound ends."""
        start, end, since = self.playing
        now, fault = start + time.monotonic() - since, self.player.fault()
        if fault or (now >= end and not self.player.busy):
            self.playing = None
            self.map.move_playhead(None)
            if fault:
                self._say_of_sound(f"Couldn't play it: {fault}")
            self._describe_choice()
        else:
            self.map.move_playhead(min(now, end))

    # -- runs
    def _describe_run(self) -> None:
        """Say where slices will go, and what the buttons would do."""
        output, count = self.v_output.get().strip(), len(self.files)
        label, where = "Export", ("Leave Output blank to save next to each input file. Each one "
                                  "gets its own <name>_slices folder.")
        if count == 1:
            with contextlib.suppress(OSError):
                parent = Path(output).expanduser() if output else self.files[0].parent
                where = f"Slices go to {unique_output_dir(parent, self.files[0].stem)}"
            if self.plan:
                label = "Export " + count_of(len(self.plan.slices), "slice")
        elif count:
            where = (f"Each of the {count} files gets its own <name>_slices folder "
                     + (f"in {output}" if output else "next to it"))
            label = f"Export from {count} files"
        self.v_destination.set(where)
        self.run_btn.configure(text=label)
        self.preview_btn.configure(text="Preview all files" if count > 1 else "Preview")
        if count == 1 and self.v_live.get():
            self.preview_btn.grid_remove()  # the picture shows all there is to know
        else:
            self.preview_btn.grid()

    def preview(self):
        """List the slices a run would write, without writing anything."""
        self.tables.select(2)
        self.run(dry_run=True)

    def run(self, dry_run: bool = False):
        if self.running:
            return
        try:
            files = collect_inputs(self.v_inputs.get())
            if not files:
                raise ValueError("Choose at least one input audio file or folder.")
            settings = replace(self.settings_from_form(), dry_run=dry_run)
        except (ValueError, OSError) as exc:
            self._error(str(exc))
            self._mark_problems()
            if self.problems:
                self._show_setting(next(iter(self.problems)))
            return
        output = self.v_output.get().strip()
        self.running = True
        self.stopping.clear()
        if not dry_run:
            self.outputs = []
        for button in (self.preview_btn, self.run_btn, self.open_btn):
            button.state(["disabled"])
        self.stop_btn.state(["!disabled"])
        self.progress["value"] = 0
        self.v_status.set(f"{'Previewing' if dry_run else 'Processing'} {len(files)} file(s)…")
        self._stop_looking()  # what it has found out about the file so far is remembered
        self.waiting_run = files, output, settings, copy.deepcopy(self.picks)
        self._next_job()

    def stop(self):
        """Ask the worker to stop. It finishes its current step first, such as one
        slice or one Rubber Band run."""
        if self.running:
            self.stopping.set()
            self.stop_btn.state(["disabled"])
            self.v_status.set("Stopping…")

    def _work(self, files: list[Path], output: str, settings: Settings, picks: dict):
        """Process the files (on the job thread)."""
        summaries, failures, stopped = [], 0, False

        def progress(fraction: float) -> None:
            if self.stopping.is_set():
                raise Cancelled
            self.queue.put(("progress", (n + fraction) / len(files)))

        try:
            for w in drop_unavailable_steps(settings):
                self.log(f"Warning: {w}")
            for n, path in enumerate(files):
                self.log(f"\n=== [{n + 1}/{len(files)}] {path.name} ===")
                try:
                    progress(0.0)
                    parent = Path(output).expanduser() if output else path.parent
                    summaries.append(pipeline.process(path, parent, settings, log=self.log,
                                             progress=progress, picks=picks.get(path)))
                except Cancelled:
                    stopped = True
                    break
                except Exception as exc:
                    failures += 1
                    self.log(f"ERROR processing {path.name}: {type(exc).__name__}: {exc}")
        finally:
            self.queue.put(("done", settings.dry_run, summaries, failures, stopped))

    def _on_progress(self, fraction: float) -> None:
        self.progress["value"] = fraction

    def _on_done(self, dry_run: bool, summaries: list[dict], failures: int, stopped: bool):
        self.running = False
        if dry_run:
            count = sum(summary["notes_kept"] for summary in summaries)
            status = (f"{'Stopped' if stopped else 'Preview'}: a run would write {count} "
                      f"slice(s) from {len(summaries)} file(s)")
        else:
            self.outputs = [summary["output_dir"] for summary in summaries]
            status = (f"{'Stopped' if stopped else 'Done'}: "
                      f"{len(self.outputs)} folder(s) written")
        if failures:
            status += f", {failures} failed (see log)"
            self.tables.select(2)
        self.preview_btn.state(["!disabled"])
        self.run_btn.state(["!disabled"])
        self.stop_btn.state(["disabled"])
        if self.outputs:
            self.open_btn.state(["!disabled"])
        self.progress["value"] = 0 if stopped else 1
        self.v_status.set(status)
        self._on_log(status)

    def open_output(self):
        if not self.outputs:
            return
        target = self.outputs[0]
        if len(self.outputs) > 1:
            with contextlib.suppress(ValueError):  # no common folder (e.g. two drives)
                target = os.path.commonpath(self.outputs)
        try:
            open_folder(target)
        except Exception as exc:
            self._error(f"Couldn't open {target}: {exc}")

    # -- threads
    def _start(self, kind: str, job, *args) -> None:
        """Do something on a thread of its own. There's at most one of each kind: "job" for
        looking at a file or running through all of them, "sound" for preparing sounds, and
        "warm-up" (see there)."""
        def work():
            try:
                job(*args)
            finally:
                self.queue.put(("ended", kind))

        self.busy.add(kind)
        threading.Thread(target=work, daemon=True).start()

    def warm_up(self) -> None:
        """Load basic-pitch while the user is still choosing files, as that takes seconds."""
        def load():
            with contextlib.suppress(Exception):  # the first look will tell what's wrong
                importlib.import_module("basic_pitch.inference")
        self._start("warm-up", load)

    def _on_ended(self, kind: str) -> None:
        self.busy.discard(kind)
        if kind == "job":
            self._next_job()
            self._changed()  # a run may have interrupted a look, or have written a folder
        self._next_sound()

    def _next_job(self) -> None:
        """Give the job thread something to do if it's free. A run comes first."""
        if "job" in self.busy or self.closing:
            return
        if self.waiting_run:
            run, self.waiting_run = self.waiting_run, None
            self._start("job", self._work, *run)
        elif self.waiting_look:
            look, self.waiting_look = self.waiting_look, None
            self.leaving.clear()
            self.look_started = time.monotonic()
            self._start("job", self._look, *look)

    def _poll(self):
        if self.closing and not self.busy:
            self.root.destroy()
            return
        self.root.after(25 if self.busy or self.playing else 100, self._poll)
        with contextlib.suppress(queue.Empty):
            while True:
                kind, *payload = self.queue.get_nowait()
                getattr(self, f"_on_{kind}")(*payload)
        if self.playing:
            self._follow_sound()

    def log(self, msg) -> None:
        """Safe to call from any thread."""
        self.queue.put(("log", str(msg)))

    def _on_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def close(self):
        if self.running:
            if not self.messagebox.askokcancel(
                    "Pitch Splitter", "Still working. Stop and close the window?",
                    parent=self.root):
                return
            self.stop()
        else:
            self.root.withdraw()
        self.closing = True  # _poll closes it once the threads have cleaned up
        self._stop_looking()
        if not self.busy:
            self.root.destroy()

    def _clean_up(self, event) -> None:
        """The window is gone, and so should be everything that belongs to it."""
        if event.widget is self.root:
            self._stop_looking()
            self.stopping.set()
            self.player.stop()
            self.temp.cleanup()


def run_gui(inputs: list[Path] = (), preset: Path | None = None) -> int:
    try:
        import tkinter as tk
        root = tk.Tk()
    except Exception as exc:  # no tkinter installed, or no display available
        print(
            f"Cannot open the GUI ({type(exc).__name__}: {exc}).\n"
            "Run in command-line mode instead, e.g.:\n"
            "    python pitch_splitter.py INPUT.wav -o OUTPUT_DIR\n"
            "See --help for all options.",
            file=sys.stderr,
        )
        return 2

    gui = PitchSplitterGUI(root, "; ".join(map(str, inputs)))
    gui.warm_up()
    if preset is not None:
        root.after_idle(gui.load_preset, preset)
    root.mainloop()
    return 0
