"""The settings in the window."""

import contextlib
import functools
import importlib.util
import json
import shutil
from dataclasses import asdict, fields, replace
from decimal import Decimal
from pathlib import Path

from ..config import NORMALIZE_LUFS, NOTE_NAMING
from ..notes import midi_to_note_name, parse_note_name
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
from .texts import HELP, format_number
from .widgets import InfoBox, SliderRow, show_error

PRESET_FILETYPES = [("Pitch Splitter presets", "*.json"), ("All files", "*.*")]

# Starting points for the settings: what they change from the defaults
STARTING_POINTS = {
    "Best take of each note": {},
    "3 takes as round robins": {"takes_per_pitch": 3},
    "4 takes as velocity layers": {"takes_per_pitch": 4, "export_mode": "velocity"},
    "One slice per chord": {"one_per_chord": True, "takes_per_pitch": 0},
    "Every take, untouched": RAW_SETTINGS,
}


class SettingsPanel:
    """A form with all the settings, presets to fill it with, and the Info box.

    Its callbacks are changed(), for whenever a setting may be different, and log(text).
    `suggest` has functions for settings that can be off, by name. They say what such a
    setting starts at when it's switched on, if that depends on the recording."""

    INDENT = 20  # for the options of a step, below its tick box

    def __init__(self, parent, info: InfoBox, suggest: dict, changed, log):
        import tkinter as tk
        from tkinter import filedialog, ttk
        self.tk, self.ttk, self.filedialog = tk, ttk, filedialog
        self.info, self.suggest, self.changed, self.log = info, suggest, changed, log
        self.frame = ttk.Frame(parent)
        self.window = self.frame.winfo_toplevel()
        self.controls: dict[str, tuple] = {}  # setting -> (its tab, its widget or SliderRow)
        self.problems: dict[str, str] = {}    # what's wrong with which settings
        self.pitch_missing = [
            name for name, found in (
                ("Rubber Band CLI", shutil.which("rubberband")),
                ("librosa", importlib.util.find_spec("librosa")),
            ) if found is None
        ]
        self.have_ln = importlib.util.find_spec("pyloudnorm") is not None
        self.have_scipy = importlib.util.find_spec("scipy") is not None

        # The form's variable for each setting. Numbers are text, so they can be blank (off).
        self.vars = {
            field.name: (tk.BooleanVar if isinstance(field.default, bool) else tk.StringVar)(
                self.window) for field in fields(Settings) if field.name != "dry_run"}
        self.normalize = tk.BooleanVar(self.window)  # whether normalize_lufs is on
        self.v_preset = tk.StringVar(self.window)
        self.limits_naming = NOTE_NAMING  # what Min and Max note are written in

        self.frame.rowconfigure(1, weight=1)
        self._build_presets().grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.notebook = ttk.Notebook(self.frame)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        for title, build in (("Detect", self._build_detect_tab), ("Slice", self._build_slice_tab),
                             ("Level", self._build_level_tab), ("Pitch", self._build_pitch_tab),
                             ("Export", self._build_export_tab)):
            tab = ttk.Frame(self.notebook, padding=(8, 6))
            tab.columnconfigure(1, weight=1)
            self.notebook.add(tab, text=title)
            build(tab)
        self.window.update_idletasks()  # which works out how wide the settings are
        info.build(self.frame, self.notebook.winfo_reqwidth() - 24).grid(
            row=2, column=0, sticky="ew", pady=(8, 0))

        self.start_from()
        for toggle in (self.normalize, self.vars["compress"], self.vars["pitch_correct"]):
            toggle.trace_add("write", self._sync_states)
        self._sync_states()
        for var in (*self.vars.values(), self.normalize):
            var.trace_add("write", lambda *_: self.changed())

    # -- building the form
    def _build_presets(self):
        presets = self.ttk.Menubutton(self.frame, textvariable=self.v_preset)
        menu = self.tk.Menu(presets, tearoff=False)
        for name in STARTING_POINTS:
            menu.add_command(label=name, command=functools.partial(self.start_from, name))
        menu.add_separator()
        menu.add_command(label="Load preset…", command=self.load_preset)
        menu.add_command(label="Save preset…", command=self.save_preset)
        presets.configure(menu=menu)
        self.info.explain((presets,), "Presets", "Starting points for all of the settings below. "
                          "You can also save your own settings, and load them again later.")
        return presets

    def _slider(self, tab, name: str, low: float, high: float, step: float, unit="",
                label: str = "", **options) -> SliderRow:
        """Add a number setting to a tab."""
        label = label or setting_label(name)
        row = SliderRow(tab, label, self.vars[name], low, high, step, unit,
                        default=self._text_of(name, getattr(Settings(), name)), **options)
        self.controls[name] = tab, row
        self.info.explain(row.widgets, label, HELP[name])
        return row

    def _tick(self, tab, name: str, label: str, var=None):
        """Add an on/off setting to a tab."""
        box = self.ttk.Checkbutton(tab, text=label, variable=var or self.vars[name])
        box.grid(row=tab.grid_size()[1], column=0, columnspan=4, sticky="w", pady=1)
        self.controls[name] = tab, box
        self.info.explain((box,), label, HELP[name])
        return box

    def _choice(self, tab, name: str, choices: tuple[str, ...], label: str = "") -> None:
        """Add a setting with a few possible words to a tab."""
        label, row = label or setting_label(name), tab.grid_size()[1]
        text = self.ttk.Label(tab, text=label)
        text.grid(row=row, column=0, sticky="w", pady=1)
        box = self.ttk.Combobox(tab, values=choices, state="readonly", width=14,
                                textvariable=self.vars[name])
        box.grid(row=row, column=1, columnspan=3, sticky="w", pady=1)
        self.controls[name] = tab, box
        self.info.explain((text, box), label, HELP[name])

    def _radios(self, tab, name: str, choices: dict[str, str], indent: int = 0,
                **options) -> list:
        """Add a setting with two possible words to a tab, and a label for each."""
        buttons = []
        for value, label in choices.items():
            buttons.append(self.ttk.Radiobutton(tab, text=label, value=value,
                                                variable=self.vars[name], **options))
            buttons[-1].grid(row=tab.grid_size()[1], column=0, columnspan=4, sticky="w",
                             padx=(indent, 0), pady=1)
        self.controls[name] = tab, buttons[0]
        self.info.explain(buttons, setting_label(name), HELP[name])
        return buttons

    def _missing(self, tab, what: str) -> None:
        self.ttk.Label(tab, text=what, style="Dim.TLabel").grid(
            row=tab.grid_size()[1], column=0, columnspan=4, sticky="w")

    def _build_detect_tab(self, tab) -> None:
        slider, tick = functools.partial(self._slider, tab), functools.partial(self._tick, tab)
        slider("min_confidence", 0, 1, 0.05, "0–1", grain=0.01)
        slider("onset_threshold", 0.05, 0.95, 0.05, "0–1", grain=0.01)
        slider("frame_threshold", 0.05, 0.95, 0.05, "0–1", grain=0.01)
        slider("min_duration_s", 0, 1000, 10, "ms", bend=2)
        tick("audible_only", "Leave out overtones, rejoin split notes")
        tick("one_per_chord", "One slice per chord: its strongest note")
        notes = (lambda text: parse_note_name(text, self.naming),
                 lambda pitch: midi_to_note_name(pitch, self.naming))
        for name in ("min_note", "max_note"):
            slider(name, 21, 108, 1, off="any", notes=notes, suggest=self.suggest[name])
        slider("max_overlap", 0, 1, 0.05, "0–1", grain=0.01, off="off", suggest=lambda: "0.5")
        slider("merge_gap_ms", 0, 500, 5, "ms", bend=2, off="off", suggest=lambda: "50")

    def _build_slice_tab(self, tab) -> None:
        slider = functools.partial(self._slider, tab)
        slider("takes_per_pitch", 0, 12, 1, lambda text: "all" if text == "0" else "best")
        self._choice(tab, "rank_by", RANK_METRICS, "Rank takes by")
        self._tick(tab, "snap_edges", "Snap slice edges to note attacks")
        slider("pre_roll_ms", 0, 500, 5, "ms", grain=1, bend=2)
        slider("tail_ms", 0, 500, 5, "ms", grain=1, bend=2)
        slider("fade_in_ms", 0, 500, 1, "ms", bend=2)
        slider("fade_out_ms", 0, 500, 1, "ms", bend=2)
        self._choice(tab, "fade_curve", FADE_CURVES)

    def _build_level_tab(self, tab) -> None:
        slider, tick = functools.partial(self._slider, tab), functools.partial(self._tick, tab)
        slider("gate_threshold_db", -100, 0, 1, "dBFS", off="off",
               suggest=self.suggest["gate_threshold_db"])
        normalize = tick("normalize_lufs", "Loudness normalization", self.normalize)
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
        true_peak = tick("true_peak", "True peak (4× oversampled)")
        if not self.have_scipy:
            true_peak.state(["disabled"])
            self._missing(tab, "scipy not installed")

    def _build_pitch_tab(self, tab) -> None:
        correct = self._tick(tab, "pitch_correct", "Pitch correction (Rubber Band)")
        if self.pitch_missing:
            correct.state(["disabled"])
            self._missing(tab, " and ".join(self.pitch_missing) + " not found")
        self.pitch_widgets = [
            *self._radios(tab, "pitch_correct_stage", {
                "after": "After slicing (each slice)",
                "before": "Before slicing (whole recording)"}, indent=self.INDENT),
            self._slider(tab, "pitch_tolerance_cents", 0, 50, 1, "cents", "Tolerance",
                         indent=self.INDENT),
            self._slider(tab, "skip_bend_cents", 0, 1200, 10, "cents", "Skip bends ≥", bend=2,
                         off="off", suggest=lambda: "100", indent=self.INDENT),
        ]

    def _build_export_tab(self, tab) -> None:
        self._radios(tab, "note_naming", {
            "ableton": "Ableton note names (MIDI 60 = C3)",
            "standard": "Standard note names (MIDI 60 = C4)"}, command=self._rename_limits)
        self._choice(tab, "zone_mode", ("spread", "root"))
        self._choice(tab, "export_mode", EXPORT_MODES)
        self._slider(tab, "ampeg_release_s", 0, 5, 0.05, "s", "SFZ release", bend=2)
        for name, label in (("write_metadata", "Write metadata.csv"),
                            ("write_sampler_map", "Write sampler_map.json"),
                            ("write_sfz", "Write an .sfz instrument")):
            self._tick(tab, name, label)

    def _sync_states(self, *_) -> None:
        """Grey out the options of every step that is switched off."""
        for toggle, widgets in ((self.normalize, self.norm_widgets),
                                (self.vars["compress"], self.comp_widgets),
                                (self.vars["pitch_correct"], self.pitch_widgets)):
            for w in widgets:
                w.state(["!disabled" if toggle.get() else "disabled"])

    # -- filling and reading it
    @property
    def naming(self) -> str:
        return self.vars["note_naming"].get()

    @staticmethod
    def _text_of(name: str, value, naming: str = NOTE_NAMING):
        """What the variable of a setting holds for a value."""
        if name not in NUMBER_RULES:
            return value
        if value is None:
            return ""
        if name == "min_duration_s":  # shown in ms
            # Shift the decimal point as text, so seconds -> ms -> seconds is exact.
            return f"{Decimal(repr(value)).scaleb(3).normalize():f}"
        if name in ("min_note", "max_note"):
            return midi_to_note_name(value, naming)
        return format_number(value)

    def fill(self, settings: Settings) -> list[str]:
        """Show `settings`, switching off steps whose tool is missing (returns the
        warnings for those)."""
        s = replace(settings)
        warnings = drop_unavailable_steps(s)
        self.normalize.set(s.normalize_lufs is not None)
        s.normalize_lufs = settings.normalize_lufs
        if s.normalize_lufs is None:  # off: offer the default target for when it's switched on
            s.normalize_lufs = NORMALIZE_LUFS if NORMALIZE_LUFS is not None else -18.0
        self.vars["note_naming"].set(s.note_naming)  # first, as notes are shown by name
        self.limits_naming = s.note_naming
        for name, var in self.vars.items():
            var.set(self._text_of(name, getattr(s, name), s.note_naming))
        return warnings

    def _read_number(self, name: str):
        """The checked value of one text field (None if it's off)."""
        if name == "normalize_lufs" and not self.normalize.get():
            return None
        label, _lo, _hi, optional = NUMBER_RULES[name]
        text = self.vars[name].get().strip()
        if not text and optional and name != "normalize_lufs":
            return None
        if name in ("min_note", "max_note"):
            try:
                return parse_note_name(text, self.naming)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from None
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{label} must be a number") from None
        value = check_setting(name, value)
        if name == "min_duration_s":  # see _text_of
            value = float(Decimal(text).scaleb(-3))
        return value

    def read(self) -> tuple[Settings | None, dict[str, str]]:
        """Every setting in the form, or else what's wrong with which of them.

        Options of a switched-off step are kept (and checked) too, so presets
        remember them."""
        values, problems = {}, {}
        for name, var in self.vars.items():
            try:
                values[name] = self._read_number(name) if name in NUMBER_RULES else var.get()
            except ValueError as exc:
                step = self._switched_off_step(name)
                problems[name] = f"{exc} (switch on {step} to edit it)" if step else str(exc)
        if not problems:
            try:
                return settings_from_dict(values), {}
            except ValueError as exc:  # each is fine, but not together
                problems["min_note"] = str(exc)
        return None, problems

    def settings(self) -> Settings:
        """Every setting in the form; raises ValueError naming the first bad field."""
        settings, problems = self.read()
        if settings is None:
            raise ValueError(next(iter(problems.values())))
        return settings

    def _switched_off_step(self, name: str) -> str | None:
        """The step whose toggle currently greys out this field, if any."""
        if name == "max_gain_db" and not self.normalize.get():
            return "Loudness normalization"
        if name.startswith("comp_") and not self.vars["compress"].get():
            return "Compression"
        if name in ("pitch_tolerance_cents", "skip_bend_cents") and not self.vars[
                "pitch_correct"].get():
            return "Pitch correction"
        return None

    def _rename_limits(self) -> None:
        """Keep Min and Max note at the same notes when those get other names."""
        before, self.limits_naming = self.limits_naming, self.naming
        if before == self.naming:  # which was chosen already
            return
        for var in (self.vars["min_note"], self.vars["max_note"]):
            with contextlib.suppress(ValueError):
                if not var.get().strip().isdigit():
                    var.set(midi_to_note_name(parse_note_name(var.get(), before), self.naming))

    # -- after a change
    def refresh(self) -> Settings | None:
        """Say whether the preset has been changed, and point out what's wrong. Returns the
        settings if nothing is."""
        settings, problems = self.read()
        if problems:  # which may be because someone is still typing
            self.frame.after(600, self.mark_problems)
        elif self.problems:
            self.mark_problems()
        name, base = self.base
        self.v_preset.set(f"Preset: {name}" + ("" if settings == base else " (changed)"))
        return settings

    def mark_problems(self) -> None:
        """Point out what's wrong in the form, if anything."""
        self.problems = self.read()[1]
        for name, (_tab, control) in self.controls.items():
            if isinstance(control, SliderRow):
                control.mark(name in self.problems)
        self.info.problems = list(self.problems.values())
        self.info.show()

    def show(self, name: str) -> None:
        """Bring a setting into view, ready to be changed."""
        tab, control = self.controls[name]
        self.notebook.select(tab)
        (control.field if isinstance(control, SliderRow) else control).focus_set()

    # -- presets
    def start_from(self, name: str = next(iter(STARTING_POINTS)),
                   settings: Settings | None = None) -> list[str]:
        """Fill the form with these settings, or those of a starting point. Returns warnings."""
        warnings = self.fill(settings or Settings(**STARTING_POINTS[name]))
        self.base = name, self.read()[0]
        self.changed()
        return warnings

    def load_preset(self, path: Path | None = None) -> None:
        path = path or self.filedialog.askopenfilename(
            parent=self.window, title="Load preset", filetypes=PRESET_FILETYPES)
        if not path:
            return
        try:
            settings, warnings = read_preset(Path(path))
        except (ValueError, OSError) as exc:
            show_error(self.window, f"Couldn't load {Path(path).name}: {exc}")
            return
        warnings += self.start_from(Path(path).stem, settings)
        self.log(f"Loaded preset {path}")
        for w in warnings:
            self.log(f"Warning: {w}")

    def save_preset(self) -> None:
        try:
            settings = self.settings()
        except ValueError as exc:
            show_error(self.window, str(exc))
            return
        path = self.filedialog.asksaveasfilename(
            parent=self.window, title="Save preset", defaultextension=".json",
            filetypes=PRESET_FILETYPES)
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(asdict(settings), indent=2) + "\n", "utf-8")
        except OSError as exc:
            show_error(self.window, f"Couldn't save {Path(path).name}: {exc}")
            return
        self.base = Path(path).stem, settings
        self.changed()
        self.log(f"Saved preset {path}")
