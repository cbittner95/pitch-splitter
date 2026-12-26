"""The settings in the window."""

import contextlib
import functools
import json
import math
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path

from ..config import NORMALIZE_LUFS, NOTE_NAMING
from ..notes import midi_to_note_name, parse_note_name
from ..settings import (
    NOTE_LIMITS,
    NOTE_RANGES,
    OPTIONS,
    RAW_SETTINGS,
    TOOLS,
    Option,
    Settings,
    check_setting,
    drop_unavailable_steps,
    is_backwards,
    missing_tools,
    read_preset,
    setting_label,
    settings_from_dict,
)
from .texts import format_number
from .widgets import InfoBox, SliderRow, show_error

# Which settings are on which tab, from top to bottom
TABS = {
    "Detect": ("min_confidence", "onset_threshold", "frame_threshold", "min_duration_s",
               "audible_only", "one_per_chord", "min_note", "max_note", "max_overlap",
               "merge_gap_ms"),
    "Slice": ("takes_per_pitch", "rank_by", "snap_edges", "pre_roll_ms", "tail_ms", "fade_in_ms",
              "fade_out_ms", "fade_curve"),
    "Level": ("gate_threshold_db", "normalize_lufs", "max_gain_db", "compress",
              "comp_threshold_db", "comp_ratio", "comp_attack_ms", "comp_release_ms",
              "comp_makeup_db", "peak_ceiling_db", "true_peak"),
    "Pitch": ("pitch_correct", "pitch_correct_stage", "pitch_tolerance_cents", "skip_bend_cents",
              "fill_missing", "fill_range", "fill_low", "fill_high", "fill_max_shift"),
    "Export": ("note_naming", "zone_mode", "export_mode", "ampeg_release_s", "write_metadata",
               "write_sampler_map", "write_sfz"),
}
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

    def __init__(self, parent, info: InfoBox, suggest: dict, changed, log):
        import tkinter as tk
        from tkinter import filedialog, ttk
        self.tk, self.ttk, self.filedialog = tk, ttk, filedialog
        self.info, self.suggest, self.changed, self.log = info, suggest, changed, log
        self.frame = ttk.Frame(parent)
        self.window = self.frame.winfo_toplevel()
        self.controls: dict[str, tuple] = {}  # setting -> (its tab, its widget or SliderRow)
        self.parts: dict[str, list] = {}      # step -> the controls of what's part of it
        self.problems: dict[str, str] = {}    # what's wrong with which settings

        # The form's variable for each setting. Numbers are text, so they can be blank (off).
        self.vars = {name: (tk.BooleanVar if option.kind is bool else tk.StringVar)(self.window)
                     for name, option in OPTIONS.items()}
        self.normalize = tk.BooleanVar(self.window)  # whether normalize_lufs is on
        self.v_preset = tk.StringVar(self.window)
        self.limits_naming = NOTE_NAMING  # what settings that are notes are written in

        self.frame.rowconfigure(1, weight=1)
        self._build_presets().grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.notebook = ttk.Notebook(self.frame)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        for title, names in TABS.items():
            tab = ttk.Frame(self.notebook, padding=(8, 6))
            tab.columnconfigure(1, weight=1)
            self.notebook.add(tab, text=title)
            for name in names:
                self._add(tab, name)
        self.window.update_idletasks()  # which works out how wide the settings are
        info.build(self.frame, self.notebook.winfo_reqwidth() - 24).grid(
            row=2, column=0, sticky="ew", pady=(8, 0))

        self.vars["note_naming"].trace_add("write", self._rename_limits)
        self.start_from()
        for step in self.parts:
            self.switch(step).trace_add("write", self._sync_states)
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

    def _add(self, tab, name: str) -> None:
        """Add a setting to a tab, with the kind of control that suits it."""
        option = OPTIONS[name]
        indent = 20 if option.part_of else 0  # below the tick box of that step
        if name == "normalize_lufs":  # a number, but with a tick box of its own to switch it off
            self._tick(tab, name, option.step, self.normalize)
        if option.slider:
            controls = [self._slider(tab, name, option, indent)]
        elif option.kind is bool:
            controls = [self._tick(tab, name, option.label, self.vars[name], indent)]
        elif isinstance(option.choices, dict):
            controls = self._radios(tab, name, option, indent)
        else:
            controls = [self._list(tab, name, option, indent)]
        self.controls[name] = tab, controls[0]
        if option.part_of:
            self.parts.setdefault(option.part_of, []).extend(controls)

    def _slider(self, tab, name: str, option: Option, indent: int) -> SliderRow:
        notes = None
        if name in NOTE_LIMITS:
            notes = (lambda text: parse_note_name(text, self.naming),
                     lambda pitch: midi_to_note_name(pitch, self.naming))
        row = SliderRow(
            tab, option.label, self.vars[name], option.slider,
            default=lambda: self._text_of(name, getattr(Settings(), name), self.naming),
            suggest=self.suggest.get(name), notes=notes, indent=indent)
        self.info.explain(row.widgets, option.label, option.info)
        return row

    def _tick(self, tab, name: str, label: str, var, indent: int = 0):
        """Add a tick box, and below it, which tools are missing for this setting."""
        box = self.ttk.Checkbutton(tab, text=label, variable=var)
        box.grid(row=tab.grid_size()[1], column=0, columnspan=4, sticky="w", padx=(indent, 0),
                 pady=1)
        self.info.explain((box,), label, OPTIONS[name].info)
        missing = ", ".join(TOOLS[tool][0] for tool in missing_tools(name))
        if missing:
            box.state(["disabled"])
            self.ttk.Label(tab, text=missing, style="Dim.TLabel").grid(
                row=tab.grid_size()[1], column=0, columnspan=4, sticky="w")
        return box

    def _list(self, tab, name: str, option: Option, indent: int):
        row = tab.grid_size()[1]
        text = self.ttk.Label(tab, text=option.label)
        text.grid(row=row, column=0, sticky="w", padx=(indent, 0), pady=1)
        box = self.ttk.Combobox(tab, values=option.choices, state="readonly", width=14,
                                textvariable=self.vars[name])
        box.grid(row=row, column=1, columnspan=3, sticky="w", pady=1)
        self.info.explain((text, box), option.label, option.info)
        return box

    def _radios(self, tab, name: str, option: Option, indent: int) -> list:
        buttons = []
        for value, label in option.choices.items():
            buttons.append(self.ttk.Radiobutton(tab, text=label, value=value,
                                                variable=self.vars[name]))
            buttons[-1].grid(row=tab.grid_size()[1], column=0, columnspan=4, sticky="w",
                             padx=(indent, 0), pady=1)
        self.info.explain(buttons, option.label, option.info)
        return buttons

    def switch(self, step: str):
        """The variable that says whether a step is on."""
        return self.normalize if step == "normalize_lufs" else self.vars[step]

    def _sync_states(self, *_) -> None:
        """Grey out what's part of a step that is switched off."""
        for step, controls in self.parts.items():
            for control in controls:
                control.state(["!disabled" if self.switch(step).get() else "disabled"])

    # -- filling and reading it
    @property
    def naming(self) -> str:
        return self.vars["note_naming"].get()

    @staticmethod
    def _text_of(name: str, value, naming: str = NOTE_NAMING):
        """What the variable of a setting holds for a value."""
        slider = OPTIONS[name].slider
        if not slider:
            return value
        if value is None:
            return ""
        if name in NOTE_LIMITS:
            return midi_to_note_name(value, naming)
        if slider.shift:
            # Shift the decimal point as text, so seconds -> ms -> seconds is exact.
            return f"{Decimal(repr(value)).scaleb(slider.shift).normalize():f}"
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
        for name, var in self.vars.items():
            var.set(self._text_of(name, getattr(s, name), s.note_naming))
        return warnings

    def _read_number(self, name: str):
        """The checked value of one text field (None if it's off)."""
        option, text = OPTIONS[name], self.vars[name].get().strip()
        if name == "normalize_lufs":
            if not self.normalize.get():
                return None
        elif not text and isinstance(None, option.kind):
            return None
        if name in NOTE_LIMITS:
            try:
                return parse_note_name(text, self.naming)
            except ValueError as exc:
                raise ValueError(f"{setting_label(name)}: {exc}") from None
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{setting_label(name)} must be a number") from None
        if option.slider.shift and math.isfinite(value):  # see _text_of
            value = float(Decimal(text).scaleb(-option.slider.shift))
        return check_setting(name, value)

    def read(self) -> tuple[Settings | None, dict[str, str]]:
        """Every setting in the form, or else what's wrong with which of them.

        Options of a switched-off step are kept (and checked) too, so presets
        remember them."""
        values, problems = {}, {}
        for name, var in self.vars.items():
            try:
                values[name] = self._read_number(name) if OPTIONS[name].slider else var.get()
            except ValueError as exc:
                problems[name] = str(exc)
                step = OPTIONS[name].part_of
                if step and not self.switch(step).get():
                    problems[name] += f" (switch on {OPTIONS[step].step} to edit it)"
        if not problems:
            try:
                return settings_from_dict(values), {}
            except ValueError as exc:  # each is fine, but not together
                problems[next(low for low, high in NOTE_RANGES
                              if is_backwards(values[low], values[high]))] = str(exc)
        return None, problems

    def settings(self) -> Settings:
        """Every setting in the form; raises ValueError naming the first bad field."""
        settings, problems = self.read()
        if settings is None:
            raise ValueError(next(iter(problems.values())))
        return settings

    def _rename_limits(self, *_) -> None:
        """Keep settings that are notes at the same notes when those get other names."""
        before, self.limits_naming = self.limits_naming, self.naming
        if before == self.naming:  # which was chosen already
            return
        for var in (self.vars[name] for name in NOTE_LIMITS):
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
