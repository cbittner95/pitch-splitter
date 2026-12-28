"""The window: see PitchSplitterGUI."""

import contextlib
import copy
import functools
import importlib
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

from .. import detection, pipeline
from ..audio import expand_input
from ..export import unique_output_dir
from ..notes import midi_to_note_name
from ..pipeline import PICK_SLACK_S, Cancelled, choose_notes, cut_takes
from ..sections import Section, ignored_in, keep_only
from ..settings import OPTIONS, RAW_SETTINGS, Settings, drop_unavailable_steps
from ..takes import Take
from .note_map import NoteMap
from .recording import Plan, Recording, no_log, version_of
from .settings_panel import SettingsPanel
from .sounds import Sounds
from .style import set_style
from .texts import SLOW_SOUND, TIPS, count_of, describe_section, describe_take
from .threads import Threads
from .track import VIEWS, Track
from .widgets import InfoBox, TakeTable, show_error

AUDIO_FILETYPES = [
    ("Audio files", "*.wav *.aif *.aiff *.flac *.mp3 *.ogg *.oga *.opus "
                    "*.m4a *.aac *.wma *.mp4 *.WAV *.AIF *.AIFF *.FLAC *.MP3 *.M4A"),
    ("WAV / AIFF / FLAC", "*.wav *.aif *.aiff *.flac *.WAV *.AIF *.AIFF *.FLAC"),
    ("MP3 / OGG / Opus", "*.mp3 *.ogg *.oga *.opus *.MP3 *.OGG"),
    ("M4A / AAC / MP4", "*.m4a *.aac *.mp4 *.M4A *.AAC *.MP4"),
    ("All files", "*.*"),
]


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

    It brings its parts together: the SettingsPanel and its InfoBox, the NoteMap, two
    TakeTables and the Sounds. Whatever takes time happens on other threads (see Threads):
    they report to the methods whose names start with _on_."""

    def __init__(self, root, prefill: Path | str | None = None):
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        self.tk, self.ttk, self.filedialog, self.messagebox = tk, ttk, filedialog, messagebox
        self.root = root
        self.threads = Threads()
        self.closing = False                 # close the window once they're done
        self.refresh_due = False
        self.typing: str | None = None       # looks for the files once someone stops typing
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
        self.view = "all"                    # one of VIEWS, for when there is a plan
        self.track = Track(None, [])         # what the picture shows
        self.waiting_look: tuple | None = None
        self.latest_look: tuple | None = None
        self.look_started = 0.0
        self.leaving = threading.Event()     # tells the look at it to stop
        self.takes: dict[tuple, Take] = {}   # by key
        self.selected: tuple | None = None   # the key of the selected one
        self.picks: dict[Path, dict[tuple[int, float], bool]] = {}  # see choose_notes()
        self.wishes: dict[tuple[int, float], bool] = {}  # see toggle()
        self.sections: dict[Path, tuple[Section, ...]] = {}  # the ignored ones of each file
        self.marked: Section | None = None   # one of those, or a part that may become one
        # What there was before each change of a file's picks and sections, and what has
        # been undone: see _remember()
        self.past: dict[Path, list[tuple]] = {}
        self.undone: dict[Path, list[tuple]] = {}

        self.temp = tempfile.TemporaryDirectory(prefix="pitch-splitter-",
                                                ignore_cleanup_errors=True)
        self.sounds = Sounds(self.threads, Path(self.temp.name), self.log, self._show_sound)
        self.heard: tuple | None = None      # what was selected for the latest sound
        if self.sounds.why_spare:
            self.log(f"{SLOW_SOUND} ({self.sounds.why_spare})")

        root.withdraw()  # until it's complete and has its size
        root.title("Pitch Splitter")
        self.tick_boxes, self.gray_boxes = set_style(root)
        self.info = InfoBox(root, "The picture", TIPS)
        text = functools.partial(tk.StringVar, root)
        flag = functools.partial(tk.BooleanVar, root)
        self.v_inputs = text(value=str(prefill) if prefill else "")
        self.v_output, self.v_destination = text(), text()
        self.v_status = text(value="Ready")
        self.v_about, self.v_details = text(), text()
        self.v_live, self.v_play, self.v_processed = (flag(value=True) for _ in range(3))

        frm = ttk.Frame(root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(1, weight=1)
        self._build_files(frm).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.panel = SettingsPanel(
            frm, self.info, {**dict.fromkeys(("min_note", "fill_low"),
                                             lambda: self._edge_note(min, 21)),
                             **dict.fromkeys(("max_note", "fill_high"),
                                             lambda: self._edge_note(max, 108)),
                             "gate_threshold_db": self._gate_to_try}, self._changed, self.log)
        self.panel.frame.grid(row=1, column=0, sticky="ns", padx=(0, 10))
        self._build_picture(frm).grid(row=1, column=1, sticky="nsew")
        self._build_run_controls(frm).grid(row=2, column=0, columnspan=2, sticky="ew",
                                           pady=(8, 0))
        self._bind_keys()
        self.can_drop = self._accept_drops(frm)

        self.v_output.trace_add("write", self._changed)
        self.v_inputs.trace_add("write", self._inputs_changed)
        self._find_files()

        root.update_idletasks()  # which works out how much space everything needs
        width, height = root.winfo_screenwidth() - 40, root.winfo_screenheight() - 80
        needed = root.winfo_reqwidth(), root.winfo_reqheight()
        root.minsize(min(needed[0], width), min(needed[1], height))
        root.geometry(f"{min(max(1360, needed[0]), width)}x{min(max(800, needed[1]), height)}")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Destroy>", self._clean_up, add="+")
        root.deiconify()
        root.after(100, self._poll)

    # -- building the window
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
        self.info.explain((self.live_box,), "Live preview", (
            "Looks for notes as soon as you choose a file, and shows what every change of the "
            "settings does. The first look takes a while with long recordings, but a run doesn't "
            "have to repeat it."))
        panes = ttk.PanedWindow(view, orient="vertical")
        panes.grid(row=1, column=0, sticky="nsew")
        self.map = NoteMap(panes, self.select, self.toggle, self.listen, self.mark,
                           self.move_section)
        self.view_box = ttk.Combobox(head, state="readonly", width=17,
                                     values=list(VIEWS.values()))
        self.view_box.current(0)
        self.view_box.bind("<<ComboboxSelected>>", lambda _event: self.switch_view(
            list(VIEWS)[self.view_box.current()]))
        self.view_box.grid(row=0, column=3, padx=(0, 8))
        self.info.explain((self.view_box,), "What to show and play", (
            "The recording as it is, or silent wherever there's no slice. Or nothing but the "
            "slices, one after another by pitch: with processing, or without."))
        for column, (text, factor) in enumerate((("−", 1.5), ("+", 1 / 1.5), ("Fit", math.inf)), 4):
            button = ttk.Button(head, text=text, width=3,
                                command=functools.partial(self.map.zoom, factor))
            button.grid(row=0, column=column, padx=(2, 0))
            self.info.explain((button,), "Zoom", "The mouse wheel zooms too, at the pointer. "
                              "Fit shows everything.")
        lower = ttk.Frame(panes)
        lower.columnconfigure(0, weight=1)
        lower.rowconfigure(1, weight=1)
        panes.add(self.map.frame, weight=4)
        panes.add(lower, weight=1)
        self._build_note_controls(lower).grid(row=0, column=0, sticky="ew", pady=6)

        self.tables = ttk.Notebook(lower)
        self.tables.grid(row=1, column=0, sticky="nsew")
        self.slice_table, self.other_table = (
            TakeTable(self.tables, columns,
                      {**self.tick_boxes, "filled": self.gray_boxes[True]},
                      self.select, self.toggle)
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
                ("Undo changes", 12, self._forget_changes))]
        # These take the place of the two for a note while a part of the recording is marked.
        self.ignore_btn, self.keep_btn, self.switch_btn, self.remove_btn = [
            ttk.Button(strip, command=command, width=width, text=text)
            for text, width, command in (
                ("Ignore", 9, self.ignore_marked), ("Keep only this", 12, self.keep_marked),
                ("Switch off", 9, self.switch_section), ("Remove", 12, self.remove_section))]
        for column, button, title, about in (
                (1, self.ignore_btn, "Ignore", "Makes no slices from the marked part. The "
                 "recording itself is never changed, and you can change your mind at any time."),
                (2, self.keep_btn, "Keep only this", "Trims the recording: ignores everything "
                 "before and after the marked part. The recording itself is never changed."),
                (1, self.switch_btn, "Switch off, or on", "Makes slices from this section again, "
                 "but remembers it, so that you can compare or change your mind."),
                (2, self.remove_btn, "Remove", "Forgets this section, so that the notes in it "
                 "can become slices again.")):
            button.grid(row=0, column=column, padx=(0, 6))
            button.grid_remove()
            self.info.explain((button,), title, about)
        for column, (button, title, about) in enumerate(zip(
                buttons, ("Play", "Leave out, or add", "Show setting", "Undo changes"), (
                    "Plays the selected note, or else what the picture shows, from its left "
                    "edge on. The space bar does the same.",
                    "Changes whether the selected note becomes a slice, whatever the settings "
                    "say. A double click does the same, and so does the Delete key.",
                    "Goes to the setting, or the ignored section, that leaves this note out.",
                    "Forgets which notes of this recording you added or left out, and all its "
                    f"ignored sections. {'Command' if self.map.on_a_mac else 'Ctrl'}+Z only takes "
                    "back the latest change."))):
            button.grid(row=0, column=column, padx=(0, 6))
            if button is self.play_btn and self.sounds.why_spare:
                about = f"{about} {SLOW_SOUND}"
            self.info.explain((button,), title, about)
        for column, (text, var, about) in enumerate((
                ("Play on click", self.v_play, "Plays a note as soon as you select it."),
                ("With processing", self.v_processed, "Plays notes the way a run would write "
                 "them, with the settings under Level and Pitch. Turn this off to hear the "
                 "recording itself. Switching it plays the selected note again, so that you can "
                 "compare.")), 5):
            box = ttk.Checkbutton(strip, text=text, variable=var,
                                  command=self._compare if var is self.v_processed else "")
            box.grid(row=0, column=column, padx=(8, 0))
            self.info.explain((box,), text, about)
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
        self.info.explain((self.run_btn,), "Export", (
            "Writes the slices of every input file to a new folder. The shortcut is "
            f"{'Command' if self.map.on_a_mac else 'Ctrl'}+Return."))
        self.info.explain((self.preview_btn,), "Preview", (
            "Lists the slices of every input file in the log, without writing anything."))
        return bar

    def _bind_keys(self) -> None:
        if self.root.tk.call("tk", "windowingsystem") == "x11":
            # Tk still follows Emacs there: it would go to the start of a field.
            self.root.event_delete("<<LineStart>>", "<Control-a>")
            self.root.event_add("<<SelectAll>>", "<Control-a>")
        control = "Command" if self.map.on_a_mac else "Control"
        for key, action in ((f"<{control}-o>", self.pick_files),
                            (f"<{control}-s>", self.panel.save_preset),
                            (f"<{control}-Return>", self.run), ("<Escape>", self._escape)):
            self.root.bind(key, lambda _event, action=action: action())
        for key, action in (("z", self.undo), ("Z", self.redo), ("Shift-z", self.redo),
                            ("y", self.redo)):
            self.root.bind(f"<{control}-{key}>", functools.partial(self._undo_key, action))
        self.root.bind("<space>", self._space_key)
        self.root.bind_class("TSpinbox", "<space>", self._space_key)  # it's of no use in there
        self.root.bind("<FocusIn>", self._come_back, add="+")
        # Don't leave the text highlighted after a choice from a list
        self.root.bind_class("TCombobox", "<<ComboboxSelected>>",
                             lambda event: event.widget.selection_clear(), add="+")
        for widget in (self.map.canvas, self.slice_table.tree, self.other_table.tree):
            for key in ("<Return>", "<Delete>", "<BackSpace>"):
                widget.bind(key, functools.partial(self._change_selected, key != "<Return>"))
            # Otherwise this would count as <Return> too.
            widget.bind(f"<{control}-Return>", lambda _event: None)

    def _space_key(self, event) -> str | None:
        """Play or stop, unless the space bar has another job where it was pressed."""
        if event.widget.winfo_class() in ("TEntry", "TCombobox", "TButton", "TCheckbutton",
                                          "TRadiobutton", "TMenubutton"):
            return None
        self.play_or_stop()
        return "break"

    def _undo_key(self, action, event) -> None:
        """Undo or redo, but not while typing: that would seem to be about the text."""
        if event.widget.winfo_class() not in ("TEntry", "TCombobox", "TSpinbox", "TScale"):
            action()

    def _escape(self) -> None:
        if self.sounds.busy:
            self.sounds.stop()
        else:
            self.mark(None)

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
            self.sounds.stop()
            self._stop_looking()
            self.shown, self.recording, self.plan, self.trouble = path, None, None, ""
            self.wishes.clear()
            self.marked = None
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
        settings = self.panel.refresh()
        self.settings = settings or self.settings
        self._describe_run()
        if settings:
            self._keep_up()
        if settings and self.shown and self.v_live.get():
            picks = dict(self.picks.get(self.shown, {}))
            ignored = ignored_in(self.sections.get(self.shown, ()))
            look = self.shown, version_of(self.shown), picks, ignored, {
                name: getattr(settings, name) for name, option in OPTIONS.items()
                if not option.same_slices}
            if look != self.latest_look:
                self.latest_look = look
                self.waiting_look = self.shown, settings, picks, ignored
                self._next_job()

    def _look(self, path: Path, settings: Settings, picks: dict, ignored: list) -> None:
        """Find out what a run would make of a file (on the job thread)."""
        def progress(fraction: float) -> None:
            if self.leaving.is_set():
                raise Cancelled
            self.threads.tell(self._on_listening, path, fraction)

        try:
            recording = self.recording
            if not recording or (recording.path, recording.version) != (path, version_of(path)):
                recording = Recording(path, Path(self.temp.name))
                self.threads.tell(self._on_recording, recording)
            progress(0.0)
            notes = detection.detect_notes(recording.analysis_path, settings, progress)
            choice = choose_notes(notes, recording.listener, settings, no_log, no_log, picks,
                                  ignored)
            self.threads.tell(self._on_plan, Plan(recording, picks, choice, *cut_takes(
                choice, recording.audio, recording.sr, settings, no_log)))
        except Cancelled:
            pass
        except ImportError as exc:
            self.threads.tell(self._on_trouble, path, "Can't look for notes without basic-pitch: "
                              f"{exc}. See the README for how to install it.")
        except Exception as exc:
            self.threads.tell(self._on_trouble, path, str(exc) or type(exc).__name__)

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
            self.sounds.stop()
            self.recording, self.plan = recording, None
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
        self.takes = {take.key: take for take in (*slices, *others)}
        if self.selected not in self.takes:
            self.selected = None
        before, self.track = self.track, Track(self.recording, [*slices, *others],
                                               self.view if plan else "all")
        self.map.show(self.track, self.panel.naming, self.selected)
        self.map.show_sections(self.sections.get(self.shown, ()), self.marked)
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
            about.append(count_of(sum(not take.shift for take in self.takes.values()), "note"))
            if plan.choice.keys:
                about.append("Key: " + (plan.choice.keys[0] if plan.choice.key_is_clear
                                        else " or ".join(plan.choice.keys) + "?"))
        if self.recording:  # last, as there isn't always room for all of it
            about.append(str(self.recording))
        self.v_about.set("  ·  ".join(about))
        self.root.title(" – ".join(("Pitch Splitter", *([self.shown.name] if self.shown else []))))
        self.view_box.state(["!disabled" if self.v_live.get() else "disabled"])
        self._describe_choice()
        self._describe_run()
        if not self._keep_up() and self.track.view != before.view:
            self.sounds.stop()

    def switch_view(self, view: str) -> None:
        """Show and play the recording in another way: see VIEWS."""
        self.view_box.current(list(VIEWS).index(view))
        self.map.canvas.focus_set()  # so that the space bar plays it
        if view != self.view:
            self.view = view
            self.select(None)  # or else Play would only play that note
            self._show_all()

    def _message(self) -> tuple:
        """What the picture says when there are no notes in it, and what a click there does."""
        if not self.shown:
            return (self.no_files or ("Drop audio files here, or click to choose them"
                                      if self.can_drop else "Click here to choose audio files"),
                    self.pick_files)
        if self.trouble:
            return self.trouble, None
        if self.plan and self.takes:
            return ("None of the notes is a slice. Click here to see them all.",
                    functools.partial(self.switch_view, "all"))
        if self.plan:
            return "No notes found. Lower thresholds find more.", None
        if not self.v_live.get():
            return "Live preview is off. Click here to turn it on.", self.live_box.invoke
        return "Listening for notes…" if self.recording else "Reading the file…", None

    def _edge_note(self, pick, otherwise: int) -> str:
        """The lowest or highest slice's note, where Min or Max note makes no difference yet."""
        pitches = [take.pitch for take in self.takes.values()
                   if not take.left_out and not take.shift]
        return midi_to_note_name(pick(pitches, default=otherwise), self.panel.naming)

    def _gate_to_try(self) -> str:
        """10 dB above the recording's quietest parts, which are mostly noise."""
        quietest = self.recording.quietest_db if self.recording else -math.inf
        return str(round(min(-20, max(-90, quietest + 10)))) if quietest > -math.inf else "-60"

    # -- the selected note
    def select(self, take: Take | None) -> None:
        """Select a note everywhere, and play it."""
        self.selected, self.marked = take.key if take else None, None
        self.map.show_sections(self.sections.get(self.shown, ()), None)
        self.map.highlight(self.selected)
        listed = [table.highlight(self.selected) for table in (self.slice_table, self.other_table)]
        current = self.tables.index("current")
        if True in listed and current < 2 and not listed[current]:  # leave the log in view
            self.tables.select(listed.index(True))
        self._describe_choice()
        if take and self.v_play.get():
            self._hear(take)

    def toggle(self, take: Take) -> None:
        """Make a slice of a note, or leave it out, whatever the settings say. (Notes that are
        filled in are up to the settings and the other slices, and in ignored sections there
        are no slices.)"""
        if take.shift or take.left_out == "ignored":
            return
        self._remember()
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

    def _change_selected(self, delete: bool, _event=None) -> None:
        """Do what Return or Delete does to whatever is selected."""
        if not self.marked:
            self._toggle_selected()
        elif self.marked not in self.sections.get(self.shown, ()):
            self.ignore_marked()
        elif delete:
            self.remove_section()
        else:
            self.switch_section()

    def _show_reason(self) -> None:
        take = self.takes[self.selected]
        if take.left_out == "ignored":
            section = next((section for section in self.sections.get(self.shown, ())
                            if section.on and section.start <= take.source[1] < section.end), None)
            if section:
                if self.track.lined_up:
                    self.switch_view("all")
                self.mark(section)
                if section.end < self.map.left or section.start > self.map.right:
                    self.map.look_at(section.start, self.map.right - self.map.left)
        else:
            self.panel.show(take.left_out)

    # -- ignored sections, and undoing changes
    def mark(self, section: Section | None) -> None:
        """Select a section, or a part of the recording that may become one."""
        self.select(None)
        self.marked = section
        self.map.show_sections(self.sections.get(self.shown, ()), section)
        self._describe_choice()

    def _set_sections(self, sections, marked: Section | None = None) -> None:
        self._remember()
        self.sections[self.shown] = tuple(sorted(
            set(sections), key=lambda section: (section.start, section.end, section.on)))
        self.mark(marked)
        self._changed()

    def _replace_section(self, old: Section, *new: Section) -> None:
        self._set_sections([*(section for section in self.sections[self.shown]
                              if section != old), *new], next(iter(new), None))

    def ignore_marked(self) -> None:
        self._set_sections([*self.sections.get(self.shown, ()), self.marked], self.marked)

    def keep_marked(self) -> None:
        self._set_sections(keep_only(self.sections.get(self.shown, ()), self.marked.start,
                                     self.marked.end, self.recording.duration))

    def move_section(self, section: Section, new: Section) -> None:
        self._replace_section(section, new)

    def switch_section(self) -> None:
        self._replace_section(self.marked, replace(self.marked, on=not self.marked.on))

    def remove_section(self) -> None:
        self._replace_section(self.marked)

    def _changes(self) -> tuple:
        """What the user has changed about the shown file."""
        return dict(self.picks.get(self.shown, {})), self.sections.get(self.shown, ())

    def _remember(self) -> None:
        """Make it possible to undo the change that comes next."""
        self.past.setdefault(self.shown, []).append(self._changes())
        self.undone.pop(self.shown, None)

    def _bring_back(self, changes: tuple) -> None:
        for kind, content in zip((self.picks, self.sections), changes):
            kind.pop(self.shown, None)
            if content:
                kind[self.shown] = content
        self.wishes.clear()
        self.latest_look = None
        self.mark(None)
        self._changed()

    def undo(self) -> None:
        if self.past.get(self.shown):
            self.undone.setdefault(self.shown, []).append(self._changes())
            self._bring_back(self.past[self.shown].pop())

    def redo(self) -> None:
        if self.undone.get(self.shown):
            self.past.setdefault(self.shown, []).append(self._changes())
            self._bring_back(self.undone[self.shown].pop())

    def _forget_changes(self) -> None:
        self._remember()
        self._bring_back(({}, ()))

    def _describe_choice(self) -> None:
        """Say what's known about the selected note or part, and offer what can be done
        with it."""
        take = self.takes.get(self.selected)
        known = self.marked in self.sections.get(self.shown, ())
        for buttons, fitting in (((self.toggle_btn, self.why_btn), not self.marked),
                                 ((self.ignore_btn, self.keep_btn), self.marked and not known),
                                 ((self.switch_btn, self.remove_btn), known)):
            for button in buttons:
                button.grid() if fitting else button.grid_remove()
        playable = take or self.track.duration or self.sounds.busy
        for button, possible in ((self.play_btn, playable),
                                 (self.toggle_btn, take and not take.shift
                                  and take.left_out != "ignored"),
                                 (self.why_btn, take and (take.left_out == "ignored" or
                                                         take.left_out in self.panel.controls)),
                                 (self.undo_btn, any(self._changes()))):
            button.state(["!disabled" if possible else "disabled"])
        self.play_btn.configure(text="Stop" if self.sounds.busy else "Play")
        self.toggle_btn.configure(text="Add" if take and take.left_out else "Leave out")
        self.switch_btn.configure(
            text="Switch on" if self.marked and not self.marked.on else "Switch off")
        about = (describe_section(self.marked, known) if self.marked
                 else describe_take(take, self.recording.sr) if take
                 else "Select a note to see why it is a slice, or why it isn't." if self.takes
                 else "")
        self.v_details.set(f"{about}\n{self.sounds.note if self.heard == self.selected else ''}")

    # -- sounds
    def play_or_stop(self) -> None:
        if self.sounds.busy:
            self.sounds.stop()
        elif self.selected:
            self._hear(self.takes[self.selected])
        elif self.marked:
            self._hear(None, self.marked.start, self.marked.end)
        elif self.track.duration:
            self.listen(self.map.left)

    def listen(self, start: float) -> None:
        """Play what the picture shows, from a moment on."""
        self._hear(None, start)

    def _hear(self, take: Take | None, start: float = 0.0, end: float = math.inf) -> None:
        """Play a take, or what the picture shows from `start` to `end`, as soon as it's
        ready."""
        self.heard = self.selected
        self.sounds.play(self.track, take, start, self._sound_settings(), end)

    def _sound_settings(self) -> Settings:
        if not self.v_processed.get():
            return Settings(**RAW_SETTINGS)
        return self.panel.read()[0] or self.settings  # those before a mistake

    def _keep_up(self) -> bool:
        """Have what's playing follow the settings and the picture. Returns False if the moment
        that's playing isn't in the picture any more: then the old sound goes on."""
        if self.sounds.spot:
            return self.sounds.go_on(self.track, None, self._sound_settings())
        take = self.takes.get(self.heard)
        return bool(take and self.sounds.go_on(self.track, take, self._sound_settings()))

    def _compare(self) -> None:
        """Let the user hear the difference that processing makes."""
        if self.sounds.spot:
            self._keep_up()
        elif self.selected and (self.v_play.get() or self.sounds.busy):
            self._hear(self.takes[self.selected])

    def _show_sound(self) -> None:
        """Show that a sound has started or ended, and what there is to say about it."""
        if not self.sounds.playing:
            self.map.move_playhead(None)
        self._describe_choice()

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
            settings = replace(self.panel.settings(), dry_run=dry_run)
        except (ValueError, OSError) as exc:
            show_error(self.root, str(exc))
            self.panel.mark_problems()
            if self.panel.problems:
                self.panel.show(next(iter(self.panel.problems)))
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
        self.waiting_run = files, output, settings, copy.deepcopy(self.picks), {
            path: ignored_in(sections) for path, sections in self.sections.items()}
        self._next_job()

    def stop(self):
        """Ask the worker to stop. It finishes its current step first, such as one
        slice or one Rubber Band run."""
        if self.running:
            self.stopping.set()
            self.stop_btn.state(["disabled"])
            self.v_status.set("Stopping…")

    def _work(self, files: list[Path], output: str, settings: Settings, picks: dict,
              ignored: dict):
        """Process the files (on the job thread)."""
        summaries, failures, stopped = [], 0, False

        def progress(fraction: float) -> None:
            if self.stopping.is_set():
                raise Cancelled
            self.threads.tell(self._on_progress, (n + fraction) / len(files))

        try:
            for w in drop_unavailable_steps(settings):
                self.log(f"Warning: {w}")
            for n, path in enumerate(files):
                self.log(f"\n=== [{n + 1}/{len(files)}] {path.name} ===")
                try:
                    progress(0.0)
                    parent = Path(output).expanduser() if output else path.parent
                    summaries.append(pipeline.process(
                        path, parent, settings, log=self.log, progress=progress,
                        picks=picks.get(path), ignored=ignored.get(path, ())))
                except Cancelled:
                    stopped = True
                    break
                except Exception as exc:
                    failures += 1
                    self.log(f"ERROR processing {path.name}: {type(exc).__name__}: {exc}")
        finally:
            self.threads.tell(self._on_done, settings.dry_run, summaries, failures, stopped)

    def _on_progress(self, fraction: float) -> None:
        self.progress["value"] = fraction

    def _on_done(self, dry_run: bool, summaries: list[dict], failures: int, stopped: bool):
        self.running = False
        if dry_run:
            count = sum(len(summary["slices"]) for summary in summaries)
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
            show_error(self.root, f"Couldn't open {target}: {exc}")

    # -- threads
    def warm_up(self) -> None:
        """Load basic-pitch while the user is still choosing files, as that takes seconds."""
        def load():
            with contextlib.suppress(Exception):  # the first look will tell what's wrong
                importlib.import_module("basic_pitch.inference")
        self.threads.start("warm-up", load)

    def _next_job(self) -> None:
        """Give the job thread something to do if it's free. A run comes first."""
        if "job" in self.threads.busy or self.closing:
            return
        if self.waiting_run:
            run, self.waiting_run = self.waiting_run, None
            self.threads.start("job", self._work, *run, then=self._job_ended)
        elif self.waiting_look:
            look, self.waiting_look = self.waiting_look, None
            self.leaving.clear()
            self.look_started = time.monotonic()
            self.threads.start("job", self._look, *look, then=self._job_ended)

    def _job_ended(self) -> None:
        self._next_job()
        self._changed()  # a run may have interrupted a look, or have written a folder

    def _poll(self):
        if self.closing and not self.threads.busy:
            self.root.destroy()
            return
        self.root.after(25 if self.threads.busy or self.sounds.playing else 100, self._poll)
        self.threads.deliver()
        if self.sounds.playing:
            spot = self.sounds.follow()
            self.map.move_playhead(spot and self.track.find(spot))
        self.sounds.rest()

    def log(self, msg) -> None:
        """Safe to call from any thread."""
        self.threads.tell(self._on_log, str(msg))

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
        self.sounds.stop()
        if not self.threads.busy:
            self.root.destroy()

    def _clean_up(self, event) -> None:
        """The window is gone, and so should be everything that belongs to it."""
        if event.widget is self.root:
            self._stop_looking()
            self.stopping.set()
            self.sounds.player.quit()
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
        root.after_idle(gui.panel.load_preset, preset)
    root.mainloop()
    return 0
