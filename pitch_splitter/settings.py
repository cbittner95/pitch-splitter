"""The settings: all there is to say about each of them, what values they may have, and presets."""

import importlib.util
import json
import math
import shutil
from collections.abc import Callable
from dataclasses import KW_ONLY, asdict, dataclass, field, fields, replace
from pathlib import Path

from . import config
from .notes import parse_note_name

UNCHANGED = object()  # see Option.raw
# Pairs of settings that are the lowest and the highest of some MIDI notes
NOTE_RANGES = (("min_note", "max_note"), ("fill_low", "fill_high"))
NOTE_LIMITS = tuple(name for pair in NOTE_RANGES for name in pair)  # these can be given by name


@dataclass(frozen=True)
class Slider:
    """How the window shows a number: a slider from `low` to `high`, and a field for typing any
    value within its limits."""
    low: float
    high: float
    step: float                            # of the arrows beside the field
    unit: str | Callable[[str], str] = ""  # what's behind the field; may depend on its text
    _: KW_ONLY
    grain: float | None = None             # what the slider rounds to, if it's not `step`
    bend: float = 1.0                      # over 1, small values get more room on the slider
    off: str = ""                          # the word for None, if that's allowed ...
    start: float | None = None             # ... and what it is when it's first switched on
    shift: int = 0                         # moves the decimal point: 3 shows seconds in ms


@dataclass(frozen=True)
class Option:
    """All there is to say about a setting. Its flag, its control in the window and the checks
    are made from this."""
    label: str                      # in the window
    _: KW_ONLY
    called: str                     # in messages (by default, its label)
    help: str                       # for --help, where {default} and {raw} stand for its values
    metavar: str | None = None      # what --help calls its value
    info: str                       # for the window's Info box
    low: float | None = None        # the limits of a number
    high: float | None = None
    slider: Slider | None = None    # how the window shows a number
    # The words that it can be. The window lists them, or shows their labels if they have any.
    choices: tuple[str, ...] | dict[str, str] = ()
    raw: object = UNCHANGED         # what it is with --raw
    leaves_out: str = ""            # what the picture's legend calls the notes it leaves out
    # Whether it makes no difference to which slices there are, or where they start and end.
    # (If so, the window needn't look for them again.)
    same_slices: bool = False
    # Some settings switch a step of the processing on and off. What says how to do that step
    # is part_of it. (Loudness normalization has one setting for both.)
    part_of: str = ""
    step: str                       # what messages call that step (by default, its label)
    needs: tuple[str, ...] = ()     # what must be installed for it: see TOOLS
    # These two come from the field in Settings:
    kind: object = None             # its type, such as int | None
    default: object = None


def option(default, label: str, **details):
    """A field of Settings, with all there is to say about it: see Option."""
    details = {"called": label, "step": label, **details}
    return field(default=default, metadata={"option": Option(label, **details)})


@dataclass
class Settings:
    """All tunable options for one run (the defaults come from config.py)."""
    onset_threshold: float = option(
        config.ONSET_THRESHOLD, "Onset threshold", low=0.05, high=0.95,
        slider=Slider(0.05, 0.95, 0.05, "0–1", grain=0.01), metavar="0.05-0.95",
        help="how sure the detector must be that a note starts; lower splits notes more, higher "
             "merges them (default: {default})",
        info="How sure basic-pitch must be that a note starts. Lower splits notes more: try it "
             "when repeated notes come out as one. Higher merges them.")
    frame_threshold: float = option(
        config.FRAME_THRESHOLD, "Frame threshold", low=0.05, high=0.95,
        slider=Slider(0.05, 0.95, 0.05, "0–1", grain=0.01), metavar="0.05-0.95",
        help="how sure the detector must be that a note is sounding; lower finds more and longer "
             "notes (default: {default})",
        info="How sure basic-pitch must be that a note is sounding. Lower finds more and longer "
             "notes, but well below 0.2 mostly noise.")
    min_duration_s: float = option(
        config.MIN_NOTE_DURATION_S, "Min duration", low=0, leaves_out="too short",
        slider=Slider(0, 1000, 10, "ms", bend=2, shift=3), metavar="SECONDS",
        help="drop notes shorter than this (default: {default})",
        info="Leaves out shorter notes. Those under about 35 ms are never found.")
    min_confidence: float = option(
        config.MIN_CONFIDENCE, "Min confidence", low=0, high=1, leaves_out="unsure",
        slider=Slider(0, 1, 0.05, "0–1", grain=0.01), metavar="0-1",
        help="drop notes below this amplitude/confidence (default: {default}; going lower also "
             "needs a lower --frame-threshold)",
        info="Leaves out notes that basic-pitch is less sure of. To get notes below 0.3, lower "
             "the frame threshold too.")
    audible_only: bool = option(
        config.AUDIBLE_ONLY, "Leave out overtones, rejoin split notes", raw=False,
        leaves_out="overtones",
        help="keep only what a listener would hear as notes: leave out detections that other "
             "notes' overtones explain, and rejoin notes that the detector split (default: "
             "{default}, or {raw} with --raw)",
        info="Leaves out what you wouldn't hear as a note of its own, such as overtones, and "
             "joins notes that basic-pitch split. If real notes are missing, turn this off.")
    one_per_chord: bool = option(
        config.ONE_PER_CHORD, "One slice per chord: its strongest note", raw=False,
        leaves_out="other chord notes",
        help="make only one slice of each chord, for the note that is heard most strongly, "
             "instead of one for each of its notes (default: {default})",
        info="Makes one slice of each chord, named after the note that is heard most strongly, "
             "instead of one for each of its notes.")
    min_note: int | None = option(
        config.MIN_NOTE, "Min note", low=0, high=127, leaves_out="too low",
        slider=Slider(21, 108, 1, off="any"), metavar="NOTE",
        help="drop notes below this MIDI number or note name (e.g. 36 or C1; octaves follow "
             "--note-naming)",
        info="Leaves out lower notes. Type a name such as C1 or F#4, or a MIDI number.")
    max_note: int | None = option(
        config.MAX_NOTE, "Max note", low=0, high=127, leaves_out="too high",
        slider=Slider(21, 108, 1, off="any"), metavar="NOTE",
        help="drop notes above this MIDI number or note name (e.g. 96 or C6)",
        info="Leaves out higher notes. Type a name such as C1 or F#4, or a MIDI number.")
    max_overlap: float | None = option(
        config.MAX_OVERLAP, "Max overlap", low=0, high=1, leaves_out="overlapped",
        slider=Slider(0, 1, 0.05, "0–1", grain=0.01, off="off", start=0.5), metavar="0-1",
        help="drop notes overlapped by other notes more than this fraction (0-1)",
        info="Leaves out notes when others sound during more than this part of them. At 0, only "
             "notes that sound alone are left.")
    merge_gap_ms: float | None = option(
        config.MERGE_GAP_MS, "Merge gap", low=0,
        slider=Slider(0, 500, 5, "ms", bend=2, off="off", start=50), metavar="MS",
        help="merge overlapping or close same-pitch detections within this gap (ms)",
        info="Makes one note of two at the same pitch, if the gap between them is no longer than "
             "this.")
    snap_edges: bool = option(
        config.SNAP_EDGES, "Snap slice edges to note attacks", raw=False,
        help="start each slice where its attack becomes audible, instead of where the detector "
             "puts it (often 10-30 ms late), end it before the next note's attack, and rejoin "
             "notes that the detector split (default: {default})",
        info="Starts each slice where you begin to hear it, and ends it before the next note's "
             "attack. basic-pitch's own times are often 10 to 30 ms late.")
    pre_roll_ms: float = option(
        config.PRE_ROLL_MS, "Padding before", low=0,
        slider=Slider(0, 500, 5, "ms", grain=1, bend=2), metavar="MS",
        help="padding before each onset (default: {default})",
        info="How much of the recording to keep before each note.")
    tail_ms: float = option(
        config.TAIL_MS, "Padding after", low=0, slider=Slider(0, 500, 5, "ms", grain=1, bend=2),
        metavar="MS",
        help="padding after each note end (default: {default})",
        info="How much of the recording to keep after each note.")
    fade_in_ms: float = option(
        config.FADE_IN_MS, "Fade in", low=0, raw=config.FADE_MS, same_slices=True,
        slider=Slider(0, 500, 1, "ms", bend=2), metavar="MS",
        help="fade-in length to prevent clicks (default: {default}, or {raw} with --raw)",
        info="Prevents a click at the start. A long one softens the attack.")
    fade_out_ms: float = option(
        config.FADE_OUT_MS, "Fade out", low=0, raw=config.FADE_MS, same_slices=True,
        slider=Slider(0, 500, 1, "ms", bend=2), metavar="MS",
        help="fade-out length to prevent clicks (default: {default}, or {raw} with --raw)",
        info="Prevents a click at the end.")
    fade_curve: str = option(
        config.FADE_CURVE, "Fade curve", choices=("cosine", "linear"), raw="linear",
        same_slices=True,
        help="fade curve shape (default: {default}, or {raw} with --raw)",
        info="Cosine starts and ends gently. Linear changes at the same rate throughout.")
    takes_per_pitch: int = option(
        config.TAKES_PER_PITCH, "Takes per pitch", low=0, raw=0, leaves_out="lower-ranked",
        slider=Slider(0, 12, 1, lambda text: "all" if text == "0" else "best"), metavar="N",
        help="keep only the N best takes of each pitch; extra kept takes become round robins or "
             "velocity layers; 0 = keep all (default: {default}, or {raw} with --raw)",
        info="How many slices to keep of each note, best first. Several become round robins or "
             "velocity layers: see Export. 0 keeps all of them.")
    rank_by: str = option(
        config.RANK_BY, "Rank takes by", called="Rank by",
        choices=("score", "isolation", "rms", "peak", "confidence", "duration"),
        help="how takes are ranked; 'score' combines confidence, isolation, RMS, duration and "
             "peak (default: {default})",
        info="What makes a take better than others. The score weighs up confidence, how much it "
             "sounds alone (isolation), loudness (RMS), length and peak.")
    fill_missing: bool = option(
        config.FILL_MISSING, "Fill in missing notes (Rubber Band)", step="Filling in missing notes",
        needs=("rubberband",), raw=False,
        help="fill in notes of the chromatic scale that have no slice, with pitch-shifted copies "
             "of the nearest slices; needs the rubberband CLI (default: {default})",
        info="Gives notes without a slice a copy of the nearest one, moved to their pitch with "
             "Rubber Band. Whatever else sounds in that slice moves along. To see and hear them, "
             "choose one of the views of the slices above the picture.")
    fill_range: str = option(
        config.FILL_RANGE, "Which notes to fill in", called="Fill range", part_of="fill_missing",
        choices={"gaps": "Between the lowest and highest slice",
                 "octaves": "Out to the nearest C at both ends"},
        help="gaps: fill in between the lowest and highest slice; octaves: also on to the nearest "
             "C below and above them (default: {default})",
        info="Where the filled-in scale starts and stops: at the lowest and highest slice, or at "
             "the nearest C below and above them. From and To can change either end.")
    fill_low: int | None = option(
        config.FILL_LOW, "From", called="Fill from", part_of="fill_missing", low=0, high=127,
        slider=Slider(21, 108, 1, off="auto"), metavar="NOTE",
        help="start filling in at this MIDI number or note name, instead of where --fill-range "
             "says",
        info="Starts filling in at this note instead. Type a name such as C1 or F#4, or a MIDI "
             "number. Slices below it stay.")
    fill_high: int | None = option(
        config.FILL_HIGH, "To", called="Fill to", part_of="fill_missing", low=0, high=127,
        slider=Slider(21, 108, 1, off="auto"), metavar="NOTE",
        help="stop filling in at this MIDI number or note name, instead of where --fill-range "
             "says",
        info="Stops filling in at this note instead. Type a name such as C1 or F#4, or a MIDI "
             "number. Slices above it stay.")
    fill_max_shift: int = option(
        config.FILL_MAX_SHIFT, "Max shift", called="Max fill shift", part_of="fill_missing", low=1,
        slider=Slider(1, 24, 1, "semitones"), metavar="SEMITONES",
        help="leave a note missing if every slice is further away than this (default: {default})",
        info="Leaves a note missing if the nearest slice is further away than this. The further a "
             "slice is moved, the less natural it sounds.")
    gate_threshold_db: float | None = option(
        config.GATE_THRESHOLD_DB, "Noise gate", high=0, raw=None, leaves_out="too quiet",
        slider=Slider(-100, 0, 1, "dBFS", off="off"), metavar="DB",
        help="noise gate: silence what stays below this level (dBFS), and drop notes that never "
             "reach it. Try 10 above the recording's noise, which the log reports (default: "
             "{default})",
        info="Silences what stays below this level, and leaves out notes that never reach it. It "
             "belongs between the noise and the quietest notes, so it starts out 10 dB above the "
             "quietest parts of the recording.")
    normalize_lufs: float | None = option(
        config.NORMALIZE_LUFS, "Target", called="Target LUFS", step="Loudness normalization",
        needs=("pyloudnorm",), part_of="normalize_lufs", high=0, raw=None, same_slices=True,
        slider=Slider(-40, 0, 1, "LUFS", grain=0.5), metavar="LUFS",
        help="loudness target for each slice (default: {default}; needs pyloudnorm)",
        info="Brings all slices to the same loudness.")
    max_gain_db: float | None = option(
        config.MAX_GAIN_DB, "Max gain", part_of="normalize_lufs", low=0, same_slices=True,
        slider=Slider(0, 60, 1, "dB", off="no cap", start=24), metavar="DB",
        help="maximum positive loudness-normalization boost (default: {default}; prevents very "
             "quiet bleed from amplifying noise)",
        info="The most that a quiet slice gets turned up, because its noise comes up too.")
    compress: bool = option(
        config.COMPRESS, "Compression", raw=False, same_slices=True,
        help="compress each slice after normalization (default: {default})",
        info="Turns the loudest moments of each slice down.")
    comp_threshold_db: float = option(
        config.COMP_THRESHOLD_DB, "Threshold", called="Compressor threshold", part_of="compress",
        same_slices=True, slider=Slider(-60, 0, 1, "dB", grain=0.5), metavar="DB",
        help="compressor threshold (default: {default})",
        info="Compression turns down what is louder than this.")
    comp_ratio: float = option(
        config.COMP_RATIO, "Ratio", called="Compressor ratio", part_of="compress", low=1,
        same_slices=True, slider=Slider(1, 20, 0.5, ": 1", grain=0.1, bend=2), metavar="RATIO",
        help="compressor ratio, >= 1 (default: {default})",
        info="How much it does that: at 4, what is 4 dB over the threshold ends up 1 dB over it.")
    comp_attack_ms: float = option(
        config.COMP_ATTACK_MS, "Attack", called="Compressor attack", part_of="compress", low=0,
        same_slices=True, slider=Slider(0, 200, 1, "ms", bend=2), metavar="MS",
        help="compressor attack (default: {default})",
        info="How fast it responds. A slow attack lets the start of a note through.")
    comp_release_ms: float = option(
        config.COMP_RELEASE_MS, "Release", called="Compressor release", part_of="compress", low=0,
        same_slices=True, slider=Slider(0, 2000, 10, "ms", bend=2), metavar="MS",
        help="compressor release (default: {default})",
        info="How fast it lets go again.")
    comp_makeup_db: float | None = option(
        config.COMP_MAKEUP_DB, "Makeup", called="Compressor makeup gain", part_of="compress",
        same_slices=True, slider=Slider(-24, 24, 0.5, "dB", off="auto", start=0), metavar="DB",
        help="gain added after compression (default: auto, which restores each slice's loudness "
             "from before compression)",
        info="Gain after compression. Automatic makes a slice as loud as it was before.")
    pitch_correct: bool = option(
        config.PITCH_CORRECT, "Pitch correction (Rubber Band)", step="Pitch correction",
        needs=("librosa", "rubberband"), raw=False, same_slices=True,
        help="snap each slice to the nearest semitone with Rubber Band, preserving formants; "
             "needs librosa and the rubberband CLI (default: {default})",
        info="Moves each slice to the nearest semitone with Rubber Band, and keeps its timbre "
             "(formants).")
    pitch_tolerance_cents: float = option(
        config.PITCH_TOLERANCE_CENTS, "Tolerance", called="Pitch tolerance",
        part_of="pitch_correct", low=0, same_slices=True, slider=Slider(0, 50, 1, "cents"),
        metavar="CENTS",
        help="skip correction when within this many cents (default: {default})",
        info="Leaves alone what is no further out of tune than this.")
    skip_bend_cents: float | None = option(
        config.SKIP_BEND_CENTS, "Skip bends ≥", called="Skip bends", part_of="pitch_correct",
        low=0, same_slices=True, slider=Slider(0, 1200, 10, "cents", bend=2, off="off", start=100),
        metavar="CENTS",
        help="skip pitch correction when basic-pitch bend range >= this (1/3-semitone resolution; "
             "default: {default})",
        info="Leaves notes alone whose pitch bends this much or more, such as slides.")
    peak_ceiling_db: float = option(
        config.PEAK_CEILING_DB, "Peak ceiling", high=0, same_slices=True,
        slider=Slider(-24, 0, 0.5, "dBFS", grain=0.1), metavar="DB",
        help="lower processed slices whose peak exceeds this dBFS (default: {default}; only when "
             "processing is on)",
        info="Turns a processed slice down if its peak is higher than this.")
    true_peak: bool = option(
        config.TRUE_PEAK, "True peak (4× oversampled)", step="True-peak ceiling", needs=("scipy",),
        same_slices=True,
        help="use 4x-oversampled inter-sample peak for --peak-ceiling-db (needs scipy; default: "
             "{default})",
        info="Also finds the peaks between samples, which a converter would play. Slower.")
    zone_mode: str = option(
        config.ZONE_MODE, "Zone mode", choices=("spread", "root"), same_slices=True,
        help="spread: zones fill the keys between root notes; root: each zone is only its root "
             "key (default: {default})",
        info="Spread also plays each slice on the keys around it, up to the next slice's. Root "
             "plays it only on its own key.")
    export_mode: str = option(
        config.EXPORT_MODE, "Export mode", choices=("round-robin", "velocity"), same_slices=True,
        help="round-robin: multiple takes cycle; velocity: map takes softest-to-loudest across "
             "lovel/hivel (default: {default})",
        info="What a sampler does with several takes of a note: play them in turn (round-robin), "
             "or by how hard you play, softest to loudest (velocity).")
    ampeg_release_s: float = option(
        config.AMPEG_RELEASE_S, "SFZ release", called="Release time", low=0, same_slices=True,
        slider=Slider(0, 5, 0.05, "s", bend=2), metavar="SECONDS",
        help="SFZ ampeg_release time (default: {default})",
        info="How long a note takes to fade out in the .sfz instrument after you let go of its "
             "key.")
    pitch_correct_stage: str = option(
        config.PITCH_CORRECT_STAGE, "Pitch correction stage", part_of="pitch_correct",
        choices={"after": "After slicing (each slice)",
                 "before": "Before slicing (whole recording)"}, same_slices=True,
        help="after: correct each slice separately; before: measure the whole recording's overall "
             "tuning and correct it once, then slice (default: {default})",
        info="After slicing, each slice is measured and corrected. Before slicing, the whole "
             "recording is, by its overall tuning. That's too slow to do here, so what you hear "
             "in this window isn't corrected then.")
    note_naming: str = option(
        config.NOTE_NAMING, "Note naming",
        choices={"ableton": "Ableton note names (MIDI 60 = C3)",
                 "standard": "Standard note names (MIDI 60 = C4)"},
        help="ableton: MIDI 60 = C3; standard: MIDI 60 = C4 (default: {default})",
        info="What the files and notes are called: Ableton calls MIDI note 60 C3, and most others "
             "call it C4.")
    write_metadata: bool = option(
        config.WRITE_METADATA, "Write metadata.csv", same_slices=True,
        help="write metadata.csv (default: {default})",
        info="The details of every slice, as a table.")
    write_sampler_map: bool = option(
        config.WRITE_SAMPLER_MAP, "Write sampler_map.json", same_slices=True,
        help="write sampler_map.json (default: {default})",
        info="A list of the zones for other samplers and scripts.")
    write_sfz: bool = option(
        config.WRITE_SFZ, "Write an .sfz instrument", same_slices=True,
        help="write the .sfz instrument (default: {default})",
        info="An instrument for samplers such as sforzando.")
    dry_run: bool = False

    def __post_init__(self):
        for name in NOTE_LIMITS:  # MIN_NOTE / MAX_NOTE may be names like "C1"
            if isinstance(getattr(self, name), str):
                setattr(self, name, parse_note_name(getattr(self, name), self.note_naming))

    @property
    def any_processing(self) -> bool:
        return self.normalize_lufs is not None or self.compress or self.pitch_correct


# Every setting with all there is to say about it. (dry_run isn't one to keep, so it's not in here,
# nor in presets or the form.)
OPTIONS = {f.name: replace(f.metadata["option"], kind=f.type, default=f.default)
           for f in fields(Settings) if f.metadata}
RAW_SETTINGS = {name: o.raw for name, o in OPTIONS.items() if o.raw is not UNCHANGED}


def setting_label(name: str) -> str:
    """What messages call a setting. (Only in a preset can one that's on or off have a wrong
    value, so that's called what it's called there.)"""
    if name not in OPTIONS or OPTIONS[name].kind is bool:
        return name
    return OPTIONS[name].called


def flag_label(name: str) -> str:
    """The command-line flag that sets the Settings field `name`."""
    return "--" + name.removeprefix("write_").removesuffix("_s").replace("_", "-")


def check_setting(name: str, value, label=setting_label):
    """Return `value` as the type Settings.<name> expects, or raise a ValueError
    that calls the setting label(name)."""
    if name not in OPTIONS or OPTIONS[name].kind is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{label(name)} must be true or false")
        return value
    o = OPTIONS[name]
    if o.choices:
        if value not in tuple(o.choices):
            raise ValueError(f"{label(name)} must be one of: {', '.join(o.choices)}")
        return value

    if value is None and isinstance(None, o.kind):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label(name)} must be a number")
    try:
        number = float(value)
    except OverflowError:  # an integer too large for a float
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{label(name)} must be a finite number")
    if (o.low is not None and number < o.low) or (o.high is not None and number > o.high):
        limits = (f"between {o.low} and {o.high}" if o.low is not None and o.high is not None
                  else f">= {o.low}" if o.low is not None else f"<= {o.high}")
        raise ValueError(f"{label(name)} must be {limits}")
    if isinstance(0, o.kind):  # int, or int | None
        if not number.is_integer():
            raise ValueError(f"{label(name)} must be a whole number")
        return int(value)
    return number


def check_settings(values: dict, label=setting_label) -> Settings:
    """Settings from a {field: value} mapping with every field in it, where notes may be MIDI
    numbers or names. Raises a ValueError that names (with `label`) the first bad one."""
    naming = check_setting("note_naming", values["note_naming"], label)
    values = {name: parse_note_name(value, naming)
              if name in NOTE_LIMITS and isinstance(value, str) else value
              for name, value in values.items()}
    s = Settings(**{name: check_setting(name, value, label) for name, value in values.items()})
    for low, high in NOTE_RANGES:
        if is_backwards(getattr(s, low), getattr(s, high)):
            raise ValueError(f"{label(low)} must be <= {label(high)}")
    return s


def is_backwards(low: int | None, high: int | None) -> bool:
    """Whether a range of notes ends before it starts. (None is no limit.)"""
    return low is not None and high is not None and low > high


def settings_from_dict(data: dict) -> Settings:
    """Validated Settings from a preset's {field: value} mapping.

    Missing fields take their defaults and unknown keys are ignored. dry_run is
    always False: presets don't hold it."""
    if not isinstance(data, dict):
        raise ValueError("a preset must be a JSON object of settings")
    values = asdict(Settings())
    values.update((k, v) for k, v in data.items() if k in values)
    values["dry_run"] = False
    return check_settings(values)


def read_preset(path: Path) -> tuple[Settings, list[str]]:
    """Settings from a preset file, or from a saved --json result (which holds
    them under "settings"). Returns (settings, warnings)."""
    data = json.loads(path.read_text("utf-8-sig"))
    if isinstance(data, dict) and isinstance(data.get("settings"), dict):
        data = data["settings"]
    settings = settings_from_dict(data)
    unknown = sorted(set(data) - set(asdict(settings)))
    return settings, ([f"unknown setting(s) in {path.name} ignored: {', '.join(unknown)}"]
                      if unknown else [])


class ToolMissing(Exception):
    pass


# What some steps need: what to say if it's missing, in short and in full
TOOLS = {
    **{library: (f"{library} not installed", f"{library} is not installed (pip install {library})")
       for library in ("pyloudnorm", "librosa", "scipy")},
    "rubberband": ("Rubber Band CLI not found",
                   "the Rubber Band CLI is not on PATH "
                   "(brew install rubberband / sudo apt install rubberband-cli)"),
}


def missing_tools(name: str) -> list[str]:
    """Which of the TOOLS that a setting needs are missing."""
    return [tool for tool in OPTIONS[name].needs if (
        shutil.which(tool) if tool == "rubberband" else importlib.util.find_spec(tool)) is None]


def is_off(value) -> bool:
    """Whether a setting with this value is switched off. (With 0 it isn't.)"""
    return value is None or value is False


def drop_unavailable_steps(s: Settings, explicit: set[str] = frozenset()) -> list[str]:
    """Turn off processing steps whose library or tool is missing.

    A step whose setting is in `explicit` (asked for with a flag) raises ToolMissing
    instead; a step that is only on by default is skipped with a warning.
    Returns the warnings.
    """
    warnings = []
    for name, o in OPTIONS.items():
        missing = [] if is_off(getattr(s, name)) else missing_tools(name)
        if missing:
            reason = "; ".join(TOOLS[tool][1] for tool in missing)
            if name in explicit:
                raise ToolMissing(f"{o.step} needs a missing tool: {reason}")
            setattr(s, name, False if o.kind is bool else None)
            warnings.append(f"{o.step} skipped: {reason}")
    return warnings
