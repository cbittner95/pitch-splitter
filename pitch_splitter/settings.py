"""The settings: which there are, what values they may have, and presets."""

import importlib.util
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import (
    AMPEG_RELEASE_S,
    AUDIBLE_ONLY,
    COMP_ATTACK_MS,
    COMP_MAKEUP_DB,
    COMP_RATIO,
    COMP_RELEASE_MS,
    COMP_THRESHOLD_DB,
    COMPRESS,
    EXPORT_MODE,
    FADE_CURVE,
    FADE_IN_MS,
    FADE_MS,
    FADE_OUT_MS,
    FRAME_THRESHOLD,
    GATE_THRESHOLD_DB,
    MAX_GAIN_DB,
    MAX_NOTE,
    MAX_OVERLAP,
    MERGE_GAP_MS,
    MIN_CONFIDENCE,
    MIN_NOTE,
    MIN_NOTE_DURATION_S,
    NORMALIZE_LUFS,
    NOTE_NAMING,
    ONE_PER_CHORD,
    ONSET_THRESHOLD,
    PEAK_CEILING_DB,
    PITCH_CORRECT,
    PITCH_CORRECT_STAGE,
    PITCH_TOLERANCE_CENTS,
    PRE_ROLL_MS,
    RANK_BY,
    SKIP_BEND_CENTS,
    SNAP_EDGES,
    TAIL_MS,
    TAKES_PER_PITCH,
    TRUE_PEAK,
    WRITE_METADATA,
    WRITE_SAMPLER_MAP,
    WRITE_SFZ,
    ZONE_MODE,
)
from .notes import parse_note_name

RANK_METRICS = ("score", "isolation", "rms", "peak", "confidence", "duration")
FADE_CURVES = ("cosine", "linear")
EXPORT_MODES = ("round-robin", "velocity")


@dataclass
class Settings:
    """All tunable options for one run (the defaults come from config.py)."""
    onset_threshold: float = ONSET_THRESHOLD
    frame_threshold: float = FRAME_THRESHOLD
    min_duration_s: float = MIN_NOTE_DURATION_S
    min_confidence: float = MIN_CONFIDENCE
    audible_only: bool = AUDIBLE_ONLY
    one_per_chord: bool = ONE_PER_CHORD
    min_note: int | None = MIN_NOTE
    max_note: int | None = MAX_NOTE
    max_overlap: float | None = MAX_OVERLAP
    merge_gap_ms: float | None = MERGE_GAP_MS
    snap_edges: bool = SNAP_EDGES
    pre_roll_ms: float = PRE_ROLL_MS
    tail_ms: float = TAIL_MS
    fade_in_ms: float = FADE_IN_MS
    fade_out_ms: float = FADE_OUT_MS
    fade_curve: str = FADE_CURVE
    takes_per_pitch: int = TAKES_PER_PITCH
    rank_by: str = RANK_BY
    gate_threshold_db: float | None = GATE_THRESHOLD_DB
    normalize_lufs: float | None = NORMALIZE_LUFS
    max_gain_db: float | None = MAX_GAIN_DB
    compress: bool = COMPRESS
    comp_threshold_db: float = COMP_THRESHOLD_DB
    comp_ratio: float = COMP_RATIO
    comp_attack_ms: float = COMP_ATTACK_MS
    comp_release_ms: float = COMP_RELEASE_MS
    comp_makeup_db: float | None = COMP_MAKEUP_DB
    pitch_correct: bool = PITCH_CORRECT
    pitch_tolerance_cents: float = PITCH_TOLERANCE_CENTS
    skip_bend_cents: float | None = SKIP_BEND_CENTS
    peak_ceiling_db: float = PEAK_CEILING_DB
    true_peak: bool = TRUE_PEAK
    zone_mode: str = ZONE_MODE
    export_mode: str = EXPORT_MODE
    ampeg_release_s: float = AMPEG_RELEASE_S
    pitch_correct_stage: str = PITCH_CORRECT_STAGE
    note_naming: str = NOTE_NAMING
    write_metadata: bool = WRITE_METADATA
    write_sampler_map: bool = WRITE_SAMPLER_MAP
    write_sfz: bool = WRITE_SFZ
    dry_run: bool = False

    def __post_init__(self):
        for name in ("min_note", "max_note"):  # MIN_NOTE / MAX_NOTE may be names like "C1"
            if isinstance(getattr(self, name), str):
                setattr(self, name, parse_note_name(getattr(self, name), self.note_naming))

    @property
    def any_processing(self) -> bool:
        return self.normalize_lufs is not None or self.compress or self.pitch_correct


# Numeric settings: field -> (label in the GUI, min, max, None allowed).
NUMBER_RULES: dict[str, tuple[str, float | None, float | None, bool]] = {
    "onset_threshold": ("Onset threshold", 0.05, 0.95, False),
    "frame_threshold": ("Frame threshold", 0.05, 0.95, False),
    "min_duration_s": ("Min duration", 0, None, False),
    "min_confidence": ("Min confidence", 0, 1, False),
    "min_note": ("Min note", 0, 127, True),
    "max_note": ("Max note", 0, 127, True),
    "max_overlap": ("Max overlap", 0, 1, True),
    "merge_gap_ms": ("Merge gap", 0, None, True),
    "pre_roll_ms": ("Padding before", 0, None, False),
    "tail_ms": ("Padding after", 0, None, False),
    "fade_in_ms": ("Fade in", 0, None, False),
    "fade_out_ms": ("Fade out", 0, None, False),
    "takes_per_pitch": ("Takes per pitch", 0, None, False),
    "gate_threshold_db": ("Noise gate", None, 0, True),
    "normalize_lufs": ("Target LUFS", None, 0, True),
    "max_gain_db": ("Max gain", 0, None, True),
    "comp_threshold_db": ("Compressor threshold", None, None, False),
    "comp_ratio": ("Compressor ratio", 1, None, False),
    "comp_attack_ms": ("Compressor attack", 0, None, False),
    "comp_release_ms": ("Compressor release", 0, None, False),
    "comp_makeup_db": ("Compressor makeup gain", None, None, True),
    "pitch_tolerance_cents": ("Pitch tolerance", 0, None, False),
    "skip_bend_cents": ("Skip bends", 0, None, True),
    "peak_ceiling_db": ("Peak ceiling", None, 0, False),
    "ampeg_release_s": ("Release time", 0, None, False),
}
INTEGER_FIELDS = {"min_note", "max_note", "takes_per_pitch"}
CHOICE_RULES = {
    "fade_curve": ("Fade curve", FADE_CURVES),
    "rank_by": ("Rank by", RANK_METRICS),
    "pitch_correct_stage": ("Pitch correction stage", ("after", "before")),
    "note_naming": ("Note naming", ("ableton", "standard")),
    "zone_mode": ("Zone mode", ("spread", "root")),
    "export_mode": ("Export mode", EXPORT_MODES),
}


def setting_label(name: str) -> str:
    """What the GUI calls the Settings field `name`."""
    rule = NUMBER_RULES.get(name) or CHOICE_RULES.get(name)
    return rule[0] if rule else name


def flag_label(name: str) -> str:
    """The command-line flag that sets the Settings field `name`."""
    return "--" + name.removeprefix("write_").removesuffix("_s").replace("_", "-")


def check_setting(name: str, value, label=setting_label):
    """Return `value` as the type Settings.<name> expects, or raise a ValueError
    that calls the setting label(name)."""
    if name in CHOICE_RULES:
        _label, choices = CHOICE_RULES[name]
        if value not in choices:
            raise ValueError(f"{label(name)} must be one of: {', '.join(choices)}")
        return value
    if name not in NUMBER_RULES:
        if not isinstance(value, bool):
            raise ValueError(f"{label(name)} must be true or false")
        return value

    _label, lo, hi, optional = NUMBER_RULES[name]
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label(name)} must be a number")
    try:
        number = float(value)
    except OverflowError:  # an integer too large for a float
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{label(name)} must be a finite number")
    if (lo is not None and number < lo) or (hi is not None and number > hi):
        limits = (f"between {lo} and {hi}" if lo is not None and hi is not None
                  else f">= {lo}" if lo is not None else f"<= {hi}")
        raise ValueError(f"{label(name)} must be {limits}")
    if name in INTEGER_FIELDS:
        if not number.is_integer():
            raise ValueError(f"{label(name)} must be a whole number")
        return int(value)
    return number


def check_settings(values: dict, label=setting_label) -> Settings:
    """Settings from a {field: value} mapping with every field in it. Raises a
    ValueError that names (with `label`) the first bad one."""
    s = Settings(**{name: check_setting(name, value, label) for name, value in values.items()})
    if s.min_note is not None and s.max_note is not None and s.min_note > s.max_note:
        raise ValueError(f"{label('min_note')} must be <= {label('max_note')}")
    return s


def settings_from_dict(data: dict) -> Settings:
    """Validated Settings from a preset's {field: value} mapping.

    Missing fields take their defaults and unknown keys are ignored. Notes may be
    MIDI numbers or names. dry_run is always False: presets don't hold it."""
    if not isinstance(data, dict):
        raise ValueError("a preset must be a JSON object of settings")
    values = asdict(Settings())
    values.update((k, v) for k, v in data.items() if k in values)
    values["dry_run"] = False
    naming = check_setting("note_naming", values["note_naming"])
    for name in ("min_note", "max_note"):
        if isinstance(values[name], str):
            values[name] = parse_note_name(values[name], naming)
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


# What --raw changes: every take, the original edges and fades, and no processing.
RAW_SETTINGS = {
    "audible_only": False, "one_per_chord": False, "snap_edges": False,
    "fade_in_ms": FADE_MS, "fade_out_ms": FADE_MS, "fade_curve": "linear",
    "takes_per_pitch": 0, "gate_threshold_db": None, "normalize_lufs": None,
    "compress": False, "pitch_correct": False,
}


class ToolMissing(Exception):
    pass


def drop_unavailable_steps(s: Settings, explicit: set[str] = frozenset()) -> list[str]:
    """Turn off processing steps whose library or tool is missing.

    A step named in `explicit` (asked for with a flag) raises ToolMissing
    instead; a step that is only on by default is skipped with a warning.
    Returns the warnings.
    """
    missing = {}
    if s.normalize_lufs is not None and importlib.util.find_spec("pyloudnorm") is None:
        missing["normalize"] = ("Loudness normalization", "pyloudnorm is not installed "
                                "(pip install pyloudnorm)")
    if s.pitch_correct:
        pitch_missing = []
        if importlib.util.find_spec("librosa") is None:
            pitch_missing.append("librosa is not installed (pip install librosa)")
        if shutil.which("rubberband") is None:
            pitch_missing.append(
                "the Rubber Band CLI is not on PATH "
                "(brew install rubberband / sudo apt install rubberband-cli)"
            )
        if pitch_missing:
            missing["pitch_correct"] = ("Pitch correction", "; ".join(pitch_missing))
    if s.true_peak and importlib.util.find_spec("scipy") is None:
        missing["true_peak"] = ("True-peak ceiling", "scipy is not installed (pip install scipy)")
    for step, (label, reason) in missing.items():
        if step in explicit:
            raise ToolMissing(f"{label} needs a missing tool: {reason}")
    if "normalize" in missing:
        s.normalize_lufs = None
    if "pitch_correct" in missing:
        s.pitch_correct = False
    if "true_peak" in missing:
        s.true_peak = False
    return [f"{label} skipped: {reason}" for label, reason in missing.values()]
