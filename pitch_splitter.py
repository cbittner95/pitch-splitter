#!/usr/bin/env python3
"""
pitch_splitter.py - Detect polyphonic notes in an audio clip with basic-pitch
and slice the clip into one 24-bit WAV sample per note, named for Ableton.
By default it leaves out overtones that a listener wouldn't hear as notes, keeps
the best take of each pitch and applies conservative loudness normalization,
compression and formant-preserving pitch correction (--raw turns all of that
off), and writes SFZ/JSON sampler mappings.

Install (use Python 3.10 or 3.11; on 3.12+ pip fails trying to compile
NumPy, because basic-pitch's dependencies have no builds for it):
    python3.11 -m venv ~/pitch-splitter-env
    source ~/pitch-splitter-env/bin/activate
    pip install basic-pitch soundfile librosa "numpy<2" "setuptools<81" pyloudnorm

Why the pins: basic-pitch installs TensorFlow 2.15 (or TensorFlow Lite, with
Python 3.10 on Linux), which fails with NumPy 2.x, and its `resampy` dependency
still imports `pkg_resources`, which setuptools 81+ no longer provides.

Optional system tools (if pyloudnorm, librosa, or Rubber Band is missing, the
default normalization or pitch correction is skipped with a warning):
  - ffmpeg: reads formats soundfile can't (M4A/AAC, Opus, WMA, video files...).
      macOS: brew install ffmpeg   Debian/Ubuntu: sudo apt install ffmpeg
  - Rubber Band CLI: needed for --pitch-correct (alongside librosa).
      macOS: brew install rubberband   Debian/Ubuntu: sudo apt install rubberband-cli
  - tkinter: needed only for the GUI (Debian/Ubuntu: sudo apt install python3-tk).
      To drop files on its window, also: pip install tkinterdnd2

Usage:
    GUI (needs a display):
        python pitch_splitter.py            (or: python pitch_splitter.py --gui)
    Choose audio files or a folder. The window shows every note found in them,
    and which of them become slices with the current settings. Click one to hear
    it, and press Export when you like what you see.

    Command-line mode (no dialogs, no display, no tkinter needed):
        python pitch_splitter.py INPUT... [-o OUTPUT_PARENT_DIR] [options]
        python pitch_splitter.py INPUT -o out --json   # machine-readable summary
    See `python pitch_splitter.py --help` for every option.

Pipeline: decode -> detect notes -> join split notes and leave out overtones ->
[strongest note of each chord] -> filter -> estimate the key -> [pitch-correct
whole recording, if stage=before] -> slice -> rank/select takes per pitch ->
[noise gate] -> normalize -> compress -> [pitch-correct each slice, if
stage=after] -> peak ceiling -> fades -> write WAVs, metadata.csv, <stem>.sfz
and sampler_map.json.
"""

__version__ = "0.1.0"
SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Configuration: edit these to taste (command-line flags override them)
# ---------------------------------------------------------------------------
MIN_NOTE_DURATION_S = 0.15  # drop notes shorter than this (seconds)
MIN_CONFIDENCE = 0.3        # drop notes whose basic-pitch amplitude is below this (0-1)
AUDIBLE_ONLY = True         # leave out overtones and join split notes, as a listener would
ONE_PER_CHORD = False       # give each chord only one slice, for the note heard most strongly
SNAP_EDGES = False          # start slices at the audible attack, end them before the next one
PRE_ROLL_MS = 5.0           # padding kept before each detected onset (ms)
TAIL_MS = 5.0               # padding kept after each detected offset (ms)
FADE_MS = 5.0               # legacy symmetric fade length used by --raw / --fade-ms (ms)
FADE_IN_MS = 2.0            # short fade-in to preserve transients (ms)
FADE_OUT_MS = 10.0          # gentle fade-out to avoid abrupt cutoffs (ms)
FADE_CURVE = "cosine"       # cosine | linear
OUTPUT_SUBTYPE = "PCM_24"   # uncompressed 24-bit PCM WAV

# Detector sensitivity (0.05-0.95): how sure basic-pitch must be
ONSET_THRESHOLD = 0.5       # ... that a note starts; lower splits more, higher merges more
FRAME_THRESHOLD = 0.3       # ... that a note is sounding; lower finds more and longer notes

# Filtering and deduplication
MIN_NOTE = None             # optional minimum MIDI pitch (0-127 or name like C1)
MAX_NOTE = None             # optional maximum MIDI pitch (0-127 or name like C6)
MAX_OVERLAP = None          # drop notes overlapping other notes more than this (0-1)
MERGE_GAP_MS = None         # merge same-pitch detections separated by <= this gap (ms)

# Take selection (per MIDI pitch)
TAKES_PER_PITCH = 1         # keep the N best takes of each pitch; 0 = keep all
RANK_BY = "score"           # score | isolation | rms | peak | confidence | duration
# Weights of the composite "score". Each metric is scaled to 0-1 within the pitch.
SCORE_WEIGHTS = {
    "confidence": 0.30,
    "isolation": 0.30,
    "rms": 0.20,
    "duration": 0.15,
    "peak": 0.05,
}
MAX_SCORE_DURATION_S = 4.0  # cap duration contribution so merged pads don't dominate

# Processing: on by default with conservative settings (--raw turns it all off)
GATE_THRESHOLD_DB = None    # noise gate: silence what stays below this level (dBFS); None = off
NORMALIZE_LUFS = -18.0      # loudness target for each slice; None = off
MAX_GAIN_DB = 24.0          # cap positive normalization boost to avoid raising noise floor
COMPRESS = True
COMP_THRESHOLD_DB = -12.0   # gentle: only peaks above this are reduced
COMP_RATIO = 2.0
COMP_ATTACK_MS = 10.0       # slow enough to let each note's attack through
COMP_RELEASE_MS = 100.0
COMP_MAKEUP_DB = None       # dB after compression; None = auto (restore pre-comp loudness)
PITCH_CORRECT = True        # snap slices to the nearest semitone (formant-preserving)
PITCH_TOLERANCE_CENTS = 5.0 # leave slices this close to the semitone untouched
SKIP_BEND_CENTS = None      # skip pitch correction if basic-pitch bend range >= this (cents)
MAX_PITCH_ANALYSIS_S = 3.0  # cap audio window sent to pYIN so long pads stay fast
MIN_PITCH_PERIOD_SAMPLES = 16  # upsample before pYIN when a note's period is shorter than this
PITCH_CORRECT_STAGE = "after"  # after: each slice separately; before: whole recording once
PEAK_CEILING_DB = -1.0      # peak limit applied after any processing (dBFS)
TRUE_PEAK = False           # measure 4x-oversampled inter-sample peak for ceiling (needs scipy)

# Sampler mapping
ZONE_MODE = "spread"        # spread: fill key gaps between roots; root: one key per root
ZONE_EDGE_SEMITONES = 12    # in spread mode, how far the lowest/highest zones extend
EXPORT_MODE = "round-robin" # round-robin | velocity
AMPEG_RELEASE_S = 0.05      # SFZ ampeg_release (seconds)

# Naming and exports
NOTE_NAMING = "ableton"     # ableton: MIDI 60 = C3; standard: MIDI 60 = C4
WRITE_METADATA = True       # metadata.csv
WRITE_SAMPLER_MAP = True    # sampler_map.json
WRITE_SFZ = True            # <stem>.sfz
# ---------------------------------------------------------------------------

import argparse
import contextlib
import copy
import csv
import functools
import hashlib
import importlib.util
import itertools
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from pathlib import Path

import numpy as np
import soundfile as sf

# Quiet TensorFlow's startup chatter (set before basic-pitch imports it).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
AUDIO_FILETYPES = [
    ("Audio files", "*.wav *.aif *.aiff *.flac *.mp3 *.ogg *.oga *.opus "
                    "*.m4a *.aac *.wma *.mp4 *.WAV *.AIF *.AIFF *.FLAC *.MP3 *.M4A"),
    ("WAV / AIFF / FLAC", "*.wav *.aif *.aiff *.flac *.WAV *.AIF *.AIFF *.FLAC"),
    ("MP3 / OGG / Opus", "*.mp3 *.ogg *.oga *.opus *.MP3 *.OGG"),
    ("M4A / AAC / MP4", "*.m4a *.aac *.mp4 *.M4A *.AAC *.MP4"),
    ("All files", "*.*"),
]
PRESET_FILETYPES = [("Pitch Splitter presets", "*.json"), ("All files", "*.*")]
RANK_METRICS = ("score", "isolation", "rms", "peak", "confidence", "duration")
FADE_CURVES = ("cosine", "linear")
EXPORT_MODES = ("round-robin", "velocity")
# SFZ's seq_length goes up to 100, and there are 127 velocities to split into layers.
MAX_GROUP_TAKES = {"round-robin": 100, "velocity": 127}
AUDIO_EXTENSIONS = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".oga", ".opus",
                    ".m4a", ".aac", ".wma", ".mp4"}
_NOTE_OFFSETS = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "FB": 4,
    "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9,
    "A#": 10, "BB": 10, "B": 11, "CB": 11, "B#": 0,
}


@dataclass
class Settings:
    """All tunable options for one run (defaults come from the constants above)."""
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


@dataclass
class Take:
    """One sliced note: its source position, raw audio, ranking and processing info."""
    pitch: int
    note_name: str
    confidence: float
    start_frame: int
    end_frame: int
    audio: np.ndarray = field(repr=False)  # (frames, channels) float32
    rms_db: float = 0.0
    peak_db: float = 0.0
    overlap_ratio: float = 0.0
    bend_range_cents: float | None = None
    score: float = 0.0
    take_rank: int = 0        # 1 = best take of this pitch
    takes_at_pitch: int = 0   # candidates of this pitch before selection
    filename: str = ""
    processing: dict = field(default_factory=dict)
    source: tuple[int, float] | None = None  # the detected note it comes from: (pitch, start)
    left_out: str = ""        # the setting that leaves it out ("picks": the user), if any
    why: str = ""             # the reason for that in words, or that the user added it


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def midi_to_note_name(midi: int, naming: str = "ableton") -> str:
    """MIDI note number -> note name with sharps. ableton: MIDI 60 = C3;
    standard (scientific pitch notation): MIDI 60 = C4."""
    octave = midi // 12 - (2 if naming == "ableton" else 1)
    return f"{NOTE_NAMES[midi % 12]}{octave}"


def midi_to_ableton_name(midi: int) -> str:
    """MIDI note number -> Ableton-style name, where MIDI 60 = C3 (sharps only)."""
    return midi_to_note_name(midi, "ableton")


def parse_note_name(value: str, naming: str = "ableton") -> int:
    """Parse a MIDI note number ('60') or note name ('C3', 'F#2', 'Bb4').

    Octaves follow `naming`: MIDI 60 is C3 for ableton, C4 for standard."""
    text = value.strip()
    if re.fullmatch(r"-?\d+", text):
        midi = int(text)
    else:
        match = re.fullmatch(r"([A-Ga-g][#bB]?)(-?\d+)", text)
        if not match:
            raise ValueError(f"invalid note {value!r} (use MIDI 0-127 or e.g. C3, F#2, Bb4)")
        name = match.group(1).upper()
        if name not in _NOTE_OFFSETS:
            raise ValueError(f"invalid note name {value!r}")
        octave = int(match.group(2))
        midi = (octave + (2 if naming == "ableton" else 1)) * 12 + _NOTE_OFFSETS[name]
    if not 0 <= midi <= 127:
        raise ValueError(f"note {value!r} (MIDI {midi}) is outside 0-127")
    return midi


def unique_output_dir(parent: Path, stem: str) -> Path:
    """Return parent/<stem>_slices, or <stem>_slices_2, _3, ... if it already exists."""
    candidate = parent / f"{stem}_slices"
    n = 2
    while candidate.exists():
        candidate = parent / f"{stem}_slices_{n}"
        n += 1
    return candidate


def to_db(x: float) -> float:
    return 20.0 * math.log10(x) if x > 0 else -math.inf


def peak_of(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0


def true_peak_of(x: np.ndarray, oversample: int = 4) -> float:
    """Approximate inter-sample peak via polyphase oversampling (falls back if empty)."""
    if not x.size:
        return 0.0
    from scipy.signal import resample_poly

    sample_peak = peak_of(x)
    if x.shape[0] < 2:
        return sample_peak
    upsampled = resample_poly(x, oversample, 1, axis=0)
    return max(sample_peak, float(np.max(np.abs(upsampled))))


def quietest_level(audio: np.ndarray, sr: int) -> float:
    """Peak level (dBFS) that the quietest twentieth of a recording stays below, in
    0.1 s blocks and leaving out digital silence. With pauses in it, that's its noise."""
    block = max(1, sr // 10)
    peaks = [peak_of(audio[i:i + block]) for i in range(0, audio.shape[0], block)]
    return to_db(float(np.percentile([p for p in peaks if p > 0] or [0.0], 5)))


def rms_of(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def _fade_ramp(length: int, curve: str, dtype) -> np.ndarray:
    lin = np.linspace(0.0, 1.0, length, dtype=np.float64)
    if curve == "cosine":
        ramp = 0.5 * (1.0 - np.cos(np.pi * lin))
    else:
        ramp = lin
    return ramp.astype(dtype)


def apply_fades(
    segment: np.ndarray,
    fade_in_len: int,
    fade_out_len: int | None = None,
    curve: str = "linear",
) -> np.ndarray:
    """Apply fade-in and fade-out ramps on a copy of segment."""
    if fade_out_len is None:
        fade_out_len = fade_in_len
    segment = segment.copy()
    n = segment.shape[0]
    fade_in_len = min(max(0, fade_in_len), n // 2)
    fade_out_len = min(max(0, fade_out_len), n - fade_in_len)
    if fade_in_len > 0:
        ramp_in = _fade_ramp(fade_in_len, curve, segment.dtype)
        if segment.ndim == 2:
            ramp_in = ramp_in[:, np.newaxis]
        segment[:fade_in_len] *= ramp_in
    if fade_out_len > 0:
        ramp_out = _fade_ramp(fade_out_len, curve, segment.dtype)[::-1]
        if segment.ndim == 2:
            ramp_out = ramp_out[:, np.newaxis]
        segment[n - fade_out_len:] *= ramp_out
    return segment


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


class ToolMissing(Exception):
    pass


class Cancelled(Exception):
    """Raised by a progress callback to stop the run."""


# ---------------------------------------------------------------------------
# 1. Input decoding
# ---------------------------------------------------------------------------
def load_audio(input_path: Path, tmp_dir: Path, log=print):
    """Read input_path as float32 (frames, channels) at its own sample rate.

    soundfile handles WAV/AIFF/FLAC (and MP3/OGG with libsndfile >= 1.1).
    Anything else is decoded once by ffmpeg to a temporary 32-bit float WAV,
    which is then used for both note detection and slicing.
    Returns (audio, sample_rate, analysis_path, decoder_name).
    """
    try:
        audio, sr = sf.read(str(input_path), dtype="float32", always_2d=True)
        return audio, sr, input_path, "soundfile"
    except Exception as sf_exc:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError(
                f"soundfile cannot read {input_path.name} ({sf_exc}) and ffmpeg "
                "was not found on PATH. Install ffmpeg to read this format."
            ) from sf_exc

    decoded = tmp_dir / "decoded.wav"
    cmd = [ffmpeg, "-nostdin", "-v", "warning", "-y", "-i", str(input_path),
           "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", str(decoded)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {input_path.name}: "
                           f"{result.stderr.strip() or 'unknown error'}")
    for line in result.stderr.strip().splitlines():
        log(f"ffmpeg warning: {line}")
    audio, sr = sf.read(str(decoded), dtype="float32", always_2d=True)
    return audio, sr, decoded, "ffmpeg"


# ---------------------------------------------------------------------------
# 2. Note detection
# ---------------------------------------------------------------------------
DETECTOR_FRAME_S = 256 / 22050   # basic-pitch's time step (about 12 ms)
DETECTOR_WINDOW = 36164          # how many samples (at 22050 Hz) it analyses at a time
DETECTOR_MIN_NOTE_S = 0.1277     # it drops shorter notes unless told otherwise...
DETECTOR_MIN_FRAMES = 2          # ... and below this it reports mostly noise
MAX_CACHED_DETECTIONS = 100
_DETECTIONS: dict[tuple, list] = {}  # recent results, so a run after a preview is quick
MAX_CACHED_WINDOWS = 400         # about 10 minutes, which take 120 MB
_ANSWERS: dict[str, list] = {}   # what the network said about each window of recent files


@functools.lru_cache(maxsize=1)
def _detector_model():
    """basic-pitch's model, loaded only once (that takes longer than analysing a
    short clip), or its path for versions that can't be given a loaded model."""
    from basic_pitch import ICASSP_2022_MODEL_PATH
    try:
        from basic_pitch.inference import Model
    except ImportError:
        return ICASSP_2022_MODEL_PATH
    return Model(ICASSP_2022_MODEL_PATH)


@functools.lru_cache(maxsize=32)
def _digest(path: Path, _size: int, _modified_ns: int) -> str:
    """Tells a file's contents from others'. Remembered until the file changes."""
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def detect_notes(audio_path: Path, s: Settings, progress=lambda _fraction: None) -> list:
    """Run basic-pitch and return its note events.

    Each event is (start_s, end_s, midi_pitch, amplitude, pitch_bends, onset), where
    onset is how sure basic-pitch is that a note starts there (0-1, None if unknown).
    `progress` is called with the fraction done as the detector moves along.

    Results are remembered, and so is what the network said about the latest files: the
    thresholds only matter after that, so trying others on them is quick.
    """
    options = {"onset_threshold": s.onset_threshold, "frame_threshold": s.frame_threshold}
    if s.min_duration_s < DETECTOR_MIN_NOTE_S:
        # One frame less than asked for, because note times are rounded to frames;
        # process() then applies the exact minimum.
        frames = max(DETECTOR_MIN_FRAMES, int(s.min_duration_s / DETECTOR_FRAME_S) - 1)
        options["minimum_note_length"] = frames * DETECTOR_FRAME_S * 1000

    about = os.stat(audio_path)
    digest = _digest(audio_path, about.st_size, about.st_mtime_ns)
    key = (digest, *options.items())
    if key not in _DETECTIONS:
        from basic_pitch.inference import predict  # imported late because it's slow

        model = _detector_model()
        if hasattr(model, "predict"):
            # basic-pitch has no progress callback, but it calls model.predict once per
            # window (of about 1.6 s). Count those on a copy that shares the weights.
            windows = math.ceil(sf.info(str(audio_path)).duration * 22050 / DETECTOR_WINDOW)
            started = itertools.count()
            plain_predict = model.predict
            answers = _ANSWERS.pop(digest, [])
            while _ANSWERS and sum(map(len, _ANSWERS.values())) + windows > MAX_CACHED_WINDOWS:
                del _ANSWERS[next(iter(_ANSWERS))]  # the file that was used the longest ago
            _ANSWERS[digest] = answers

            def counted_predict(window):
                number = next(started)
                progress(min(1.0, number / max(1, windows)))
                if number < len(answers):
                    return answers[number]
                answer = plain_predict(window)
                if number < MAX_CACHED_WINDOWS:
                    answers.append(answer)
                return answer

            model = copy.copy(model)
            model.predict = counted_predict
        model_output, _midi_data, note_events = predict(str(audio_path), model, **options)
        while len(_DETECTIONS) >= MAX_CACHED_DETECTIONS:
            del _DETECTIONS[next(iter(_DETECTIONS))]
        onsets = model_output.get("onset")  # per time step, for the 88 piano keys
        _DETECTIONS[key] = [(*event[:5], onset_near(onsets, event[0], int(event[2])))
                            for event in note_events]
    return _DETECTIONS[key]


def onset_near(onsets: np.ndarray | None, start: float, pitch: int) -> float | None:
    """How sure basic-pitch is that `pitch` starts at about `start` (seconds)."""
    key = pitch - 21
    if onsets is None or not 0 <= key < onsets.shape[1]:
        return None
    step = int(round(start * 22050 / DETECTOR_WINDOW * 142))  # it takes 142 steps per window
    nearby = onsets[max(0, step - 3):step + 4, key]
    return float(nearby.max()) if nearby.size else None


# ---------------------------------------------------------------------------
# 3. What a listener hears
# ---------------------------------------------------------------------------
# basic-pitch reports every pitch that it finds traces of, so one low piano note can
# come out as three: itself and its overtones an octave and more above. It also splits
# held notes. A listener does neither. The numbers below were tuned on music made for
# that from instrument samples, where it's known what was played, and how loud.
PARTIALS = 16               # how many partials to measure (the fundamental is the first)
LOUD_PARTIALS = 8           # the ones that a note's loudness is judged by
LISTEN_S = 0.35             # how much of a note's beginning they are measured in
PITCH_HZ = 440 * 2 ** ((np.arange(128) - 69) / 12)

AUDIBLE_MARGIN = 0.05       # confidence that a note needs above the minimum, at least
OVERTONE_DOUBT = 0.005      # extra for each dB (up to 20) that overtones of others explain
SOFT_START_DOUBT = 0.015    # extra for each dB (up to 10) that it lacks to starting 4 dB louder

ATTACK_MARGIN = 0.2         # onset strength that a new note needs above the threshold,
ATTACK_PER_DB = 0.02        # where each dB that the pitch gets louder counts this much
SPLIT_GAP_MS = 25           # detections of one pitch this close may be one split note
STRUM_GAP_MS = 80           # notes of a chord start at most this long after one another
CHORD_OVERLAP_S = 0.03      # and sound together for longer than this
LATE_NOTE_S = 0.25          # how late basic-pitch may find another note of a chord


@functools.lru_cache(maxsize=64)
def hann(size: int) -> np.ndarray:
    return np.hanning(size)


def fft_size(samples: float) -> int:
    """The power of two from `samples` on, which transforms fastest."""
    return 2 ** math.ceil(math.log2(samples))


def ear_gain_db(hz: np.ndarray) -> np.ndarray:
    """How sensitive the ear is at a frequency: the threshold in quiet (Terhardt), inverted."""
    khz = np.maximum(hz, 20) / 1000
    return np.clip(3.4 - 3.64 * khz ** -0.8 + 6.5 * np.exp(-0.6 * (khz - 3.3) ** 2)
                   - 0.001 * khz ** 4, -40, 8)


@functools.lru_cache(maxsize=None)
def shared_partials(pitch: int, other: int) -> tuple[np.ndarray, np.ndarray]:
    """Which partials (from 0) of two pitches coincide, as (those of pitch, those of other)."""
    place = PITCH_HZ[pitch] / PITCH_HZ[other] * np.arange(1, PARTIALS + 1)
    nearest = np.maximum(np.round(place), 1)
    shared = (nearest <= PARTIALS) & (np.abs(place / nearest - 1) < 0.02)  # about 35 cents
    return np.flatnonzero(shared), nearest[shared].astype(int) - 1


def explained_by(power: dict[int, np.ndarray], pitch: int, other: int) -> np.ndarray:
    """How much of the power of each of pitch's partials belongs to the note `other`.

    `power` holds the power of each pitch's partials. Where two coincide, the other note's
    part is taken to be as much as its nearest partials that don't coincide have."""
    mine, theirs = shared_partials(pitch, other)
    explained = np.zeros(PARTIALS)
    if other > pitch and np.count_nonzero(theirs < 4) == 4:
        # An octave above, for example: none of the other's partials is its own, so
        # nothing tells the two apart. Count only the rest for the lower note.
        explained[mine] = np.inf
        return explained
    alone = np.setdiff1d(np.flatnonzero(power[other]), theirs)
    for i, k in zip(mine, theirs):
        neighbors = (*alone[alone < k][-1:], *alone[alone > k][:1])
        explained[i] = max((power[other][n] for n in neighbors if abs(n - k) <= 2), default=0)
    return explained


class Listener:
    """Judges detected notes by the recording itself, roughly the way an ear does.

    `onsets` holds how sure basic-pitch is that a note starts, by (pitch, start). What it
    has measured it remembers, so trying other settings on the same recording is quick."""

    def __init__(self, audio: np.ndarray, sr: int, onset_threshold: float = ONSET_THRESHOLD,
                 onsets: dict[tuple[int, float], float] | None = None):
        self.audio, self.sr = audio, sr
        self.onset_threshold, self.onsets = onset_threshold, onsets or {}
        self.hz = PITCH_HZ[:, np.newaxis] * np.arange(1, PARTIALS + 1)
        self.gain = 10 ** (ear_gain_db(self.hz) / 10) * (self.hz < 0.475 * sr)
        self.rises: dict[tuple[int, float], float] = {}
        self.heard: dict[tuple[float, float], dict[int, np.ndarray]] = {}
        self.attacks: dict[float, float] = {}

    def sound(self, first: int, count: int) -> np.ndarray:
        """`count` samples from `first` on, in mono, and silent beyond the recording's ends."""
        sound = np.zeros(count)
        part = self.audio[max(0, first):max(0, first + count)].mean(axis=1)
        sound[max(0, -first):][:part.size] = part
        return sound

    def near(self, power: np.ndarray, hz: np.ndarray) -> np.ndarray:
        """The most power within 50 cents of each frequency, for one or more spectra."""
        top = power.shape[-1] - 1
        low, high = (hz * 2 ** (cents / 1200) * 2 * top / self.sr for cents in (-50, 50))
        edges = np.stack([np.round(low), np.round(high) + 1], axis=-1).clip(0, top)
        return np.maximum.reduceat(power, edges.astype(int).ravel(), axis=-1)[..., ::2]

    def partials(self, start: float, end: float, pitches) -> dict[int, np.ndarray]:
        """The power of the partials of each of these pitches as a note begins."""
        heard = self.heard.setdefault((start, end), {})
        new = [pitch for pitch in pitches if pitch not in heard]
        if new:
            first = int(round((start + 0.01) * self.sr))
            last = int(round(min(end, start + LISTEN_S) * self.sr))
            window = hann(max(8, last - first))
            spectrum = np.fft.rfft(self.sound(first, window.size) * window,
                                   fft_size(2 * LISTEN_S * self.sr))
            power = np.abs(spectrum * 2 / window.sum()) ** 2
            # Only peaks count, not the slopes of a loud neighbor.
            inner = power[1:-1]
            power[1:-1] = np.where((inner >= power[:-2]) & (inner >= power[2:]), inner, 0)
            heard.update((pitch, self.near(power, self.hz[pitch])) for pitch in new)
        return {pitch: heard[pitch] for pitch in pitches}

    def loudness(self, power: dict[int, np.ndarray], pitch: int) -> tuple[float, float]:
        """How loud a note's partials are to the ear: (the part of them that the other
        pitches in `power` don't explain, all of it)."""
        explained = sum(explained_by(power, pitch, other) for other in power if other != pitch)
        own = np.maximum(power[pitch] - explained, 0)
        # Ten times the power sounds about twice as loud.
        own, whole = ((self.gain[pitch] * part)[:LOUD_PARTIALS] ** 0.3
                      for part in (own, power[pitch]))
        return float(own.sum()), float(whole.sum())

    def rise_db(self, pitch: int, start: float) -> float:
        """How much louder a pitch gets within 80 ms, somewhere around `start`."""
        if (pitch, start) not in self.rises:
            size = max(8, round(self.sr * max(0.046, 5 / PITCH_HZ[pitch])))
            centers = np.round((start + np.arange(-70, 71, 10) / 1000) * self.sr).astype(int)
            sound = self.sound(int(centers[0]) - size // 2, int(centers[-1] - centers[0]) + size)
            frames = np.lib.stride_tricks.sliding_window_view(sound, size)[centers - centers[0]]
            power = np.abs(np.fft.rfft(frames * hann(size), fft_size(size)) / size) ** 2
            partials = self.near(power, self.hz[pitch, :LOUD_PARTIALS])
            loud = ((self.gain[pitch, :LOUD_PARTIALS] * partials + 1e-15) ** 0.3).sum(axis=1)
            self.rises[pitch, start] = 10 / 0.3 * math.log10((loud[8:] / loud[:-8]).max())
        return self.rises[pitch, start]

    def starts(self, pitch: int, start: float) -> bool:
        """Whether a note really starts here, rather than going on from before."""
        onset = self.onsets.get((pitch, start), self.onset_threshold)
        return (onset + ATTACK_PER_DB * min(20, self.rise_db(pitch, start))
                >= self.onset_threshold + ATTACK_MARGIN)

    def attacks_near(self, starts: list[float]) -> dict[float, float]:
        """Where the attack near each detected note start begins: see find_attacks()."""
        new = [start for start in starts if start not in self.attacks]
        self.attacks.update(zip(new, find_attacks(self.audio, self.sr, new)))
        return {start: self.attacks[start] for start in starts}


def join_split_notes(events: list[tuple], listener: Listener) -> list[tuple]:
    """Make detections of a pitch that follow on from each other one note, unless it's
    played again where they meet. (basic-pitch often splits a held note, mostly when
    another note joins in.)"""
    return merge_close_same_pitch(
        events, SPLIT_GAP_MS, lambda pitch, start: not listener.starts(pitch, start))


def leave_out_overtones(events: list[tuple], listener: Listener,
                        min_confidence: float) -> list[tuple]:
    """Keep the notes that a listener would hear as notes of their own.

    Goes from the surest note to the least sure. basic-pitch must be the surer of a note,
    the more of its sound could just as well be overtones of the notes kept so far, and
    the less the sound swells where the note is supposed to start."""
    needed = min_confidence + AUDIBLE_MARGIN
    by_start = sorted(range(len(events)), key=lambda i: events[i][0])
    starts = [events[i][0] for i in by_start]
    longest = max((end - start for start, end, *_ in events), default=0.0) + 1e-6
    kept: set[int] = set()
    for i in sorted(range(len(events)), key=lambda i: -events[i][3]):
        start, end, pitch, confidence, *_ = events[i]
        doubt = 0.0
        if needed <= confidence < needed + 20 * OVERTONE_DOUBT + 10 * SOFT_START_DOUBT:
            first, last = start + 0.01, min(end, start + LISTEN_S)
            nearby = by_start[bisect_left(starts, start - longest):bisect_left(starts, last)]
            others = {events[j][2] for j in nearby if j in kept and
                      min(last, events[j][1]) - max(first, events[j][0]) > 0.3 * (last - first)}
            own, whole = listener.loudness(
                listener.partials(start, end, others | {pitch}), pitch)
            share_db = 10 / 0.3 * math.log10(max(own, 1e-9) / max(whole, 1e-9))
            soft_db = 4 - listener.rise_db(pitch, start)
            doubt = (OVERTONE_DOUBT * min(20, -share_db)
                     + SOFT_START_DOUBT * min(10, max(0, soft_db)))
        if confidence - doubt >= needed:
            kept.add(i)
    return [event for i, event in enumerate(events) if i in kept]


def strongest_of_chords(notes: list[tuple], listener: Listener) -> list[tuple]:
    """Leave each chord only the note that is heard most strongly, from the chord's start on.

    A chord is notes that sound together and start together, or strummed. basic-pitch finds
    some of them late, so notes that turn up shortly after a chord without anything starting
    there belong to it too. A note played while a chord still sounds is a note of its own."""
    strums: list[list[tuple]] = []
    for note in sorted(notes, key=lambda n: (n[0], n[2])):
        if (strums and note[0] - strums[-1][-1][0] <= STRUM_GAP_MS / 1000
                and note[0] + CHORD_OVERLAP_S < strums[-1][0][1]):
            strums[-1].append(note)
        else:
            strums.append([note])
    chords: list[list[tuple]] = []
    struck = -math.inf  # when the last note of the latest chord started
    for strum in strums:
        start = strum[0][0]
        if (start - struck <= LATE_NOTE_S
                and any(note[1] > start + CHORD_OVERLAP_S for note in chords[-1])
                and not any(listener.starts(note[2], note[0]) for note in strum)):
            chords[-1] += strum
        else:
            chords.append(strum)
            struck = strum[-1][0]

    strongest = []
    for chord in chords:
        start, pitches = chord[0][0], {note[2] for note in chord}
        note = chord[0]
        if len(pitches) > 1:
            power = listener.partials(start, max(note[1] for note in chord), pitches)
            own = {pitch: listener.loudness(power, pitch)[0] for pitch in pitches}
            note = max(chord, key=lambda note: own[note[2]])
        strongest.append((start, *note[1:]))
    return strongest


# ---------------------------------------------------------------------------
# 4. Selection and ranking (runs on raw slices, before any processing)
# ---------------------------------------------------------------------------
def bend_range_cents_of(pitch_bends) -> float | None:
    """Return pitch-bend range in cents from basic-pitch pitch_bends, if present.

    basic-pitch reports bends in units of 1/3 semitone (~33.3 cents per bin).
    """
    if pitch_bends is None:
        return None
    arr = np.asarray(pitch_bends, dtype=np.float64)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return None
    finite = arr[np.isfinite(arr)]
    return float((finite.max() - finite.min()) * (100.0 / 3.0))


def compute_overlap_ratios(
    events: list[tuple[float, float, int, float, float | None]],
) -> list[float]:
    """For each event (start, end, pitch, conf, bend), return fraction of its duration
    overlapped by the union of all other events."""
    by_start = sorted(range(len(events)), key=lambda i: events[i][0])
    starts = [events[i][0] for i in by_start]
    longest = max((e - s for s, e, *_ in events), default=0.0) + 1e-6
    ratios = []
    for i, (s1, e1, *_rest) in enumerate(events):
        dur = e1 - s1
        if dur <= 0:
            ratios.append(0.0)
            continue
        spans = []
        # Comparing every pair takes minutes in long recordings. Only notes that start
        # before this one ends, but not too long before it starts, can overlap it.
        for j in by_start[bisect_left(starts, s1 - longest):bisect_left(starts, e1)]:
            s2, e2, *_other = events[j]
            if i == j:
                continue
            lo, hi = max(s1, s2), min(e1, e2)
            if hi > lo:
                spans.append((lo, hi))
        if not spans:
            ratios.append(0.0)
            continue
        spans.sort()
        covered = 0.0
        cur_lo, cur_hi = spans[0]
        for lo, hi in spans[1:]:
            if lo <= cur_hi:
                cur_hi = max(cur_hi, hi)
            else:
                covered += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        covered += cur_hi - cur_lo
        ratios.append(min(1.0, covered / dur))
    return ratios


def merge_close_same_pitch(
    events: list[tuple[float, float, int, float, float | None]],
    merge_gap_ms: float,
    belongs=lambda _pitch, _start: True,
) -> list[tuple[float, float, int, float, float | None]]:
    """Merge overlapping or closely spaced detections of the same MIDI pitch, if
    belongs(pitch, start) says the later one is part of the same note."""
    gap_s = merge_gap_ms / 1000.0
    by_pitch: dict[int, list[tuple[float, float, int, float, float | None]]] = {}
    for ev in events:
        by_pitch.setdefault(ev[2], []).append(ev)

    merged: list[tuple[float, float, int, float, float | None]] = []
    for group in by_pitch.values():
        group.sort(key=lambda e: (e[0], e[1]))
        cur_s, cur_e, pitch, cur_c, cur_b = group[0]
        for s, e, _p, c, b in group[1:]:
            if s <= cur_e + gap_s and belongs(pitch, s):
                cur_e = max(cur_e, e)
                cur_c = max(cur_c, c)
                if b is not None:
                    cur_b = b if cur_b is None else max(cur_b, b)
            else:
                merged.append((cur_s, cur_e, pitch, cur_c, cur_b))
                cur_s, cur_e, cur_c, cur_b = s, e, c, b
        merged.append((cur_s, cur_e, pitch, cur_c, cur_b))
    merged.sort(key=lambda e: (e[0], e[2]))
    return merged


# Roughly how much of a piece in C major or C minor sounds on each pitch class, C to B
KEY_PROFILES = {
    "major": (.238, .006, .111, .006, .137, .094, .016, .214, .009, .080, .008, .081),
    "minor": (.220, .006, .104, .123, .019, .103, .012, .214, .062, .022, .061, .052),
}
KEY_TONICS = {
    "major": ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"),
    "minor": ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"),
}


def estimate_key(
    events: list[tuple[float, float, int, float, float | None]],
) -> tuple[list[str], bool]:
    """The two keys that fit the notes best (such as ["G minor", "Bb major"]) and
    whether the first is a clear winner. No keys if the notes favor none."""
    sounding = np.zeros(12)  # per pitch class: seconds, weighted by confidence
    for start, end, pitch, conf, *_rest in events:
        sounding[pitch % 12] += (end - start) * conf
    if np.ptp(sounding) == 0:
        return [], False
    fits = sorted(((float(np.corrcoef(np.roll(profile, tonic), sounding)[0, 1]),
                    f"{KEY_TONICS[mode][tonic]} {mode}")
                   for mode, profile in KEY_PROFILES.items() for tonic in range(12)), reverse=True)
    (best, key), (second, runner_up) = fits[:2]
    return [key, runner_up], len(events) >= 8 and best >= 0.7 and best - second >= 0.1


SNAP_BEFORE_MS, SNAP_AFTER_MS = 60, 35  # where to look for the attack around a detected start
SNAP_TRIM_S = 0.25                      # how much of a slice's end may go to avoid the next attack


def find_attacks(audio: np.ndarray, sr: int, starts: list[float]) -> list[float]:
    """Where the attack near each detected note start begins (both in seconds).

    basic-pitch works in 12 ms steps and is often 10-30 ms late, which cuts into a
    note's attack. This looks for the moment around each start when the most
    energy appears, over 16 frequency bands and in 1 ms steps, and then goes back to
    where that rise begins. If nothing stands out (slow swells, dense mixes), it
    moves the start 15 ms earlier, about as much as such starts are late.
    """
    hop, win, lag = max(1, round(sr / 1000)), max(8, round(sr * 0.006)), 12
    window = np.hanning(win)
    edges = np.searchsorted(np.fft.rfftfreq(win, 1 / sr),
                            np.geomspace(150, min(16000, 0.475 * sr), 17))
    edges[0] = 1
    before = win + hop * (SNAP_BEFORE_MS + lag)
    attacks = []
    for start in starts:
        begin = min(int(round(start * sr)), audio.shape[0]) - before
        nearby = np.zeros(before + hop * SNAP_AFTER_MS)  # silent beyond the recording's ends
        part = audio[max(0, begin):begin + nearby.size].mean(axis=1)
        nearby[max(0, -begin):][:part.size] = part
        frames = np.lib.stride_tricks.sliding_window_view(nearby, win)[::hop]
        # Differencing brings out the highs, where attacks show best.
        frames = np.diff(frames, axis=1, prepend=frames[:, :1]) * window
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        bands = np.sqrt(np.add.reduceat(power, np.unique(edges[:-1]), axis=1))
        level = np.log1p(300 * bands / max(float(bands.max()), 1e-12))
        rise = np.maximum(level[lag:] - level[:-lag], 0).sum(axis=1)
        usual = float(np.median(rise))
        rise = np.maximum(rise - usual, 0)
        first = peak = int(rise.argmax())
        if rise[peak] > max(5, 4 * usual):  # real attacks reach about 5-50
            while first > max(0, peak - 25) and rise[first - 1] > 0.1 * rise[peak]:
                first -= 1
            attack = (begin + win + hop * (lag + first)) / sr - 0.001  # just before it's heard
        else:
            attack = start - 0.015
        attacks.append(max(0.0, attack))
    return attacks


def rank_and_select(
    takes: list[Take], rank_by: str, takes_per_pitch: int, sr: int = 44100,
    always: frozenset | set = frozenset(),
) -> list[Take]:
    """Score takes within each pitch, set take_rank, and keep the best N per pitch as well
    as those whose source is in `always`."""
    groups: dict[int, list[Take]] = {}
    for t in takes:
        groups.setdefault(t.pitch, []).append(t)

    max_dur_frames = MAX_SCORE_DURATION_S * sr
    kept = []
    for group in groups.values():
        metrics = {
            "confidence": [t.confidence for t in group],
            "isolation": [max(0.0, min(1.0, 1.0 - t.overlap_ratio)) for t in group],
            "rms": [10 ** (t.rms_db / 20) if t.rms_db > -math.inf else 0.0 for t in group],
            "peak": [10 ** (t.peak_db / 20) if t.peak_db > -math.inf else 0.0 for t in group],
            "duration": [min(float(t.end_frame - t.start_frame), max_dur_frames) for t in group],
        }
        # isolation is already an absolute 0-1 score; others normalize to best in group.
        rel = {
            k: vals if k == "isolation"
            else [v / max(vals) if max(vals) > 0 else 0.0 for v in vals]
            for k, vals in metrics.items()
        }
        for i, t in enumerate(group):
            if rank_by == "score":
                t.score = sum(w * rel[k][i] for k, w in SCORE_WEIGHTS.items())
            else:
                t.score = rel[rank_by][i]
        group.sort(key=lambda t: (-t.score, t.start_frame))
        for rank, t in enumerate(group, start=1):
            t.take_rank = rank
            t.takes_at_pitch = len(group)
        kept.extend(t for t in group if takes_per_pitch <= 0
                    or t.take_rank <= takes_per_pitch or t.source in always)
    return kept


# ---------------------------------------------------------------------------
# 5. Per-slice processing
# ---------------------------------------------------------------------------
def apply_gate(x: np.ndarray, sr: int, threshold_db: float, info: dict) -> np.ndarray:
    """Fade to silence wherever the level stays below threshold_db.

    The gate is open from just before a louder moment until 50 ms after it (so it
    doesn't flutter between the cycles of a low note), and opens and closes over
    20 ms."""
    hop = max(1, round(sr / 1000))  # work in steps of 1 ms
    level = np.maximum.reduceat(np.abs(x).max(axis=1), np.arange(0, x.shape[0], hop))
    loud = level >= 10 ** (threshold_db / 20)
    half = 10                       # half the 20 ms, which the smoothing below needs
    before, after = half + 1, half + 50
    is_open = np.convolve(loud, np.ones(before + 1 + after))[before:before + loud.size] > 0.5
    ramp = np.hanning(2 * half + 3)[1:-1]
    gain = np.convolve(np.pad(is_open.astype(float), half, mode="edge"), ramp / ramp.sum(), "valid")
    gain = np.round(gain, 6)        # exactly 1 where it's open
    info["gated_ms"] = round(np.count_nonzero(gain < 0.5) * hop / sr * 1000)
    if gain.min() == 1:
        return x
    gain = np.interp(np.arange(x.shape[0]), (np.arange(gain.size) + 0.5) * hop, gain)
    return x * gain[:, np.newaxis].astype(np.float32)


@functools.lru_cache(maxsize=64)
def _lufs_meter(sr: int, block: float):
    import pyloudnorm

    return pyloudnorm.Meter(sr, block_size=block)


def measure_lufs(x: np.ndarray, sr: int) -> float:
    """Integrated loudness (ITU-R BS.1770 via pyloudnorm).

    The standard 400 ms gating block is shortened for slices shorter than that,
    so short notes still get a K-weighted loudness estimate.
    """
    if x.shape[0] < 2 or not np.all(np.isfinite(x)):
        return -math.inf
    # One sample shorter than the slice, so float rounding can't make the block
    # longer than the audio (pyloudnorm rejects that).
    block = min(0.400, (x.shape[0] - 1) / sr)
    if block <= 0:
        return -math.inf
    try:
        return float(_lufs_meter(sr, block).integrated_loudness(x))
    except ValueError:
        return -math.inf


def loudness_db(x: np.ndarray, sr: int) -> float:
    """LUFS if pyloudnorm is installed, otherwise RMS in dBFS."""
    if importlib.util.find_spec("pyloudnorm") is not None:
        return measure_lufs(x, sr)
    return to_db(rms_of(x))


def normalize_loudness(
    x: np.ndarray, sr: int, target_lufs: float, info: dict,
    max_gain_db: float | None = MAX_GAIN_DB,
) -> np.ndarray:
    lufs = measure_lufs(x, sr)
    info["lufs_before"] = round(lufs, 2) if math.isfinite(lufs) else None
    if not math.isfinite(lufs):
        info["gain_db"] = 0.0  # silent slice: nothing to normalize
        return x
    gain_db = target_lufs - lufs
    if max_gain_db is not None and gain_db > max_gain_db:
        gain_db = max_gain_db
    info["gain_db"] = round(gain_db, 2)
    return (x * 10 ** (gain_db / 20)).astype(np.float32)


def compress(x: np.ndarray, sr: int, s: Settings, info: dict) -> np.ndarray:
    """Feed-forward peak compressor with linked channels and attack/release smoothing.

    Gain reduction is computed on 1 ms blocks and interpolated back to samples.
    """
    n = x.shape[0]
    hop = max(1, int(sr * 0.001))
    n_blocks = -(-n // hop)
    env = np.max(np.abs(x), axis=1)
    env = np.pad(env, (0, n_blocks * hop - n)).reshape(n_blocks, hop).max(axis=1)
    level_db = 20 * np.log10(np.maximum(env, 1e-9))
    over = np.maximum(level_db - s.comp_threshold_db, 0.0)
    target_gr = over * (1.0 - 1.0 / s.comp_ratio)

    a_att = math.exp(-hop / (sr * max(s.comp_attack_ms, 1e-3) / 1000))
    a_rel = math.exp(-hop / (sr * max(s.comp_release_ms, 1e-3) / 1000))
    gr = np.empty(n_blocks)
    g = 0.0
    for i, t in enumerate(target_gr):
        coef = a_att if t > g else a_rel
        g = coef * g + (1.0 - coef) * t
        gr[i] = g

    centers = np.arange(n_blocks) * hop + hop / 2
    gain = 10 ** (-np.interp(np.arange(n), centers, gr) / 20)
    y = x * gain[:, np.newaxis]
    makeup = s.comp_makeup_db
    if makeup is None:  # auto: bring loudness back to where it was before compression
        before, after = loudness_db(x, sr), loudness_db(y, sr)
        makeup = before - after if math.isfinite(before) and math.isfinite(after) else 0.0
    info["comp_max_gr_db"] = round(float(gr.max()) if n_blocks else 0.0, 2)
    info["comp_makeup_db"] = round(makeup, 2)
    return (y * 10 ** (makeup / 20)).astype(np.float32)


def estimate_offset_cents(x: np.ndarray, sr: int, midi: int) -> float | None:
    """Median detuning (cents) of the slice from its MIDI note, via librosa's pYIN.

    pYIN searches +/-2 semitones around the detected note (real notes drift and
    wobble, so a tighter search misses them), and only frames within +/-50 cents
    of the note are used. That keeps other notes in the mixed slice, and
    overtones basic-pitch reported as notes, from steering the estimate.
    Returns None when fewer than 3 frames qualify.
    """
    if midi < 12 or midi > 127:
        return None
    import librosa

    note_hz = float(librosa.midi_to_hz(midi))
    if note_hz > 0.45 * sr:
        return None  # within 10% of the highest frequency this sample rate holds, or above
    mono = x.mean(axis=1)
    if sr / note_hz < MIN_PITCH_PERIOD_SAMPLES:
        # pYIN's lag resolution is too coarse for such short periods (it can be
        # tens of cents off, or refuse the frequency outright), so upsample.
        from scipy.signal import resample_poly  # librosa depends on scipy

        factor = math.ceil(2 * MIN_PITCH_PERIOD_SAMPLES * note_hz / sr)
        mono = resample_poly(mono, factor, 1)
        sr *= factor
    fmin = float(librosa.midi_to_hz(midi - 2))
    fmax = float(librosa.midi_to_hz(midi + 2))
    # About four periods of the lowest searched pitch per analysis frame.
    frame_length = max(2048, 1 << math.ceil(math.log2(4 * sr / fmin)))
    # Trim brief attack/release edges so sharp transients or noisy tails don't skew the median.
    trim = min(int(round(0.030 * sr)), mono.shape[0] // 10)
    if trim > 0 and mono.shape[0] - 2 * trim >= frame_length // 2:
        mono = mono[trim:mono.shape[0] - trim]
    max_samples = int(round(MAX_PITCH_ANALYSIS_S * sr))
    if mono.shape[0] > max_samples:
        offset = (mono.shape[0] - max_samples) // 2
        mono = mono[offset:offset + max_samples]
    if mono.shape[0] < frame_length // 2:
        return None
    resolution, hop = 0.01, frame_length // 4  # 1-cent bins
    # pyin's default transition limit spans more bins than this window holds;
    # allow at most 1 semitone of movement per frame instead.
    max_rate = sr / (12 * hop)  # octaves per second
    f0, voiced, _ = librosa.pyin(mono, fmin=fmin, fmax=fmax, sr=sr,
                                 frame_length=frame_length, hop_length=hop,
                                 resolution=resolution, max_transition_rate=max_rate)
    cents = 1200 * np.log2(f0[voiced & np.isfinite(f0)] / librosa.midi_to_hz(midi))
    cents = cents[np.abs(cents) < 50]
    if cents.size < 3:
        return None
    return float(np.median(cents))


@functools.lru_cache(maxsize=4)
def _rubberband_engine_args(exe: str) -> tuple[str, ...]:
    """Probe Rubber Band once: --fine (R3 engine) requires Rubber Band 3.x."""
    try:
        result = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=5)
        match = re.search(r"(\d+)\.\d+", f"{result.stdout}\n{result.stderr}")
        if match and int(match.group(1)) >= 3:
            return ("--fine",)
    except (OSError, subprocess.SubprocessError):
        pass
    return ()


_RB_WARNED: set[str] = set()


def rubberband_shift(x: np.ndarray, sr: int, semitones: float, log=print) -> np.ndarray:
    """Formant-preserving pitch shift with the Rubber Band CLI (the engine
    pyrubberband wraps), using 32-bit float temp files to keep full resolution."""
    exe = shutil.which("rubberband")
    if exe is None:
        raise ToolMissing("Pitch correction needs the Rubber Band CLI on PATH")
    engine = _rubberband_engine_args(exe)
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td, "in.wav"), Path(td, "out.wav")
        sf.write(str(src), x, sr, subtype="FLOAT")
        cmd = [exe, "-q", *engine, "--formant", f"--pitch={semitones:.6f}",
               str(src), str(dst)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"rubberband failed: {result.stderr.strip()}")
        if not dst.exists():
            raise RuntimeError("rubberband exited cleanly without writing output audio")
        if not engine and "no-fine" not in _RB_WARNED:
            _RB_WARNED.add("no-fine")
            log("Rubber Band warning: --fine (R3 engine) not supported by this "
                "version; using its default engine")
        # Rubber Band also prints informational lines (e.g. "Using time ratio
        # ..."); pass on only the ones that look like problems.
        for line in result.stderr.strip().splitlines():
            if (re.search(r"warn|error|fail|cannot|unable|invalid", line, re.I)
                    and line not in _RB_WARNED):
                _RB_WARNED.add(line)
                log(f"Rubber Band warning: {line}")
        y, _ = sf.read(str(dst), dtype="float32", always_2d=True)
    n = x.shape[0]
    if y.shape[0] >= n:
        return y[:n]
    return np.pad(y, ((0, n - y.shape[0]), (0, 0)))


def _bends_too_much(bend_range_cents: float | None, s: Settings) -> bool:
    return (
        s.skip_bend_cents is not None
        and bend_range_cents is not None
        and bend_range_cents >= s.skip_bend_cents
    )


def pitch_correct(
    x: np.ndarray, sr: int, midi: int, s: Settings, info: dict,
    bend_range_cents: float | None = None, log=print,
) -> np.ndarray:
    if _bends_too_much(bend_range_cents, s):
        info["pitch_offset_cents"] = None
        info["pitch_shift_cents"] = 0.0
        return x
    offset = estimate_offset_cents(x, sr, midi)
    info["pitch_offset_cents"] = round(offset, 1) if offset is not None else None
    if offset is None or abs(offset) < s.pitch_tolerance_cents:
        info["pitch_shift_cents"] = 0.0
        return x
    info["pitch_shift_cents"] = round(-offset, 1)
    return rubberband_shift(x, sr, -offset / 100.0, log)


def correct_whole_recording(
    audio: np.ndarray, sr: int, notes: list, s: Settings, log=print,
    progress=lambda _fraction: None,
) -> tuple[np.ndarray, float | None, float]:
    """Pitch-correct the entire recording once, before slicing.

    Estimates the detuning of every kept note (except those --skip-bend-cents
    excludes), takes the median as the recording's overall tuning offset, and
    shifts the whole recording by the opposite amount (a pitch shift doesn't move
    the notes in time, so the detected note positions stay valid). Returns
    (audio, offset, shift) in cents.
    """
    offsets = []
    for n, (start_s, end_s, pitch, _conf, _overlap, bend_cents, *_source) in enumerate(notes):
        progress(n / len(notes))
        if _bends_too_much(bend_cents, s):
            continue
        seg = audio[int(start_s * sr):int(end_s * sr)]
        if seg.shape[0]:
            off = estimate_offset_cents(seg, sr, pitch)
            if off is not None:
                offsets.append(off)
    if not offsets:
        log("Pitch correction (before slicing): no stable pitch found; skipped")
        return audio, None, 0.0
    offset = float(np.median(offsets))
    if abs(offset) < s.pitch_tolerance_cents:
        log(f"Pitch correction (before slicing): recording is {offset:+.1f} cents "
            f"from the nearest semitones (within tolerance); unchanged")
        return audio, offset, 0.0
    log(f"Pitch correction (before slicing): recording is {offset:+.1f} cents off "
        f"(median of {len(offsets)} notes); shifting by {-offset:+.1f} cents")
    return rubberband_shift(audio, sr, -offset / 100.0, log), offset, -offset


def process_take(take: Take, sr: int, s: Settings, log=print) -> np.ndarray:
    """Gate -> normalize -> compress -> pitch-correct (stage=after) -> peak ceiling -> fades."""
    x, info = take.audio, take.processing
    if s.gate_threshold_db is not None:
        x = apply_gate(x, sr, s.gate_threshold_db, info)
    if s.normalize_lufs is not None:
        x = normalize_loudness(x, sr, s.normalize_lufs, info, max_gain_db=s.max_gain_db)
    if s.compress:
        x = compress(x, sr, s, info)
    if s.pitch_correct and s.pitch_correct_stage == "after":
        x = pitch_correct(x, sr, take.pitch, s, info,
                          bend_range_cents=take.bend_range_cents, log=log)
    if s.any_processing:
        ceiling = 10 ** (s.peak_ceiling_db / 20)
        peak = true_peak_of(x) if s.true_peak else peak_of(x)
        info["peak_limit_db"] = 0.0
        if peak > ceiling:
            info["peak_limit_db"] = round(to_db(ceiling / peak), 2)
            x = (x * (ceiling / peak)).astype(np.float32)
    fade_in = int(round(s.fade_in_ms / 1000.0 * sr))
    fade_out = int(round(s.fade_out_ms / 1000.0 * sr))
    out = apply_fades(x, fade_in, fade_out, curve=s.fade_curve)
    if (s.normalize_lufs is not None or s.compress) and importlib.util.find_spec("pyloudnorm"):
        lufs_after = measure_lufs(out, sr)
        info["lufs_after"] = round(lufs_after, 2) if math.isfinite(lufs_after) else None
    return out


# ---------------------------------------------------------------------------
# 6. Sampler exports
# ---------------------------------------------------------------------------
def key_zones(roots: list[int], mode: str) -> dict[int, tuple[int, int]]:
    """Map each root note to a (lokey, hikey) range."""
    roots = sorted(set(roots))
    if mode == "root":
        return {r: (r, r) for r in roots}
    zones = {}
    for i, r in enumerate(roots):
        lo = (roots[i - 1] + r) // 2 + 1 if i > 0 else max(0, r - ZONE_EDGE_SEMITONES)
        hi = (r + roots[i + 1]) // 2 if i < len(roots) - 1 else min(127, r + ZONE_EDGE_SEMITONES)
        zones[r] = (lo, hi)
    return zones


def velocity_ranges(count: int) -> list[tuple[int, int]]:
    """Split MIDI velocity 1..127 into `count` contiguous, non-overlapping ranges."""
    if count <= 1:
        return [(1, 127)]
    ranges = []
    for i in range(count):
        lo = 1 + (i * 127) // count
        hi = ((i + 1) * 127) // count if i < count - 1 else 127
        ranges.append((lo, max(lo, hi)))
    return ranges


def group_by_pitch(takes: list[Take], export_mode: str) -> dict[int, list[Take]]:
    """Group takes by pitch (lowest first). Within a pitch they are ordered best
    take first for round robins, or softest to loudest for velocity layers.
    Only the best MAX_GROUP_TAKES of a pitch are used."""
    by_pitch: dict[int, list[Take]] = {}
    for t in sorted(takes, key=lambda t: (t.pitch, t.take_rank)):
        group = by_pitch.setdefault(t.pitch, [])
        if len(group) < MAX_GROUP_TAKES[export_mode]:
            group.append(t)
    if export_mode == "velocity":
        for group in by_pitch.values():
            group.sort(key=lambda t: (t.rms_db, t.start_frame))
    return by_pitch


def write_sfz(
    path: Path,
    takes: list[Take],
    mode: str,
    export_mode: str = EXPORT_MODE,
    ampeg_release_s: float = AMPEG_RELEASE_S,
) -> None:
    """Write a plain SFZ instrument: one <group> per root note, one opcode per
    line, CRLF line endings, and sample paths that are bare filenames, so they
    resolve from the .sfz file's own folder. No comments, <control> or
    default_path, for the widest player compatibility (sforzando, sfizz,
    SFZ Studio and other mobile players)."""
    by_pitch = group_by_pitch(takes, export_mode)
    zones = key_zones(list(by_pitch), mode)
    lines = []
    for pitch, group in by_pitch.items():
        lo, hi = zones[pitch]
        lines += ["<group>", f"lokey={lo}", f"hikey={hi}", f"pitch_keycenter={pitch}",
                  f"ampeg_release={ampeg_release_s:g}"]
        if export_mode == "round-robin" and len(group) > 1:
            lines.append(f"seq_length={len(group)}")
        vel_bounds = velocity_ranges(len(group))
        for pos, (t, (lovel, hivel)) in enumerate(zip(group, vel_bounds), start=1):
            lines += ["<region>", f"sample={t.filename}"]
            if export_mode == "velocity":
                lines += [f"lovel={lovel}", f"hivel={hivel}"]
            elif len(group) > 1:
                lines.append(f"seq_position={pos}")
    path.write_bytes("".join(f"{line}\r\n" for line in lines).encode("ascii"))


def write_sampler_map(
    path: Path,
    takes: list[Take],
    sr: int,
    mode: str,
    source: str,
    export_mode: str = EXPORT_MODE,
    ampeg_release_s: float = AMPEG_RELEASE_S,
    naming: str = NOTE_NAMING,
) -> None:
    """Write the same zones and round-robin or velocity groups as JSON."""
    by_pitch = group_by_pitch(takes, export_mode)
    zones = key_zones(list(by_pitch), mode)
    zone_list = []
    for pitch, group in by_pitch.items():
        lo, hi = zones[pitch]
        entries = []
        vel_bounds = velocity_ranges(len(group))
        for pos, (t, (lovel, hivel)) in enumerate(zip(group, vel_bounds), start=1):
            entry = {
                "sample": t.filename,
                "take_rank": t.take_rank,
                "score": round(t.score, 4),
                "confidence": round(t.confidence, 4),
                "overlap_ratio": round(t.overlap_ratio, 4),
            }
            if export_mode == "velocity":
                entry["lovel"] = lovel
                entry["hivel"] = hivel
            else:
                entry["seq_position"] = pos
            entries.append(entry)
        prefix = "velocity_layer" if export_mode == "velocity" else "round_robin"
        zone_list.append({
            "root_note": pitch,
            "root_name": midi_to_note_name(pitch, naming),
            "lokey": lo,
            "hikey": hi,
            "export_mode": export_mode,
            f"{prefix}_count": len(group),
            "velocity_layers" if export_mode == "velocity" else "round_robin": entries,
        })
    label = "Ableton (MIDI 60 = C3)" if naming == "ableton" else "Standard (MIDI 60 = C4)"
    path.write_text(json.dumps({
        "version": __version__, "schema_version": SCHEMA_VERSION,
        "source": source, "sample_rate": sr, "zone_mode": mode,
        "export_mode": export_mode, "ampeg_release_s": ampeg_release_s,
        "note_naming": label, "zones": zone_list,
    }, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
@dataclass
class Choice:
    """Which detected notes get a slice: see choose_notes(). A note here is a tuple of
    (start, end, pitch, confidence, overlap, bend, source)."""
    notes: list[tuple]
    left_out: list[tuple[tuple, str, str]]  # (note, the setting that leaves it out, why)
    picked: set[tuple[int, float]]          # sources that get a slice whatever the settings say
    attacks: dict[float, float]             # detected start -> attack, when snapping to those
    keys: list[str]                         # the two musical keys that fit the notes best
    key_is_clear: bool


PICK_SLACK_S = 0.05  # how far other detector settings may move a note that was picked by hand


def source_of(event: tuple) -> tuple[int, float]:
    """What tells a detected note (start, end, pitch, ...) from all others."""
    return event[2], event[0]


def find_picks(picks: dict[tuple[int, float], bool],
               events: list[tuple]) -> dict[tuple[int, float], bool]:
    """The user's choices for these detected notes, by each note's own (pitch, start)."""
    found = {}
    for (pitch, start), wanted in picks.items():
        nearest = min((event[0] for event in events if event[2] == pitch),
                      key=lambda other: abs(other - start), default=math.inf)
        if abs(nearest - start) <= PICK_SLACK_S:
            found[pitch, nearest] = wanted
    return found


def choose_notes(note_events: list, listener: Listener, s: Settings, log=print, warn=print,
                 picks: dict[tuple[int, float], bool] | None = None) -> Choice:
    """Decide which detected notes get a slice, as far as that can be told before they're
    cut out and compared (see cut_takes).

    `picks` holds the user's own choices, by a note's (pitch, start): True gives it a
    slice whatever the settings say, and False leaves it out."""
    events: list[tuple[float, float, int, float, float | None]] = []
    onsets: dict[tuple[int, float], float] = {}
    out_of_range = 0
    for start, end, pitch, amp, *extra in note_events:
        pitch_int = int(pitch)
        if not 0 <= pitch_int <= 127:
            out_of_range += 1
            continue
        bends, onset = (*extra, None, None)[:2]
        events.append((
            float(start), float(end), pitch_int, float(amp), bend_range_cents_of(bends),
        ))
        if onset is not None:
            onsets[pitch_int, float(start)] = onset
    if out_of_range:
        warn(f"Skipped {out_of_range} detected note(s) outside MIDI range 0-127.")

    if s.merge_gap_ms is not None:
        before_merge = len(events)
        events = merge_close_same_pitch(events, s.merge_gap_ms)
        if len(events) < before_merge:
            log(f"Merged notes:  {before_merge - len(events)} same-pitch duplicate(s) "
                f"(gap <= {s.merge_gap_ms} ms)")
    listener.onset_threshold, listener.onsets = s.onset_threshold, onsets
    if s.audible_only or s.snap_edges:
        before_merge = len(events)
        events = join_split_notes(events, listener)
        if len(events) < before_merge:
            log(f"Joined notes:  {before_merge - len(events)} continued without a new attack")

    found = events
    reasons: dict[tuple[int, float], tuple[str, str]] = {}  # source -> (setting, why)
    confident = [event for event in events if event[3] >= s.min_confidence]
    if s.audible_only:
        events = leave_out_overtones(confident, listener, s.min_confidence)
        if len(events) < len(confident):
            log(f"Left out:      {len(confident) - len(events)} that a listener would hardly "
                "hear as notes, such as overtones")
        reasons.update((source_of(event), (
            "audible_only", "hardly heard as a note of its own, such as an overtone"))
            for event in set(confident) - set(events))
        confident = events
    reasons.update((source_of(event), ("min_confidence", f"confidence {event[3]:.2f} is below "
                                   f"Min confidence ({s.min_confidence:g})"))
                   for event in found if event[3] < s.min_confidence)

    overlaps = {source_of(event): overlap
                for event, overlap in zip(events, compute_overlap_ratios(events))}

    def note_from(event: tuple) -> tuple:
        return (*event[:4], overlaps.get(source_of(event)), event[4], source_of(event))

    picked = find_picks(picks or {}, found)
    unwanted = {source for source, wanted in picked.items() if not wanted}
    reasons.update(dict.fromkeys(unwanted, ("picks", "left out by you")))
    notes = [note_from(event) for event in confident if source_of(event) not in unwanted]
    if s.one_per_chord:
        strongest = strongest_of_chords(notes, listener)
        log(f"Chords:        {len(notes) - len(strongest)} note(s) left out, as each chord gets "
            "one slice, for its strongest note")
        reasons.update(dict.fromkeys(
            {note[-1] for note in notes} - {note[-1] for note in strongest},
            ("one_per_chord", "another note of its chord is stronger")))
        notes = strongest

    def flaw(note: tuple) -> tuple[str, str] | None:
        """The first of the other filters that a note doesn't pass, and why."""
        start, end, pitch, _amp, overlap, *_rest = note
        if (end - start) < s.min_duration_s:
            return "min_duration_s", f"shorter than Min duration ({s.min_duration_s * 1000:g} ms)"
        if s.min_note is not None and pitch < s.min_note:
            return "min_note", f"below Min note ({midi_to_note_name(s.min_note, s.note_naming)})"
        if s.max_note is not None and pitch > s.max_note:
            return "max_note", f"above Max note ({midi_to_note_name(s.max_note, s.note_naming)})"
        if s.max_overlap is not None and overlap > s.max_overlap:
            return "max_overlap", (f"other notes overlap {overlap:.0%} of it, and Max overlap "
                                   f"is {s.max_overlap:g}")
        return None

    candidates = []
    for note in notes:
        if reason := flaw(note):
            reasons[note[-1]] = reason
        else:
            candidates.append(note)

    if picked:
        chosen = {note[-1] for note in candidates}
        for event in found:
            source = source_of(event)
            if picked.get(source) and source not in chosen:
                others = [other for other in events if source_of(other) != source]
                overlaps[source] = compute_overlap_ratios([*others, event])[-1]
                candidates.append(note_from(event))
                reasons.pop(source, None)
        log(f"Your choices:  {len(picked) - len(unwanted)} note(s) added, "
            f"{len(unwanted)} left out")
    log(f"Notes kept:    {len(candidates)} "
        f"(min duration {s.min_duration_s}s, min confidence {s.min_confidence})")

    counts = Counter(c[2] for c in candidates)
    if counts:
        log("Pitches:       " + ", ".join(
            midi_to_note_name(p, s.note_naming) + (f" x{n}" if n > 1 else "")
            for p, n in sorted(counts.items())))

    keys, key_is_clear = estimate_key(confident)
    if keys:
        log("Key:           " + (f"{keys[0]} (estimate)" if key_is_clear
                                 else f"unclear, perhaps {keys[0]} or {keys[1]}"))

    starts = {event[0] for event in confident} | {note[0] for note in candidates}
    return Choice(
        notes=candidates,
        left_out=[(note_from(event), *reasons[source_of(event)])
                  for event in found if source_of(event) in reasons],
        picked=set(picked) - unwanted,
        attacks=listener.attacks_near(sorted(starts)) if s.snap_edges else {},
        keys=keys, key_is_clear=key_is_clear,
    )


def cut_takes(choice: Choice, audio: np.ndarray, sr: int, s: Settings,
              log=print) -> tuple[list[Take], list[Take]]:
    """Cut the chosen notes out of the recording, and keep the best takes of each pitch.

    Returns the takes that get a slice, in the order and with the names of their files,
    and a take for every other note, which says why that is left out."""
    pre = int(round(s.pre_roll_ms / 1000.0 * sr))
    tail = int(round(s.tail_ms / 1000.0 * sr))
    attacks = sorted(choice.attacks.values())

    def cut(note: tuple, left_out: str = "", why: str = "") -> Take:
        # NOTE: this slices the ORIGINAL mixed waveform. basic-pitch tells us
        # *when* each note sounds, but it does not separate sources, so any
        # other notes overlapping this time window (chords, bass, drums, reverb
        # tails, ...) will still be audible in the slice.
        start_s, end_s, pitch, conf, overlap, bend_cents, source = note
        end_frame = min(audio.shape[0], int(round(end_s * sr)) + tail)
        if start_s in choice.attacks:
            start_s = choice.attacks[start_s]
            # End just before the attack of a note that starts as this one ends, but
            # keep the minimum duration and at least half of the note.
            earliest = max(start_s + s.min_duration_s, (start_s + end_s) / 2, end_s - SNAP_TRIM_S)
            following = bisect_left(attacks, earliest)
            if following < len(attacks):
                end_frame = min(end_frame, int(round((attacks[following] - 0.004) * sr)))
        start_frame = max(0, int(round(start_s * sr)) - pre)
        return Take(
            pitch, midi_to_note_name(pitch, s.note_naming), conf, start_frame, end_frame,
            audio[start_frame:end_frame], overlap_ratio=overlap, bend_range_cents=bend_cents,
            source=source, left_out=left_out, why=why,
        )

    takes, others = [], []
    for note, left_out, why in (*((note, "", "") for note in choice.notes), *choice.left_out):
        take = cut(note, left_out, why)
        if take.end_frame <= take.start_frame:
            continue
        if left_out:
            others.append(take)
            continue
        take.peak_db = to_db(peak_of(take.audio))
        if s.gate_threshold_db is not None and take.peak_db < s.gate_threshold_db:
            take.left_out = "gate_threshold_db"  # the gate would silence all of it
            take.why = f"never gets as loud as the noise gate ({s.gate_threshold_db:g} dBFS)"
            others.append(take)
            continue
        take.rms_db = to_db(rms_of(take.audio))
        takes.append(take)
    if s.gate_threshold_db is not None:
        too_quiet = sum(take.left_out == "gate_threshold_db" for take in others)
        log(f"Noise gate:    {s.gate_threshold_db:g} dBFS (the recording's quietest parts reach "
            f"about {quietest_level(audio, sr):.0f}); {too_quiet} note(s) dropped as too quiet")

    kept = rank_and_select(takes, s.rank_by, s.takes_per_pitch, sr=sr, always=choice.picked)
    if s.takes_per_pitch > 0:
        log(f"Takes kept:    {len(kept)} (best {s.takes_per_pitch} per pitch, "
            f"ranked by {s.rank_by})")
    # Sort by pitch, then by time, so slice indices follow the browser order.
    kept.sort(key=lambda t: (t.pitch, t.start_frame))
    for idx, t in enumerate(kept, start=1):
        t.filename = f"{t.pitch:03d}_{t.note_name}_{idx:03d}.wav"
        if t.source in choice.picked:
            t.why = "added by you"
    for t in takes:
        if not t.filename:
            t.left_out = "takes_per_pitch"
            t.why = (f"ranked {t.take_rank} of {t.takes_at_pitch} takes of {t.note_name}, and "
                     f"Takes per pitch keeps {s.takes_per_pitch}")
            others.append(t)
    return kept, others


def _slice_entry(t: Take, sr: int) -> dict:
    slice_start, slice_end = t.start_frame / sr, t.end_frame / sr
    return {
        "filename": t.filename,
        "midi_note": t.pitch,
        "note_name": t.note_name,
        "start_time_s": round(slice_start, 4),
        "end_time_s": round(slice_end, 4),
        "duration_s": round(slice_end - slice_start, 4),
        "confidence": round(t.confidence, 4),
        "take_rank": t.take_rank,
        "takes_at_pitch": t.takes_at_pitch,
        "score": round(t.score, 4),
        "rms_db": round(t.rms_db, 2) if math.isfinite(t.rms_db) else None,
        "peak_db": round(t.peak_db, 2) if math.isfinite(t.peak_db) else None,
        **t.processing,
        "overlap_ratio": round(t.overlap_ratio, 4),
        "bend_range_cents": (
            round(t.bend_range_cents, 1) if t.bend_range_cents is not None else None
        ),
    }


def process(input_path: Path, parent_dir: Path, settings: Settings | None = None,
            log=print, progress=None,
            picks: dict[tuple[int, float], bool] | None = None) -> dict:
    """Detect notes in input_path and write slices to a new folder in parent_dir.

    `log` receives every progress message (the GUI passes a thread-safe one).
    `progress` is called often with the fraction done so far. It may raise an
    exception (such as Cancelled) to stop the run, which then leaves no output.
    `picks` adds or leaves out single notes: see choose_notes().
    Returns a summary dict (output folder, counts, settings, and one entry per slice).
    """
    s = settings or Settings()
    warnings: list[str] = []

    def stage(start: float, end: float):
        """Progress callback for a stage that takes the run from `start` to `end`."""
        return lambda fraction: progress and progress(start + (end - start) * fraction)

    def warn(msg: str) -> None:
        warnings.append(msg)
        if log is print:
            print(f"Warning: {msg}", file=sys.stderr)
        else:
            log(f"Warning: {msg}")

    log(f"Input file:    {input_path}")

    with tempfile.TemporaryDirectory() as td:
        audio, sr, analysis_path, decoder = load_audio(input_path, Path(td), log)
        total_frames, channels = audio.shape
        log(f"Audio:         {sr} Hz, {channels} channel(s), "
            f"{total_frames / sr:.2f} s (decoded with {decoder})")

        log("Running basic-pitch note detection (this can take a moment)...")
        note_events = detect_notes(analysis_path, s, stage(0.0, 1.0 if s.dry_run else 0.4))
    log(f"Notes detected: {len(note_events)}")

    choice = choose_notes(note_events, Listener(audio, sr), s, log, warn, picks)
    global_offset, global_shift = None, None
    slicing = stage(0.4, 1.0)
    if s.pitch_correct and s.pitch_correct_stage == "before" and choice.notes and not s.dry_run:
        audio, global_offset, global_shift = correct_whole_recording(
            audio, sr, choice.notes, s, log, stage(0.4, 0.8))
        slicing = stage(0.8, 1.0)
    takes, others = cut_takes(choice, audio, sr, s, log)
    if not takes:
        msg = (
            "No notes passed the filters."
            if s.dry_run
            else "No notes passed the filters; no slices were written."
        )
        warn(msg)

    slices: list[dict] = []
    summary = {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "dry_run": s.dry_run,
        "input_file": str(input_path),
        "decoder": decoder,
        "output_dir": None,
        "metadata_csv": None,
        "sfz": None,
        "sampler_map": None,
        "sample_rate": sr,
        "channels": channels,
        "notes_detected": len(note_events),
        "notes_passed_filters": len(choice.notes) - sum(
            take.left_out == "gate_threshold_db" for take in others),
        "notes_kept": len(takes),
        "estimated_key": choice.keys[0] if choice.key_is_clear else None,
        "global_pitch_offset_cents": None if global_offset is None else round(global_offset, 1),
        "global_pitch_shift_cents": None if global_shift is None else round(global_shift, 1),
        "settings": asdict(s),
        "warnings": warnings,
        "slices": slices,
    }
    if s.dry_run:
        for idx, t in enumerate(takes, start=1):
            slices.append(_slice_entry(t, sr))
            minutes, seconds = divmod(round(t.start_frame / sr, 2), 60)
            log(f"  [{idx:3d}/{len(takes)}] {t.filename:<16} {minutes:3.0f}:{seconds:05.2f} "
                f"{(t.end_frame - t.start_frame) / sr:6.2f} s  conf {t.confidence:.2f}  "
                f"overlap {t.overlap_ratio:4.0%}  take {t.take_rank}/{t.takes_at_pitch}")
        log(f"Dry run:       would write {len(slices)} slice(s) (no files created)")
        return summary

    parent_dir.mkdir(parents=True, exist_ok=True)
    out_dir = unique_output_dir(parent_dir, input_path.stem)
    out_dir.mkdir()

    csv_path = out_dir / "metadata.csv" if s.write_metadata else None
    sfz_path = out_dir / f"{input_path.stem}.sfz" if s.write_sfz else None
    map_path = out_dir / "sampler_map.json" if s.write_sampler_map else None
    written = [path for path in (csv_path, sfz_path, map_path) if path]
    try:
        for idx, t in enumerate(takes, start=1):
            slicing((idx - 1) / len(takes))
            segment = process_take(t, sr, s, log)
            if channels == 1:
                segment = segment[:, 0]  # write mono files as mono
            written.append(out_dir / t.filename)
            sf.write(str(written[-1]), segment, sr, subtype=OUTPUT_SUBTYPE)
            slices.append(_slice_entry(t, sr))
            log(f"  [{idx:3d}/{len(takes)}] {t.filename}")

        if csv_path:
            write_metadata_csv(csv_path, slices)
        if sfz_path:
            write_sfz(sfz_path, takes, s.zone_mode, s.export_mode, s.ampeg_release_s)
        if map_path:
            write_sampler_map(map_path, takes, sr, s.zone_mode, input_path.name,
                              s.export_mode, s.ampeg_release_s, s.note_naming)
    except BaseException:  # including Ctrl-C
        # Don't leave a partial folder that looks like a finished one. Remove only
        # what this run wrote; rmdir keeps the folder if anything else is in it.
        for path in written:
            with contextlib.suppress(OSError):
                path.unlink()
        with contextlib.suppress(OSError):
            out_dir.rmdir()
        raise

    limit = MAX_GROUP_TAKES[s.export_mode]
    crowded = [f"{midi_to_note_name(p, s.note_naming)} ({n})"
               for p, n in Counter(t.pitch for t in takes).items() if n > limit]
    if crowded and (sfz_path or map_path):
        warn(f"More takes of {', '.join(crowded)} than a sampler can map; the instrument uses "
             f"the best {limit} of each. Every WAV was still written.")

    log(f"Output folder: {out_dir}")
    summary["output_dir"] = str(out_dir)
    for key, path in (("metadata_csv", csv_path), ("sfz", sfz_path), ("sampler_map", map_path)):
        summary[key] = str(path) if path else None
    return summary


CSV_COLUMNS = [
    "filename", "midi_note", "note_name", "start_time_s", "end_time_s", "duration_s",
    "confidence", "take_rank", "takes_at_pitch", "score", "rms_db", "peak_db",
    "lufs_before", "gain_db", "comp_max_gr_db", "comp_makeup_db", "pitch_offset_cents",
    "pitch_shift_cents", "peak_limit_db", "lufs_after", "overlap_ratio", "bend_range_cents",
]


def write_metadata_csv(path: Path, slices: list[dict]) -> None:
    """The first seven columns are the original ones; processing columns are
    left empty when that step was off."""
    fixed4 = {"start_time_s", "end_time_s", "duration_s", "confidence", "score", "overlap_ratio"}
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for row in slices:
            writer.writerow([
                f"{row[c]:.4f}" if c in fixed4 and row.get(c) is not None
                else ("" if row.get(c) is None else row[c])
                for c in CSV_COLUMNS
            ])


# ---------------------------------------------------------------------------
# Checking settings, and presets
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Command-line mode
# ---------------------------------------------------------------------------
class JsonAwareArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits {"error": "..."} on stdout when --json is active."""

    def __init__(self, *args, json_mode: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.json_mode = json_mode

    def error(self, message: str):
        if self.json_mode:
            print(f"error: {message}", file=sys.stderr)
            print(json.dumps({"error": message}))
            sys.exit(2)
        super().error(message)


def build_parser(json_mode: bool = False) -> argparse.ArgumentParser:
    parser = JsonAwareArgumentParser(
        json_mode=json_mode,
        description=(
            "Detect notes with basic-pitch and slice audio files into one "
            "24-bit WAV per note, named for Ableton (060_C3_001.wav), plus "
            "metadata.csv, an SFZ instrument and sampler_map.json. "
            "With no INPUT, opens the GUI instead."
        ),
        epilog=(
            "examples:\n"
            "  python pitch_splitter.py song.wav -o ./out\n"
            "  python pitch_splitter.py song.mp3 -o ./out --min-confidence 0.2 --tail-ms 30\n"
            "  python pitch_splitter.py keys.m4a -o ./out --takes-per-pitch 3 --no-pitch-correct\n"
            "  python pitch_splitter.py song.wav -o ./out --raw   # every take, no processing\n"
            "  python pitch_splitter.py song.wav -o ./out --raw --best-only --pitch-correct \\\n"
            "      --pitch-correct-stage before\n"
            "  python pitch_splitter.py ./recordings -o ./out --preset my-preset.json\n"
            "  python pitch_splitter.py song.wav -o ./out --json > result.json\n"
            "\n"
            "exit codes: 0 success, 1 processing error, 2 bad arguments or missing tool, "
            "130 interrupted.\n"
            "With --json, progress goes to stderr and stdout holds only one JSON\n"
            "object: output_dir, sfz, sampler_map, notes_detected, notes_kept,\n"
            "settings, warnings, slices[]. On failure it is {\"error\": \"...\"}.\n"
            "For a folder or several files it is succeeded, failed, settings, warnings\n"
            "and results[], with one such object per file."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input", nargs="*", type=Path,
        help="audio file(s) to split (WAV, AIFF, FLAC; MP3, OGG, M4A and more via "
             "ffmpeg), or folders of them. Omit to open the GUI.",
    )
    parser.add_argument(
        "--gui", action="store_true",
        help="open the GUI (an INPUT or --preset given here is pre-filled; set other "
             "options in the window)",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="parent folder for the new <input_stem>_slices folder "
             "(created if missing; default: current directory)",
    )
    parser.add_argument(
        "--preset", type=Path, default=None, metavar="FILE",
        help="start from the settings in a preset saved by the GUI, or in a saved --json "
             "result; other flags override it",
    )

    # Each flag below is stored under the name of the Settings field it sets (except
    # --fade-ms, --best-only, --raw and --no-normalize) and is None unless given.
    g = parser.add_argument_group("detection and slicing")
    g.add_argument("--onset-threshold", type=float, default=None, metavar="0.05-0.95",
                   help="how sure the detector must be that a note starts; lower splits "
                        f"notes more, higher merges them (default: {ONSET_THRESHOLD})")
    g.add_argument("--frame-threshold", type=float, default=None, metavar="0.05-0.95",
                   help="how sure the detector must be that a note is sounding; lower finds "
                        f"more and longer notes (default: {FRAME_THRESHOLD})")
    g.add_argument("--min-duration", dest="min_duration_s", type=float, default=None,
                   metavar="SECONDS",
                   help=f"drop notes shorter than this (default: {MIN_NOTE_DURATION_S})")
    g.add_argument("--min-confidence", type=float, default=None, metavar="0-1",
                   help=f"drop notes below this amplitude/confidence (default: {MIN_CONFIDENCE}; "
                        "going lower also needs a lower --frame-threshold)")
    g.add_argument("--audible-only", action=argparse.BooleanOptionalAction, default=None,
                   help="keep only what a listener would hear as notes: leave out detections "
                        "that other notes' overtones explain, and rejoin notes that the "
                        f"detector split (default: {'on' if AUDIBLE_ONLY else 'off'}, "
                        "or off with --raw)")
    g.add_argument("--one-per-chord", action=argparse.BooleanOptionalAction, default=None,
                   help="make only one slice of each chord, for the note that is heard most "
                        "strongly, instead of one for each of its notes "
                        f"(default: {'on' if ONE_PER_CHORD else 'off'})")
    g.add_argument("--min-note", type=str, default=None, metavar="NOTE",
                   help="drop notes below this MIDI number or note name (e.g. 36 or C1; "
                        "octaves follow --note-naming)")
    g.add_argument("--max-note", type=str, default=None, metavar="NOTE",
                   help="drop notes above this MIDI number or note name (e.g. 96 or C6)")
    g.add_argument("--max-overlap", type=float, default=None, metavar="0-1",
                   help="drop notes overlapped by other notes more than this fraction (0-1)")
    g.add_argument("--merge-gap-ms", type=float, default=None, metavar="MS",
                   help="merge overlapping or close same-pitch detections within this gap (ms)")
    g.add_argument("--snap-edges", action=argparse.BooleanOptionalAction, default=None,
                   help="start each slice where its attack becomes audible, instead of where "
                        "the detector puts it (often 10-30 ms late), end it before the next "
                        "note's attack, and rejoin notes that the detector split (default: "
                        f"{'on' if SNAP_EDGES else 'off'})")
    g.add_argument("--pre-roll-ms", type=float, default=None, metavar="MS",
                   help=f"padding before each onset (default: {PRE_ROLL_MS})")
    g.add_argument("--tail-ms", type=float, default=None, metavar="MS",
                   help=f"padding after each note end (default: {TAIL_MS})")
    g.add_argument("--fade-ms", type=float, default=None, metavar="MS",
                   help=f"set both fade-in and fade-out length (default with --raw: {FADE_MS})")
    g.add_argument("--fade-in-ms", type=float, default=None, metavar="MS",
                   help=f"fade-in length to prevent clicks (default: {FADE_IN_MS}, "
                        f"or {FADE_MS} with --raw)")
    g.add_argument("--fade-out-ms", type=float, default=None, metavar="MS",
                   help=f"fade-out length to prevent clicks (default: {FADE_OUT_MS}, "
                        f"or {FADE_MS} with --raw)")
    g.add_argument("--fade-curve", choices=FADE_CURVES, default=None,
                   help=f"fade curve shape (default: {FADE_CURVE}, or linear with --raw)")

    g = parser.add_argument_group("take selection (per pitch, before processing)")
    g.add_argument("--takes-per-pitch", type=int, default=None, metavar="N",
                   help="keep only the N best takes of each pitch; extra kept takes "
                        f"become round robins or velocity layers; 0 = keep all "
                        f"(default: {TAKES_PER_PITCH}, or 0 with --raw)")
    g.add_argument("--best-only", action="store_true",
                   help="export only the single best take of each pitch (no round robins "
                        "or layers); same as --takes-per-pitch 1, and also applies with --raw")
    g.add_argument("--rank-by", choices=RANK_METRICS, default=None,
                   help="how takes are ranked; 'score' combines confidence, isolation, "
                        f"RMS, duration and peak (default: {RANK_BY})")

    g = parser.add_argument_group(
        "processing (on by default with conservative settings)")
    g.add_argument("--raw", action="store_true",
                   help="keep every detected note and take, and skip normalization, "
                        "compression and pitch correction (the original unprocessed "
                        "output); flags given alongside it still apply")
    g.add_argument("--gate-threshold-db", type=float, default=None, metavar="DB",
                   help="noise gate: silence what stays below this level (dBFS), and drop "
                        "notes that never reach it. Try 10 above the recording's noise, "
                        "which the log reports (default: "
                        f"{'off' if GATE_THRESHOLD_DB is None else GATE_THRESHOLD_DB})")
    g.add_argument("--normalize-lufs", type=float, default=None, metavar="LUFS",
                   help=f"loudness target for each slice (default: {NORMALIZE_LUFS}; "
                        "needs pyloudnorm)")
    g.add_argument("--max-gain-db", type=float, default=None, metavar="DB",
                   help=f"maximum positive loudness-normalization boost (default: {MAX_GAIN_DB}; "
                        "prevents very quiet bleed from amplifying noise)")
    g.add_argument("--no-normalize", action="store_true",
                   help="skip loudness normalization")
    g.add_argument("--compress", action=argparse.BooleanOptionalAction, default=None,
                   help=f"compress each slice after normalization (default: "
                        f"{'on' if COMPRESS else 'off'})")
    g.add_argument("--comp-threshold-db", type=float, default=None, metavar="DB",
                   help=f"compressor threshold (default: {COMP_THRESHOLD_DB})")
    g.add_argument("--comp-ratio", type=float, default=None, metavar="RATIO",
                   help=f"compressor ratio, >= 1 (default: {COMP_RATIO})")
    g.add_argument("--comp-attack-ms", type=float, default=None, metavar="MS",
                   help=f"compressor attack (default: {COMP_ATTACK_MS})")
    g.add_argument("--comp-release-ms", type=float, default=None, metavar="MS",
                   help=f"compressor release (default: {COMP_RELEASE_MS})")
    g.add_argument("--comp-makeup-db", type=float, default=None, metavar="DB",
                   help="gain added after compression (default: auto, which restores "
                        "each slice's loudness from before compression)")
    g.add_argument("--pitch-correct", action=argparse.BooleanOptionalAction, default=None,
                   help="snap each slice to the nearest semitone with Rubber Band, "
                        "preserving formants; needs librosa and the rubberband CLI (default: "
                        f"{'on' if PITCH_CORRECT else 'off'})")
    g.add_argument("--pitch-correct-stage", choices=("after", "before"), default=None,
                   help="after: correct each slice separately; before: measure the "
                        "whole recording's overall tuning and correct it once, then "
                        f"slice (default: {PITCH_CORRECT_STAGE})")
    g.add_argument("--pitch-tolerance-cents", type=float, default=None,
                   metavar="CENTS",
                   help=("skip correction when within this many cents "
                         f"(default: {PITCH_TOLERANCE_CENTS})"))
    g.add_argument("--skip-bend-cents", type=float, default=None, metavar="CENTS",
                   help="skip pitch correction when basic-pitch bend range >= this "
                        "(1/3-semitone resolution; default: off)")
    g.add_argument("--peak-ceiling-db", type=float, default=None, metavar="DB",
                   help="lower processed slices whose peak exceeds this dBFS "
                        f"(default: {PEAK_CEILING_DB}; only when processing is on)")
    g.add_argument("--true-peak", action=argparse.BooleanOptionalAction, default=None,
                   help="use 4x-oversampled inter-sample peak for --peak-ceiling-db "
                        f"(needs scipy; default: {'on' if TRUE_PEAK else 'off'})")

    g = parser.add_argument_group("naming and export")
    g.add_argument("--note-naming", choices=("ableton", "standard"), default=None,
                   help="ableton: MIDI 60 = C3; standard: MIDI 60 = C4 "
                        f"(default: {NOTE_NAMING})")
    g.add_argument("--zone-mode", choices=("spread", "root"), default=None,
                   help="spread: zones fill the keys between root notes; root: each "
                        f"zone is only its root key (default: {ZONE_MODE})")
    for flag, what, default in (("metadata", "metadata.csv", WRITE_METADATA),
                                ("sampler-map", "sampler_map.json", WRITE_SAMPLER_MAP),
                                ("sfz", "the .sfz instrument", WRITE_SFZ)):
        g.add_argument(f"--{flag}", dest=f"write_{flag.replace('-', '_')}", default=None,
                       action=argparse.BooleanOptionalAction,
                       help=f"write {what} (default: {'on' if default else 'off'})")
    g.add_argument("--export-mode", choices=EXPORT_MODES, default=None,
                   help="round-robin: multiple takes cycle; velocity: map takes "
                        f"softest-to-loudest across lovel/hivel (default: {EXPORT_MODE})")
    g.add_argument("--ampeg-release", dest="ampeg_release_s", type=float, default=None,
                   metavar="SECONDS",
                   help=f"SFZ ampeg_release time (default: {AMPEG_RELEASE_S})")

    parser.add_argument("--dry-run", action="store_true",
                        help="detect, filter, and rank notes without writing files or processing")
    parser.add_argument("--json", action="store_true",
                        help="print a JSON summary to stdout; progress goes to stderr")
    return parser


# What --raw changes: every take, the original edges and fades, and no processing.
RAW_SETTINGS = {
    "audible_only": False, "one_per_chord": False, "snap_edges": False,
    "fade_in_ms": FADE_MS, "fade_out_ms": FADE_MS, "fade_curve": "linear",
    "takes_per_pitch": 0, "gate_threshold_db": None, "normalize_lufs": None,
    "compress": False, "pitch_correct": False,
}


def settings_from_args(args: argparse.Namespace,
                       parser: argparse.ArgumentParser) -> tuple[Settings, list[str]]:
    """Build Settings from the flags; returns (settings, warnings).

    The defaults are overridden by --preset, then --raw, then every other flag."""
    if args.no_normalize and args.normalize_lufs is not None:
        parser.error("--no-normalize and --normalize-lufs can't be used together")
    if args.best_only and args.takes_per_pitch not in (None, 1):
        parser.error("--best-only can't be combined with --takes-per-pitch other than 1")

    warnings: list[str] = []
    try:
        values = asdict(Settings())
        if args.preset is not None:
            try:
                preset, warnings = read_preset(args.preset)
            except (OSError, ValueError) as exc:
                raise ValueError(f"couldn't load preset {args.preset}: {exc}") from None
            values = asdict(preset)
        if args.raw:
            values.update(RAW_SETTINGS)
        if args.fade_ms is not None:
            values["fade_in_ms"] = values["fade_out_ms"] = check_setting(
                "fade_in_ms", args.fade_ms, lambda _name: "--fade-ms")
        if args.no_normalize:
            values["normalize_lufs"] = None
        if args.best_only:
            values["takes_per_pitch"] = 1
        values.update({name: value for name, value in vars(args).items()
                       if name in values and value is not None})
        for name in ("min_note", "max_note"):
            if isinstance(values[name], str):
                values[name] = parse_note_name(values[name], values["note_naming"])
        settings = check_settings(values, flag_label)
    except ValueError as exc:
        parser.error(str(exc))

    if settings.normalize_lufs is None and args.max_gain_db is not None:
        warnings.append("--max-gain-db ignored because normalization is disabled")
    if not settings.compress and any(
        getattr(args, n) is not None
        for n in ("comp_threshold_db", "comp_ratio", "comp_attack_ms",
                  "comp_release_ms", "comp_makeup_db")
    ):
        warnings.append("compressor options ignored because compression is disabled")
    if not settings.pitch_correct and (
        args.pitch_tolerance_cents is not None
        or args.skip_bend_cents is not None
        or args.pitch_correct_stage is not None
    ):
        warnings.append("pitch-correction options ignored because pitch correction is disabled")
    if not settings.any_processing and (args.peak_ceiling_db is not None or args.true_peak):
        warnings.append("peak-ceiling options ignored because all processing is disabled")

    if not settings.dry_run:
        explicit = set()
        if args.normalize_lufs is not None:
            explicit.add("normalize")
        if args.pitch_correct:
            explicit.add("pitch_correct")
        if args.true_peak:
            explicit.add("true_peak")
        try:
            warnings.extend(drop_unavailable_steps(settings, explicit))
        except ToolMissing as exc:
            parser.error(str(exc))
    return settings, warnings


def expand_input(path: Path) -> list[Path]:
    """The file itself, or a folder's audio files (not subfolders or hidden files,
    such as the "._song.wav" ones macOS writes to external drives)."""
    if path.is_dir():
        return sorted(f for f in path.iterdir()
                      if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS
                      and not f.name.startswith("."))
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"Not found: {path}")


def run_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if isinstance(parser, JsonAwareArgumentParser):
        parser.json_mode = args.json
    files = []
    for path in args.input:
        try:
            found = expand_input(path)
        except FileNotFoundError:
            parser.error(f"input file not found: {path}")
        except OSError as exc:
            parser.error(f"can't read {path}: {exc}")
        if not found:
            parser.error(f"no audio files in {path}")
        files += found
    settings, warnings = settings_from_args(args, parser)
    output_parent = args.output_dir if args.output_dir is not None else Path.cwd()
    for w in warnings:
        print(f"Warning: {w}", file=sys.stderr)

    # The arguments decide, not how many files a folder holds, so that scripts
    # know which JSON to expect.
    if len(args.input) > 1 or args.input[0].is_dir():
        return run_batch(files, output_parent, settings, warnings, args.json)
    input_path = files[0]
    try:
        if args.json:
            # Keep stdout clean for the JSON (basic-pitch prints to stdout too).
            with contextlib.redirect_stdout(sys.stderr):
                summary = process(input_path, output_parent, settings)
            summary["warnings"] = warnings + summary.get("warnings", [])
            print(json.dumps(summary, indent=2))
        else:
            process(input_path, output_parent, settings)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        if args.json:
            print(json.dumps({"error": "Interrupted", "warnings": warnings}))
        return 130
    except Exception as exc:
        traceback.print_exc()
        if args.json:
            payload = {"error": f"{type(exc).__name__}: {exc}"}
            if warnings:
                payload["warnings"] = warnings
            print(json.dumps(payload))
        return 1
    return 0


def run_batch(files: list[Path], output_parent: Path, settings: Settings,
              warnings: list[str], as_json: bool) -> int:
    """Process several files with the same settings. One that fails doesn't stop
    the others. Returns the exit code."""
    results: list[dict] = []
    interrupted = False
    # Keep stdout clean for the JSON, as in run_cli().
    with contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext():
        for n, path in enumerate(files, start=1):
            print(f"\n=== [{n}/{len(files)}] {path.name} ===")
            try:
                results.append(process(path, output_parent, settings))
            except KeyboardInterrupt:
                print("Interrupted.", file=sys.stderr)
                interrupted = True
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"ERROR processing {path.name}: {error}", file=sys.stderr)
                results.append({"input_file": str(path), "error": error})
        failed = sum("error" in r for r in results)
        print(f"\nDone: {len(results) - failed} of {len(files)} file(s) processed"
              + (f", {failed} failed" if failed else ""))
    if as_json:
        print(json.dumps({
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            **({"error": "Interrupted"} if interrupted else {}),
            "succeeded": len(results) - failed,
            "failed": failed,
            "settings": asdict(settings),
            "warnings": warnings,
            "results": results,
        }, indent=2))
    return 130 if interrupted else 1 if failed else 0


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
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


def format_number(value: float | None) -> str:
    """Shortest text that reads back as exactly `value` (blank for None)."""
    if value is None:
        return ""
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def clock(seconds: float, digits: int = 2) -> str:
    """Minutes and seconds, such as 1:02.50."""
    minutes, seconds = divmod(round(seconds, digits), 60)
    return f"{minutes:.0f}:{seconds:0{digits + 3 if digits else 2}.{digits}f}"


def count_of(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def no_log(_message) -> None:
    """For functions that report what they do, when nobody needs to know."""


def version_of(path: Path) -> tuple[int, int] | None:
    """Changes when the file does. None if it isn't there."""
    try:
        about = os.stat(path)
    except OSError:
        return None
    return about.st_size, about.st_mtime_ns


class Recording:
    """An input file, decoded, and what has been measured in it so far."""

    def __init__(self, path: Path, folder: Path):
        self.path, self.version = path, version_of(path)
        self.audio, self.sr, self.analysis_path, _decoder = load_audio(path, folder, no_log)
        self.duration = self.audio.shape[0] / self.sr
        self.quietest_db = quietest_level(self.audio, self.sr)
        self.listener = Listener(self.audio, self.sr)
        # The peak level of each millisecond or so, to draw the waveform from
        hop = max(1, round(self.sr / 1000))
        self.peak_s = hop / self.sr
        self.peaks = (np.maximum.reduceat(np.abs(self.audio).max(axis=1),
                                          np.arange(0, self.audio.shape[0], hop))
                      if self.audio.size else np.zeros(1))

    def __str__(self) -> str:
        channels = self.audio.shape[1]
        return (f"{clock(self.duration)}  ·  {self.sr / 1000:g} kHz "
                + {1: "mono", 2: "stereo"}.get(channels, f"{channels} channels"))


@dataclass
class Plan:
    """What a run would make of a recording."""
    recording: Recording
    picks: dict[tuple[int, float], bool]
    choice: Choice
    slices: list[Take]
    others: list[Take]  # the notes that don't become slices


def describe_take(take: Take, sr: int, separator: str = "  ·  ") -> str:
    """What there is to say about a take."""
    parts = [f"{take.note_name} at {clock(take.start_frame / sr)}, "
             f"{(take.end_frame - take.start_frame) / sr:.2f} s long",
             f"confidence {take.confidence:.2f}" + (
                 "" if take.overlap_ratio is None else f", {take.overlap_ratio:.0%} overlapped")]
    if take.left_out:
        parts.append(f"No slice: {take.why}")
    elif take.takes_at_pitch > 1:
        parts.append(f"ranked {take.take_rank} of {take.takes_at_pitch} takes of {take.note_name}")
    else:
        parts.append(f"the only take of {take.note_name}")
    if take.why and not take.left_out:
        parts[-1] += f", {take.why}"
    return separator.join(parts)


def describe_processing(info: dict) -> str:
    """What processing did to a slice."""
    parts = []
    if "gain_db" in info:
        parts.append(f"{info['gain_db']:+.1f} dB of gain")
    if "comp_max_gr_db" in info:
        parts.append(f"compressed by up to {info['comp_max_gr_db']:.1f} dB")
    if "pitch_shift_cents" in info:
        shift, offset = info["pitch_shift_cents"], info["pitch_offset_cents"]
        parts.append(f"pitch moved by {shift:+.0f} cents" if shift
                     else "pitch left alone" if offset is None else "pitch already in tune")
    if info.get("peak_limit_db"):
        parts.append(f"{info['peak_limit_db']:.1f} dB for the peak ceiling")
    if info.get("gated_ms"):
        parts.append(f"{info['gated_ms']} ms silenced by the gate")
    return "Processing: " + ", ".join(parts) if parts else "Without processing"


class Player:
    """Plays one sound at a time, with a player that the system already has."""
    COMMANDS = (("afplay",), ("pw-play",), ("paplay",), ("aplay", "-q"),
                ("ffplay", "-nodisp", "-autoexit", "-loglevel", "error"), ("play", "-q"))

    def __init__(self):
        found = ([shutil.which(name), *options] for name, *options in self.COMMANDS)
        self.command = next((command for command in found if command[0]), None)
        self.process: subprocess.Popen | None = None

    @property
    def available(self) -> bool:
        return os.name == "nt" or self.command is not None

    def play(self, path: Path) -> None:
        self.stop()
        if os.name == "nt":
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            self.process = subprocess.Popen(
                [*self.command, str(path)], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def stop(self) -> None:
        if os.name == "nt":
            import winsound
            winsound.PlaySound(None, 0)
        elif self.process:
            self.process.kill()
            self.process.communicate()
            self.process = None

    @property
    def busy(self) -> bool:
        """Whether the sound is still going, as far as can be told."""
        return self.process is not None and self.process.poll() is None

    def fault(self) -> str:
        """What went wrong, if the player gave up."""
        if self.process is None or not self.process.poll():
            return ""
        process, self.process = self.process, None
        message = process.communicate()[1].strip() or f"{self.command[0]} failed"
        return message.splitlines()[-1]


# Colors of the note map, for light and dark windows. Blue is for slices only.
LIGHT = {"surface": "#ffffff", "shade": "#f5f5f5", "grid": "#e7e7e7", "axis": "#c2c2c2",
         "dim": "#666666", "ink": "#191919", "slice": "#257de0", "rest": "#a8a8a8",
         "glow": "#dcebfb"}
DARK = {"surface": "#191919", "shade": "#212121", "grid": "#303030", "axis": "#474747",
        "dim": "#9c9c9c", "ink": "#efefef", "slice": "#338ced", "rest": "#666666",
        "glow": "#1d3450"}
# How its legend sums up the notes that a setting leaves out
LEFT_OUT_AS = {
    "takes_per_pitch": "lower-ranked", "audible_only": "overtones", "min_confidence": "unsure",
    "min_duration_s": "too short", "one_per_chord": "other chord notes", "min_note": "too low",
    "max_note": "too high", "max_overlap": "overlapped", "gate_threshold_db": "too quiet",
}


class NoteMap:
    """A picture of a recording: its waveform, and below that every note found in it, by
    time and pitch. Notes that become slices are blue, the others gray, and those that the
    user left out are hollow.

    It shows the seconds from `left` to `right`. Its callbacks are select(take) for a click
    on a note (or beside them: None), toggle(take) for a double click, and listen(seconds)
    for a click on the waveform."""
    TICKS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600)

    def __init__(self, parent, select, toggle, listen):
        import tkinter as tk
        from tkinter import font, ttk
        self.select, self.toggle, self.listen = select, toggle, listen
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
        self.playhead: float | None = None
        # What draw() has drawn: how big the picture is, where the notes end, the takes and
        # their boxes, and the take that the pointer is at
        self.width, self.bottom = 600, 0.0
        self.drawn: list[Take] = []
        self.boxes = np.zeros((0, 4))
        self.pointed: Take | None = None
        self.takes: list[Take] = []
        self.naming = NOTE_NAMING
        self.selected: tuple[int, float] | None = None  # a take's source
        self.message, self.progress, self.action = "", None, None
        self.show_recording(None)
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
    def show_recording(self, recording: Recording | None) -> None:
        self.recording = recording
        self.duration = recording.duration if recording else 0.0
        self.takes = []
        self.left, self.right = 0.0, self.duration
        self.redraw()

    def show_notes(self, takes: list[Take], naming: str, selected) -> None:
        self.takes, self.naming, self.selected = takes, naming, selected
        self.redraw()

    def say(self, message: str, progress: float | None = None, action=None) -> None:
        """Show a message while there are no notes, and how far finding them is. `action` is
        what a click on it does, if anything."""
        self.message, self.progress, self.action = message, progress, action
        self.redraw()

    def highlight(self, source: tuple[int, float] | None) -> None:
        """Mark a take as selected, and move there if it's out of sight."""
        self.selected = source
        take = self.selected_take()
        if take:
            start, _y, end, _y = self._sides_of(take, 0, 0)
            if end < self.keys or start > self.width:
                span = self.right - self.left
                self.look_at(take.start_frame / self.recording.sr - span / 4, span)
        self.redraw()

    def selected_take(self) -> Take | None:
        return next((take for take in self.takes if take.source == self.selected), None)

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
                         cursor="hand2" if self.action and not self.takes else "")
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
        selected = self.selected_take()
        if selected:
            canvas.create_rectangle(*self._sides_of(selected, self.ruler, self.bottom),
                                    fill=colors["glow"], width=0)
        self._draw_times(colors)
        self._draw_waveform(colors)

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
                canvas.create_rectangle(box, fill=colors["rest" if take.left_out else "slice"],
                                        width=0)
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
        return (self.x_of(take.start_frame / self.recording.sr), upper,
                self.x_of(take.end_frame / self.recording.sr), lower)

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
        peaks, peak_s = self.recording.peaks, self.recording.peak_s
        shown = peaks[int(self.left / peak_s):math.ceil(self.right / peak_s)]
        columns = min(self.width - self.keys, shown.size)
        if columns < 2:
            return
        levels = np.maximum.reduceat(shown, np.arange(columns) * shown.size // columns)
        reach = 0.5 + levels / max(1e-9, float(peaks.max())) * (self.wave / 2 - 5)
        x, middle = np.linspace(self.keys, self.width, columns), self.ruler + self.wave / 2
        above, below = np.stack([x, middle - reach], axis=1), np.stack([x, middle + reach], axis=1)
        self.canvas.create_polygon(np.concatenate([above, below[::-1]]).ravel().tolist(),
                                   fill=colors["rest"])

    def _draw_legend(self, y: float, colors: dict) -> None:
        """How many notes become slices, and why the others don't."""
        reasons = Counter(take.left_out for take in self.takes if take.left_out)
        by_hand, rest = reasons.pop("picks", 0), sum(reasons.values())
        entries = [("slice", "slice", count_of(len(self.takes) - by_hand - rest, "slice"))]
        if by_hand:
            entries.append(("surface", "slice", f"{by_hand} left out by you"))
        if rest:
            entries.append(("rest", "rest", f"{rest} left out: " + ", ".join(
                f"{number} {LEFT_OUT_AS[setting]}" for setting, number in reasons.most_common())))
        x = self.keys
        for fill, outline, text in entries:
            self.canvas.create_rectangle(x, y - 4, x + 8, y + 4, fill=colors[fill],
                                         outline=colors[outline])
            label = self.canvas.create_text(x + 13, y, anchor="w", text=text, fill=colors["dim"],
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

    def _point(self, event) -> None:
        self._point_at(self.take_at(event.x, event.y), event.x)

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
            0, 0, anchor="nw", text=describe_take(take, self.recording.sr, "\n"), width=400,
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
        self.canvas.focus_set()
        take = self.take_at(event.x, event.y)
        if take:
            self.select(take)
        else:
            self.grabbed = event.x, self.left, False

    def _drag(self, event) -> None:
        if self.grabbed:
            x, left, moved = self.grabbed
            if moved or abs(event.x - x) > 3:
                self.grabbed = x, left, True
                self.look_at(left - (event.x - x) / self.scale, self.right - self.left)

    def _release(self, event) -> None:
        grabbed, self.grabbed = self.grabbed, None
        if not grabbed or grabbed[2]:  # it wasn't a click, or it was on a note
            return
        if self.duration and event.y < self.ruler + self.wave and event.x >= self.keys:
            self.listen(self.time_at(event.x))
        elif self.action and not self.takes:
            self.action()
        else:
            self.select(None)

    def _double_click(self, event) -> None:
        take = self.take_at(event.x, event.y)
        if take:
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
        in_order = sorted(self.takes, key=lambda take: (take.start_frame, take.pitch))
        if now is None:
            take = next((take for take in in_order
                         if take.start_frame / self.recording.sr >= self.left), in_order[-1])
        elif later:
            place = next(i for i, take in enumerate(in_order) if take is now) + later
            take = in_order[min(max(place, 0), len(in_order) - 1)]
        else:
            def far(take: Take) -> tuple:
                apart = abs(take.start_frame - now.start_frame) / self.recording.sr
                return apart > 0.5, abs(take.pitch - now.pitch), apart
            take = min((take for take in self.takes if (take.pitch - now.pitch) * higher > 0),
                       key=far, default=now)
        self.select(take)


class TakeTable:
    """A list of takes that can be sorted by any column. Each has a tick box that says
    whether it becomes a slice.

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
        "rank": ("Take", 65, lambda take, _sr: f"{take.take_rank} of {take.takes_at_pitch}"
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
    def name_of(source: tuple[int, float] | None) -> str:
        return f"{source[0]} {source[1]!r}" if source else ""

    def show(self, takes: list[Take], sr: int, selected: tuple[int, float] | None) -> None:
        """List these takes, without moving away from the ones that can be seen."""
        if self.sort_by:
            takes = sorted(takes, key=self.COLUMNS[self.sort_by][-1], reverse=self.descending)
        self.sr, self.takes = sr, {self.name_of(take.source): take for take in takes}
        self.selected = self.name_of(selected) if self.name_of(selected) in self.takes else ""
        rows = [(name, not take.left_out,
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

    def highlight(self, source: tuple[int, float] | None) -> bool:
        """Select this take's row. Returns whether it's in this table."""
        name = self.name_of(source)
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
        self.show(list(self.takes.values()), self.sr, chosen.source if chosen else None)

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


def tick_boxes(parent, outline: str = "#8a8a8a", fill: str = LIGHT["slice"]) -> dict:
    """Pictures of a tick box, by whether it's ticked."""
    import tkinter as tk
    boxes = {ticked: tk.PhotoImage(master=parent, width=13, height=13) for ticked in (False, True)}
    for side in ((0, 0, 13, 1), (0, 12, 13, 13), (0, 0, 1, 13), (12, 0, 13, 13)):
        boxes[False].put(outline, to=side)
    boxes[True].put(fill, to=(0, 0, 13, 13))
    for x, y in ((3, 6), (4, 7), (5, 8), (6, 7), (7, 6), (8, 5), (9, 4)):
        boxes[True].put("#ffffff", to=(x, y - 1, x + 1, y + 1))
    return boxes


class SliderRow:
    """One setting of the form: a slider, and a field for typing an exact value. A `bend`
    over 1 gives small values more room on the slider, and `grain` is what it rounds to.

    A setting that can be off (`off` is the word for that) has a tick box for its label.
    While it's off, its field is blank. For whoever switches the whole step on and off,
    a row works like a ttk widget: see state()."""

    def __init__(self, parent, label: str, var, low: float, high: float, step: float,
                 unit="", *, grain: float | None = None, bend: float = 1.0, off: str = "",
                 suggest=str, notes=None, default: str = "", indent: int = 0):
        import tkinter as tk
        from tkinter import ttk
        self.var, self.low, self.high, self.bend = var, low, high, bend
        self.grain = grain or step
        self.unit = unit if callable(unit) else lambda _text: unit
        self.off, self.suggest, self.default = off, suggest, default
        # Notes are shown by name, everything else as a number
        self.read, self.show = notes or (float, format_number)
        self.allowed = True  # whether the step that it belongs to is on
        self.before = ""     # its value before it was switched off
        self.ticked = tk.BooleanVar(parent)
        self.position = tk.DoubleVar(parent)
        self.label = (ttk.Checkbutton(parent, text=label, variable=self.ticked, command=self._tick)
                      if off else ttk.Label(parent, text=label))
        self.slider = ttk.Scale(parent, variable=self.position, command=self._slide, length=110)
        self.field = ttk.Spinbox(parent, textvariable=var, width=7, increment=step,
                                 from_=low, to=high * 10 if high > 1 else high)
        if notes:
            self.field.configure(values=[self.show(pitch) for pitch in range(low, high + 1)])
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

    def _reset(self, _event) -> str:
        if self.slider.instate(["!disabled"]):
            self.var.set(self.default)
        return "break"

    def _tick(self) -> None:
        if self.ticked.get():
            self.var.set(self.before or self.suggest())
        else:
            self.before = self.var.get().strip()
            self.var.set("")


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
# What the Info box says about each setting
HELP = {
    "min_confidence": "Leaves out notes that basic-pitch is less sure of. To get notes below "
                      "0.3, lower the frame threshold too.",
    "onset_threshold": "How sure basic-pitch must be that a note starts. Lower splits notes "
                       "more: try it when repeated notes come out as one. Higher merges them.",
    "frame_threshold": "How sure basic-pitch must be that a note is sounding. Lower finds more "
                       "and longer notes, but well below 0.2 mostly noise.",
    "min_duration_s": "Leaves out shorter notes. Those under about 35 ms are never found.",
    "audible_only": "Leaves out what you wouldn't hear as a note of its own, such as "
                    "overtones, and joins notes that basic-pitch split. If real notes are "
                    "missing, turn this off.",
    "one_per_chord": "Makes one slice of each chord, named after the note that is heard most "
                     "strongly, instead of one for each of its notes.",
    "min_note": "Leaves out lower notes. Type a name such as C1 or F#4, or a MIDI number.",
    "max_note": "Leaves out higher notes. Type a name such as C1 or F#4, or a MIDI number.",
    "max_overlap": "Leaves out notes when others sound during more than this part of them. "
                   "At 0, only notes that sound alone are left.",
    "merge_gap_ms": "Makes one note of two at the same pitch, if the gap between them is no "
                    "longer than this.",
    "takes_per_pitch": "How many slices to keep of each note, best first. Several become round "
                       "robins or velocity layers: see Export. 0 keeps all of them.",
    "rank_by": "What makes a take better than others. The score weighs up confidence, how "
               "much it sounds alone (isolation), loudness (RMS), length and peak.",
    "snap_edges": "Starts each slice where you begin to hear it, and ends it before the next "
                  "note's attack. basic-pitch's own times are often 10 to 30 ms late.",
    "pre_roll_ms": "How much of the recording to keep before each note.",
    "tail_ms": "How much of the recording to keep after each note.",
    "fade_in_ms": "Prevents a click at the start. A long one softens the attack.",
    "fade_out_ms": "Prevents a click at the end.",
    "fade_curve": "Cosine starts and ends gently. Linear changes at the same rate throughout.",
    "gate_threshold_db": "Silences what stays below this level, and leaves out notes that never "
                         "reach it. It belongs between the noise and the quietest notes, so it "
                         "starts out 10 dB above the quietest parts of the recording.",
    "normalize_lufs": "Brings all slices to the same loudness.",
    "max_gain_db": "The most that a quiet slice gets turned up, because its noise comes up too.",
    "compress": "Turns the loudest moments of each slice down.",
    "comp_threshold_db": "Compression turns down what is louder than this.",
    "comp_ratio": "How much it does that: at 4, what is 4 dB over the threshold ends up "
                  "1 dB over it.",
    "comp_attack_ms": "How fast it responds. A slow attack lets the start of a note through.",
    "comp_release_ms": "How fast it lets go again.",
    "comp_makeup_db": "Gain after compression. Automatic makes a slice as loud as it was before.",
    "peak_ceiling_db": "Turns a processed slice down if its peak is higher than this.",
    "true_peak": "Also finds the peaks between samples, which a converter would play. Slower.",
    "pitch_correct": "Moves each slice to the nearest semitone with Rubber Band, and keeps its "
                     "timbre (formants).",
    "pitch_correct_stage": "After slicing, each slice is measured and corrected. Before slicing, "
                           "the whole recording is, by its overall tuning. That's too slow to "
                           "do here, so what you hear in this window isn't corrected then.",
    "pitch_tolerance_cents": "Leaves alone what is no further out of tune than this.",
    "skip_bend_cents": "Leaves notes alone whose pitch bends this much or more, such as slides.",
    "note_naming": "What the files and notes are called: Ableton calls MIDI note 60 C3, "
                   "and most others call it C4.",
    "zone_mode": "Spread also plays each slice on the keys around it, up to the next slice's. "
                 "Root plays it only on its own key.",
    "export_mode": "What a sampler does with several takes of a note: play them in turn "
                   "(round-robin), or by how hard you play, softest to loudest (velocity).",
    "ampeg_release_s": "How long a note takes to fade out in the .sfz instrument after you let "
                       "go of its key.",
    "write_metadata": "Where to write the details of every slice, as a table.",
    "write_sampler_map": "A list of the zones for other samplers and scripts.",
    "write_sfz": "An instrument for samplers such as sforzando.",
}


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
            notes = detect_notes(recording.analysis_path, settings, progress)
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
                sound = process_take(replace(take, processing=info), recording.sr, settings,
                                     self.log)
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
                    summaries.append(process(path, parent, settings, log=self.log,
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


def main(argv=None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser(json_mode="--json" in raw_argv)
    # Intermixed parsing also accepts files after an option (a.wav -o out b.wav),
    # but it mishandles "--" before Python 3.12.
    parse = parser.parse_args if "--" in raw_argv else parser.parse_intermixed_args
    args = parse(raw_argv)
    if args.gui or not args.input:
        return run_gui(args.input, args.preset)
    return run_cli(args, parser)


if __name__ == "__main__":
    sys.exit(main())
