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

Usage:
    GUI (needs a display):
        python pitch_splitter.py            (or: python pitch_splitter.py --gui)
    Choose input files or a folder, set options, press Run.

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


def detect_notes(audio_path: Path, s: Settings, progress=lambda _fraction: None) -> list:
    """Run basic-pitch and return its note events.

    Each event is (start_s, end_s, midi_pitch, amplitude, pitch_bends, onset), where
    onset is how sure basic-pitch is that a note starts there (0-1, None if unknown).
    `progress` is called with the fraction done as the detector moves along.
    """
    options = {"onset_threshold": s.onset_threshold, "frame_threshold": s.frame_threshold}
    if s.min_duration_s < DETECTOR_MIN_NOTE_S:
        # One frame less than asked for, because note times are rounded to frames;
        # process() then applies the exact minimum.
        frames = max(DETECTOR_MIN_FRAMES, int(s.min_duration_s / DETECTOR_FRAME_S) - 1)
        options["minimum_note_length"] = frames * DETECTOR_FRAME_S * 1000

    digest = hashlib.sha1()
    with open(audio_path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    key = (digest.hexdigest(), *options.items())
    if key not in _DETECTIONS:
        from basic_pitch.inference import predict  # imported late because it's slow

        model = _detector_model()
        if hasattr(model, "predict"):
            # basic-pitch has no progress callback, but it calls model.predict once per
            # window (of about 1.6 s). Count those on a copy that shares the weights.
            windows = math.ceil(sf.info(str(audio_path)).duration * 22050 / DETECTOR_WINDOW)
            started = itertools.count()
            plain_predict = model.predict

            def counted_predict(window):
                progress(min(1.0, next(started) / max(1, windows)))
                return plain_predict(window)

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

    `onsets` holds how sure basic-pitch is that a note starts, by (pitch, start)."""

    def __init__(self, audio: np.ndarray, sr: int, onset_threshold: float = ONSET_THRESHOLD,
                 onsets: dict[tuple[int, float], float] | None = None):
        self.audio, self.sr = audio, sr
        self.onset_threshold, self.onsets = onset_threshold, onsets or {}
        self.hz = PITCH_HZ[:, np.newaxis] * np.arange(1, PARTIALS + 1)
        self.gain = 10 ** (ear_gain_db(self.hz) / 10) * (self.hz < 0.475 * sr)
        self.rises: dict[tuple[int, float], float] = {}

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
        first = int(round((start + 0.01) * self.sr))
        last = int(round(min(end, start + LISTEN_S) * self.sr))
        window = hann(max(8, last - first))
        spectrum = np.fft.rfft(self.sound(first, window.size) * window,
                               fft_size(2 * LISTEN_S * self.sr))
        power = np.abs(spectrum * 2 / window.sum()) ** 2
        # Only peaks count, not the slopes of a loud neighbor.
        inner = power[1:-1]
        power[1:-1] = np.where((inner >= power[:-2]) & (inner >= power[2:]), inner, 0)
        return {pitch: self.near(power, self.hz[pitch]) for pitch in pitches}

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
) -> list[Take]:
    """Score takes within each pitch, set take_rank, and keep the best N per pitch."""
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
        kept.extend(group if takes_per_pitch <= 0 else group[:takes_per_pitch])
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
    for n, (start_s, end_s, pitch, _conf, _overlap, bend_cents) in enumerate(notes):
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
            log=print, progress=None) -> dict:
    """Detect notes in input_path and write slices to a new folder in parent_dir.

    `log` receives every progress message (the GUI passes a thread-safe one).
    `progress` is called often with the fraction done so far. It may raise an
    exception (such as Cancelled) to stop the run, which then leaves no output.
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

    valid_events: list[tuple[float, float, int, float, float | None]] = []
    onsets: dict[tuple[int, float], float] = {}
    out_of_range = 0
    for start, end, pitch, amp, *extra in note_events:
        pitch_int = int(pitch)
        if not 0 <= pitch_int <= 127:
            out_of_range += 1
            continue
        bends, onset = (*extra, None, None)[:2]
        valid_events.append((
            float(start), float(end), pitch_int, float(amp), bend_range_cents_of(bends),
        ))
        if onset is not None:
            onsets[pitch_int, float(start)] = onset
    if out_of_range:
        msg = f"Skipped {out_of_range} detected note(s) outside MIDI range 0-127."
        warn(msg)

    if s.merge_gap_ms is not None:
        before_merge = len(valid_events)
        valid_events = merge_close_same_pitch(valid_events, s.merge_gap_ms)
        if len(valid_events) < before_merge:
            log(f"Merged notes:  {before_merge - len(valid_events)} same-pitch duplicate(s) "
                f"(gap <= {s.merge_gap_ms} ms)")
    listener = Listener(audio, sr, s.onset_threshold, onsets)
    if s.audible_only or s.snap_edges:
        before_merge = len(valid_events)
        valid_events = join_split_notes(valid_events, listener)
        if len(valid_events) < before_merge:
            log(f"Joined notes:  {before_merge - len(valid_events)} continued without a new attack")
    if s.audible_only:
        confident = [event for event in valid_events if event[3] >= s.min_confidence]
        valid_events = leave_out_overtones(confident, listener, s.min_confidence)
        if len(valid_events) < len(confident):
            log(f"Left out:      {len(confident) - len(valid_events)} that a listener would hardly "
                "hear as notes, such as overtones")

    overlaps = compute_overlap_ratios(valid_events)
    notes = [(*event[:4], overlap, event[4]) for event, overlap in zip(valid_events, overlaps)
             if event[3] >= s.min_confidence]
    if s.one_per_chord:
        before_choice = len(notes)
        notes = strongest_of_chords(notes, listener)
        log(f"Chords:        {before_choice - len(notes)} note(s) left out, as each chord gets "
            "one slice, for its strongest note")
    candidates = []
    for note in notes:
        start, end, pitch_int, _amp, overlap, _bend_cents = note
        if (end - start) < s.min_duration_s:
            continue
        if s.min_note is not None and pitch_int < s.min_note:
            continue
        if s.max_note is not None and pitch_int > s.max_note:
            continue
        if s.max_overlap is not None and overlap > s.max_overlap:
            continue
        candidates.append(note)
    log(f"Notes kept:    {len(candidates)} "
        f"(min duration {s.min_duration_s}s, min confidence {s.min_confidence})")

    counts = Counter(c[2] for c in candidates)
    if counts:
        log("Pitches:       " + ", ".join(
            midi_to_note_name(p, s.note_naming) + (f" x{n}" if n > 1 else "")
            for p, n in sorted(counts.items())))

    confident = [event for event in valid_events if event[3] >= s.min_confidence]
    keys, key_is_clear = estimate_key(confident)
    if keys:
        log("Key:           " + (f"{keys[0]} (estimate)" if key_is_clear
                                 else f"unclear, perhaps {keys[0]} or {keys[1]}"))

    snapped: dict[float, float] = {}  # detected start -> attack
    if s.snap_edges:
        starts = sorted({event[0] for event in confident})
        snapped = dict(zip(starts, find_attacks(audio, sr, starts)))
    attacks = sorted(snapped.values())

    global_offset, global_shift = None, None
    slicing = stage(0.4, 1.0)
    if s.pitch_correct and s.pitch_correct_stage == "before" and candidates and not s.dry_run:
        audio, global_offset, global_shift = correct_whole_recording(
            audio, sr, candidates, s, log, stage(0.4, 0.8))
        slicing = stage(0.8, 1.0)

    pre = int(round(s.pre_roll_ms / 1000.0 * sr))
    tail = int(round(s.tail_ms / 1000.0 * sr))
    takes, too_quiet = [], 0
    for start_s, end_s, pitch, conf, overlap, bend_cents in candidates:
        # NOTE: this slices the ORIGINAL mixed waveform. basic-pitch tells us
        # *when* each note sounds, but it does not separate sources, so any
        # other notes overlapping this time window (chords, bass, drums, reverb
        # tails, ...) will still be audible in the slice.
        end_frame = min(total_frames, int(round(end_s * sr)) + tail)
        if s.snap_edges:
            start_s = snapped[start_s]
            # End just before the attack of a note that starts as this one ends, but
            # keep the minimum duration and at least half of the note.
            earliest = max(start_s + s.min_duration_s, (start_s + end_s) / 2, end_s - SNAP_TRIM_S)
            following = bisect_left(attacks, earliest)
            if following < len(attacks):
                end_frame = min(end_frame, int(round((attacks[following] - 0.004) * sr)))
        start_frame = max(0, int(round(start_s * sr)) - pre)
        if end_frame <= start_frame:
            continue
        seg = audio[start_frame:end_frame]
        peak_db = to_db(peak_of(seg))
        if s.gate_threshold_db is not None and peak_db < s.gate_threshold_db:
            too_quiet += 1  # the gate would silence all of it
            continue
        takes.append(Take(
            pitch, midi_to_note_name(pitch, s.note_naming), conf, start_frame, end_frame, seg,
            rms_db=to_db(rms_of(seg)), peak_db=peak_db,
            overlap_ratio=overlap, bend_range_cents=bend_cents,
        ))
    if s.gate_threshold_db is not None:
        log(f"Noise gate:    {s.gate_threshold_db:g} dBFS (the recording's quietest parts reach "
            f"about {quietest_level(audio, sr):.0f}); {too_quiet} note(s) dropped as too quiet")

    takes = rank_and_select(takes, s.rank_by, s.takes_per_pitch, sr=sr)
    if s.takes_per_pitch > 0:
        log(f"Takes kept:    {len(takes)} (best {s.takes_per_pitch} per pitch, "
            f"ranked by {s.rank_by})")
    if not takes:
        msg = (
            "No notes passed the filters."
            if s.dry_run
            else "No notes passed the filters; no slices were written."
        )
        warn(msg)
    # Sort by pitch, then by time, so slice indices follow the browser order.
    takes.sort(key=lambda t: (t.pitch, t.start_frame))

    for idx, t in enumerate(takes, start=1):
        t.filename = f"{t.pitch:03d}_{t.note_name}_{idx:03d}.wav"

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
        "notes_passed_filters": len(candidates) - too_quiet,
        "notes_kept": len(takes),
        "estimated_key": keys[0] if key_is_clear else None,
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


class PitchSplitterGUI:
    """Tkinter front end. Processing runs on a worker thread; it talks to the
    window only through a queue that the Tk main loop polls."""

    def __init__(self, root, prefill: Path | str | None = None):
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk
        self.tk, self.filedialog, self.messagebox = tk, filedialog, messagebox
        self.root = root
        self.queue: queue.Queue = queue.Queue()
        self.outputs: list[str] = []
        self.running = False
        self.stopping = threading.Event()  # tells the worker thread to stop
        self.closing = False               # close the window once the worker has stopped
        self.pitch_missing = [
            name for name, found in (
                ("Rubber Band CLI", shutil.which("rubberband")),
                ("librosa", importlib.util.find_spec("librosa")),
            ) if found is None
        ]
        self.have_ln = importlib.util.find_spec("pyloudnorm") is not None
        self.have_scipy = importlib.util.find_spec("scipy") is not None

        root.title("Pitch Splitter")
        root.minsize(720, 720)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.v_inputs = tk.StringVar(value=str(prefill) if prefill else "")
        self.v_output = tk.StringVar()
        self.v_status = tk.StringVar(value="Ready")
        self._create_setting_vars()

        frm = ttk.Frame(root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(5, weight=1)

        # Files
        io = ttk.LabelFrame(frm, text="Files", padding=8)
        io.grid(row=0, column=0, sticky="ew")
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
        ttk.Label(io, foreground="gray",
                  text="Leave Output blank to save next to each input file. Each input "
                       "gets its own <name>_slices folder.").grid(
            row=2, column=1, columnspan=3, sticky="w", padx=6, pady=(2, 0))

        # Presets
        presets = ttk.Frame(frm)
        presets.grid(row=1, column=0, sticky="ew", pady=(8, 4))
        ttk.Button(presets, text="Load preset…", command=self.load_preset).pack(side="left")
        ttk.Button(presets, text="Save preset…", command=self.save_preset).pack(
            side="left", padx=4)
        ttk.Button(presets, text="Reset defaults", command=self.reset_defaults).pack(side="left")

        # Settings tabs
        self.notebook = ttk.Notebook(frm)
        self.notebook.grid(row=2, column=0, sticky="ew")
        for title, build in (("Detection & Slicing", self._build_detection_tab),
                             ("Processing", self._build_processing_tab),
                             ("Export", self._build_export_tab)):
            tab = ttk.Frame(self.notebook, padding=8)
            self.notebook.add(tab, text=title)
            build(tab)

        # Run controls
        bar = ttk.Frame(frm)
        bar.grid(row=3, column=0, sticky="ew", pady=(8, 4))
        self.preview_btn = ttk.Button(bar, text="Preview", command=self.preview)
        self.run_btn = ttk.Button(bar, text="Run", command=self.run)
        self.stop_btn = ttk.Button(bar, text="Stop", command=self.stop)
        self.open_btn = ttk.Button(bar, text="Open output folder", command=self.open_output)
        for button in (self.preview_btn, self.run_btn, self.stop_btn, self.open_btn):
            button.pack(side="left", padx=(0, 6))
        self.stop_btn.state(["disabled"])
        self.open_btn.state(["disabled"])
        ttk.Label(bar, textvariable=self.v_status).pack(side="left", padx=4)
        self.progress = ttk.Progressbar(frm, maximum=1.0)
        self.progress.grid(row=4, column=0, sticky="ew", pady=(0, 8))

        # Log
        self.log_box = scrolledtext.ScrolledText(frm, height=12, state="disabled",
                                                 wrap="word")
        self.log_box.grid(row=5, column=0, sticky="nsew")

        self._fill_form(Settings())
        for toggle in (self.v_norm, self.v_comp, self.v_pitch):
            toggle.trace_add("write", self._sync_states)
        self._sync_states()

        root.after(100, self._poll)

    # -- form
    def _create_setting_vars(self):
        """One Tk variable per setting. The dicts map Settings fields to them, so
        filling and reading the form both cover every field."""
        text, flag = self.tk.StringVar, self.tk.BooleanVar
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

    def _row(self, parent, row, label, make, hint="", column=0):
        """Grid a label, the widget from make(parent) and a grey hint."""
        from tkinter import ttk
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", pady=2)
        widget = make(parent)
        widget.grid(row=row, column=column + 1, sticky="w", padx=(6, 4), pady=2)
        ttk.Label(parent, text=hint, foreground="gray").grid(
            row=row, column=column + 2, sticky="w", padx=(0, 16))
        return widget

    def _spin(self, parent, row, label, var, lo, hi, step, hint="", column=0):
        from tkinter import ttk
        return self._row(parent, row, label, lambda p: ttk.Spinbox(
            p, from_=lo, to=hi, increment=step, width=8, textvariable=var), hint, column)

    def _combo(self, parent, row, label, var, choices, hint="", column=0):
        from tkinter import ttk
        return self._row(parent, row, label, lambda p: ttk.Combobox(
            p, values=choices, width=11, state="readonly", textvariable=var), hint, column)

    def _build_detection_tab(self, tab):
        from tkinter import ttk

        def note_entry(var):
            return lambda p: ttk.Entry(p, width=10, textvariable=var)

        self._spin(tab, 0, "Onset threshold", self.v_onset, 0.05, 0.95, 0.05,
                   "lower = split more")
        self._spin(tab, 1, "Frame threshold", self.v_frame, 0.05, 0.95, 0.05,
                   "lower = find more")
        self._spin(tab, 2, "Min duration", self.v_min_dur, 0, 5000, 10, "ms")
        self._spin(tab, 3, "Min confidence", self.v_min_conf, 0, 1, 0.05, "0–1")
        self._row(tab, 4, "Min note", note_entry(self.v_min_note), "blank = no limit")
        self._row(tab, 5, "Max note", note_entry(self.v_max_note), "blank = no limit")
        self._spin(tab, 6, "Max overlap", self.v_max_overlap, 0, 1, 0.05, "0–1, blank = off")
        self._spin(tab, 7, "Merge gap", self.v_merge_gap, 0, 5000, 5, "ms, blank = off")
        self._spin(tab, 0, "Padding before", self.v_pre, 0, 1000, 5, "ms", column=3)
        self._spin(tab, 1, "Padding after", self.v_tail, 0, 1000, 5, "ms", column=3)
        self._spin(tab, 2, "Fade in", self.v_fade_in, 0, 1000, 1, "ms", column=3)
        self._spin(tab, 3, "Fade out", self.v_fade_out, 0, 1000, 1, "ms", column=3)
        self._combo(tab, 4, "Fade curve", self.v_fade_curve, FADE_CURVES, column=3)
        ttk.Checkbutton(tab, text="Snap slice edges to note attacks", variable=self.v_snap).grid(
            row=5, column=3, columnspan=3, sticky="w")
        self._spin(tab, 6, "Takes per pitch", self.v_takes, 0, 128, 1,
                   "0 = all, 1 = best only", column=3)
        self._combo(tab, 7, "Rank takes by", self.v_rank, RANK_METRICS, column=3)
        ttk.Checkbutton(tab, text="Leave out overtones, rejoin split notes",
                        variable=self.v_audible).grid(row=8, column=0, columnspan=3, sticky="w")
        ttk.Checkbutton(tab, text="One slice per chord: its strongest note",
                        variable=self.v_chords).grid(row=8, column=3, columnspan=3, sticky="w")
        ttk.Label(tab, foreground="gray",
                  text="Notes: MIDI number or name (60, C1, F#4). Octaves follow the note "
                       "naming on the Export tab. 2+ takes become round robins or "
                       "velocity layers.", wraplength=660).grid(
            row=9, column=0, columnspan=6, sticky="w", pady=(6, 0))

    def _build_processing_tab(self, tab):
        from tkinter import ttk
        tab.columnconfigure((0, 1), weight=1, uniform="half")

        # Top: gate. Left: loudness and peak. Right: pitch. Compression spans below.
        gate = ttk.Frame(tab)
        gate.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self._spin(gate, 0, "Noise gate", self.v_gate, -100, 0, 1,
                   "dBFS, blank = off. Silences what stays below this level")
        norm = ttk.Frame(tab)
        norm.grid(row=1, column=0, sticky="nw")
        norm_check = ttk.Checkbutton(norm, text="Loudness normalization", variable=self.v_norm)
        norm_check.grid(row=0, column=0, columnspan=3, sticky="w")
        self.norm_widgets = [
            self._spin(norm, 1, "Target", self.v_lufs, -40, 0, 1, "LUFS"),
            self._spin(norm, 2, "Max gain", self.v_max_gain, 0, 60, 1, "dB, blank = no cap"),
        ]
        if not self.have_ln:
            norm_check.state(["disabled"])
            ttk.Label(norm, foreground="gray", text="pyloudnorm not installed").grid(
                row=3, column=0, columnspan=3, sticky="w")
        self._spin(norm, 4, "Peak ceiling", self.v_ceiling, -24, 0, 0.5, "dBFS")
        self.true_peak_check = ttk.Checkbutton(
            norm, text="True peak (4× oversampled)", variable=self.v_true_peak)
        self.true_peak_check.grid(row=5, column=0, columnspan=3, sticky="w")
        if not self.have_scipy:
            self.true_peak_check.state(["disabled"])
            ttk.Label(norm, foreground="gray", text="scipy not installed").grid(
                row=6, column=0, columnspan=3, sticky="w")

        pitch = ttk.Frame(tab)
        pitch.grid(row=1, column=1, sticky="nw")
        pitch_check = ttk.Checkbutton(pitch, text="Pitch correction (Rubber Band)",
                                      variable=self.v_pitch)
        pitch_check.grid(row=0, column=0, columnspan=3, sticky="w")
        after = ttk.Radiobutton(pitch, text="After slicing (each slice)", value="after",
                                variable=self.v_stage)
        before = ttk.Radiobutton(pitch, text="Before slicing (whole recording)",
                                 value="before", variable=self.v_stage)
        after.grid(row=1, column=0, columnspan=3, sticky="w")
        before.grid(row=2, column=0, columnspan=3, sticky="w")
        self.pitch_widgets = [
            after, before,
            self._spin(pitch, 3, "Tolerance", self.v_tolerance, 0, 50, 1, "cents"),
            self._spin(pitch, 4, "Skip bends ≥", self.v_skip_bend, 0, 1200, 10,
                       "cents, blank = off"),
        ]
        if self.pitch_missing:
            pitch_check.state(["disabled"])
            ttk.Label(pitch, foreground="gray",
                      text=" and ".join(self.pitch_missing) + " not found").grid(
                row=5, column=0, columnspan=3, sticky="w")

        comp = ttk.Frame(tab)
        comp.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Checkbutton(comp, text="Compression", variable=self.v_comp).grid(
            row=0, column=0, columnspan=3, sticky="w")
        self.comp_widgets = [
            self._spin(comp, 1, "Threshold", self.v_threshold, -60, 0, 1, "dB"),
            self._spin(comp, 2, "Ratio", self.v_ratio, 1, 20, 0.5, ": 1"),
            self._spin(comp, 1, "Attack", self.v_attack, 0, 500, 1, "ms", column=3),
            self._spin(comp, 2, "Release", self.v_release, 0, 5000, 10, "ms", column=3),
            self._spin(comp, 1, "Makeup", self.v_makeup, -24, 24, 0.5, "dB, blank = auto",
                       column=6),
        ]

    def _build_export_tab(self, tab):
        from tkinter import ttk
        ttk.Checkbutton(tab, text="Ableton note names (MIDI 60 = C3; off = standard, "
                                  "MIDI 60 = C4)", variable=self.v_ableton).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        self._combo(tab, 1, "Zone mode", self.v_zone, ("spread", "root"),
                    "spread fills the keys between roots; root maps one key each")
        self._combo(tab, 2, "Export mode", self.v_export_mode, EXPORT_MODES,
                    "how several takes of a pitch are played")
        self._spin(tab, 3, "SFZ release", self.v_ampeg, 0, 10, 0.05, "seconds (ampeg_release)")
        files = ttk.Frame(tab)
        files.grid(row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(files, text="Write").pack(side="left")
        for text, var in (("metadata.csv", self.v_csv), ("sampler_map.json", self.v_map),
                          (".sfz instrument", self.v_sfz)):
            ttk.Checkbutton(files, text=text, variable=var).pack(side="left", padx=(12, 0))

    def _sync_states(self, *_):
        """Grey out the options of every step that is switched off."""
        for toggle, widgets in ((self.v_norm, self.norm_widgets),
                                (self.v_comp, self.comp_widgets),
                                (self.v_pitch, self.pitch_widgets)):
            for w in widgets:
                w.state(["!disabled" if toggle.get() else "disabled"])

    def _fill_form(self, settings: Settings) -> list[str]:
        """Show `settings`, switching off steps whose tool is missing (returns the
        warnings for those)."""
        s = replace(settings)
        lufs = s.normalize_lufs
        if lufs is None:  # off: offer the default target for when it's switched on
            lufs = NORMALIZE_LUFS if NORMALIZE_LUFS is not None else -18.0
        warnings = drop_unavailable_steps(s)
        for name, var in self.number_vars.items():
            value = getattr(s, name)
            if name == "min_duration_s":
                # Shift the decimal point as text, so seconds -> ms -> seconds is exact.
                var.set(f"{Decimal(repr(value)).scaleb(3).normalize():f}")
            elif name in ("min_note", "max_note") and value is not None:
                var.set(midi_to_note_name(value, s.note_naming))
            else:
                var.set(format_number(value))
        for name, var in self.plain_vars.items():
            var.set(getattr(s, name))
        self.v_ableton.set(s.note_naming == "ableton")
        self.v_lufs.set(format_number(lufs))
        self.v_norm.set(s.normalize_lufs is not None)
        return warnings

    # -- presets
    def _error(self, message: str) -> None:
        self.messagebox.showerror("Pitch Splitter", message, parent=self.root)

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
        warnings += self._fill_form(settings)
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
        self.log(f"Saved preset {path}")

    def reset_defaults(self):
        self._fill_form(Settings())

    # -- dialogs
    def pick_files(self):
        files = self.filedialog.askopenfilenames(
            parent=self.root, title="Choose audio files", filetypes=AUDIO_FILETYPES)
        if files:
            self.v_inputs.set("; ".join(files))

    def pick_input_folder(self):
        folder = self.filedialog.askdirectory(parent=self.root,
                                              title="Choose a folder of audio files")
        if folder:
            self.v_inputs.set(folder)

    def pick_output(self):
        folder = self.filedialog.askdirectory(parent=self.root,
                                              title="Choose the output folder")
        if folder:
            self.v_output.set(folder)

    # -- logging (log() is safe to call from the worker thread)
    def log(self, msg) -> None:
        self.queue.put(("log", str(msg)))

    def _append(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                kind, *payload = self.queue.get_nowait()
                if kind == "log":
                    self._append(payload[0])
                elif kind == "progress":
                    self.progress["value"] = payload[0]
                elif kind == "done":
                    self._finish(*payload)
        except queue.Empty:
            pass
        if self.closing and not self.running:
            self.root.destroy()
        else:
            self.root.after(100, self._poll)

    # -- run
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
        if name == "min_duration_s":  # shown in ms; see _fill_form
            value = float(Decimal(text).scaleb(-3))
        return value

    def settings_from_form(self) -> Settings:
        """Every setting in the form; raises ValueError naming the first bad field.

        Options of a switched-off step are kept (and checked) too, so presets
        remember them."""
        naming = "ableton" if self.v_ableton.get() else "standard"
        values = {name: var.get() for name, var in self.plain_vars.items()}
        values["note_naming"] = naming
        number_vars = dict(self.number_vars)
        if self.v_norm.get():
            if not self.v_lufs.get().strip():
                raise ValueError("Target LUFS must be a number")
            number_vars["normalize_lufs"] = self.v_lufs
        else:
            values["normalize_lufs"] = None
        for name, var in number_vars.items():
            try:
                values[name] = self._read_number(name, var, naming)
            except ValueError as exc:
                step = self._switched_off_step(name)
                if step:
                    raise ValueError(f"{exc} (switch on {step} to edit it)") from None
                raise
        return settings_from_dict(values)

    def _switched_off_step(self, name: str) -> str | None:
        """The step whose toggle currently greys out this field, if any."""
        if name == "max_gain_db" and not self.v_norm.get():
            return "Loudness normalization"
        if name.startswith("comp_") and not self.v_comp.get():
            return "Compression"
        if name in ("pitch_tolerance_cents", "skip_bend_cents") and not self.v_pitch.get():
            return "Pitch correction"
        return None

    def preview(self):
        """List the slices a run would write, without writing anything."""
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
        threading.Thread(target=self._work, args=(files, output, settings),
                         daemon=True).start()

    def stop(self):
        """Ask the worker to stop. It finishes its current step first, such as one
        slice or one Rubber Band run."""
        if self.running:
            self.stopping.set()
            self.stop_btn.state(["disabled"])
            self.v_status.set("Stopping…")

    def close(self):
        if not self.running:
            self.root.destroy()
        elif self.messagebox.askokcancel(
                "Pitch Splitter", "Still working. Stop and close the window?", parent=self.root):
            self.closing = True  # _poll closes it once the worker has cleaned up
            self.stop()

    def _work(self, files: list[Path], output: str, settings: Settings):
        """Process the files (on the worker thread)."""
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
                    summaries.append(
                        process(path, parent, settings, log=self.log, progress=progress))
                except Cancelled:
                    stopped = True
                    break
                except Exception as exc:
                    failures += 1
                    self.log(f"ERROR processing {path.name}: {type(exc).__name__}: {exc}")
        finally:
            self.queue.put(("done", settings.dry_run, summaries, failures, stopped))

    def _finish(self, dry_run: bool, summaries: list[dict], failures: int, stopped: bool):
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
        self.preview_btn.state(["!disabled"])
        self.run_btn.state(["!disabled"])
        self.stop_btn.state(["disabled"])
        if self.outputs:
            self.open_btn.state(["!disabled"])
        self.progress["value"] = 0 if stopped else 1
        self.v_status.set(status)
        self._append(status)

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
