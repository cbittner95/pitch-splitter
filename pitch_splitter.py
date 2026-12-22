#!/usr/bin/env python3
"""
pitch_splitter.py - Detect polyphonic notes in an audio clip with basic-pitch
and slice the clip into one 24-bit WAV sample per note, named for Ableton.
By default it keeps the best take of each pitch and applies conservative
loudness normalization, compression and formant-preserving pitch correction
(--raw turns all of that off), and writes SFZ/JSON sampler mappings.

Install (use Python 3.10 or 3.11; on 3.12+ pip fails trying to compile
NumPy, because basic-pitch's dependencies have no builds for it):
    python3.11 -m venv ~/pitch-splitter-env
    source ~/pitch-splitter-env/bin/activate
    pip install basic-pitch soundfile "numpy<2" "setuptools<81" pyloudnorm

Why the pins: basic-pitch installs TensorFlow 2.14, which crashes on import
with NumPy 2.x, and its `resampy` dependency still imports `pkg_resources`,
which setuptools 81+ no longer provides.

Optional system tools (if pyloudnorm or Rubber Band is missing, the default
normalization or pitch correction is skipped with a warning):
  - ffmpeg: reads formats soundfile can't (M4A/AAC, Opus, WMA, video files...).
      macOS: brew install ffmpeg   Debian/Ubuntu: sudo apt install ffmpeg
  - Rubber Band CLI: needed for --pitch-correct.
      macOS: brew install rubberband   Debian/Ubuntu: sudo apt install rubberband-cli
  - tkinter: needed only for the GUI (Debian/Ubuntu: sudo apt install python3-tk).

Usage:
    GUI (needs a display):
        python pitch_splitter.py            (or: python pitch_splitter.py --gui)
    Choose input files or a folder, set options, press Run.

    Command-line mode (no dialogs, no display, no tkinter needed):
        python pitch_splitter.py INPUT [-o OUTPUT_PARENT_DIR] [options]
        python pitch_splitter.py INPUT -o out --json   # machine-readable summary
    See `python pitch_splitter.py --help` for every option.

Pipeline: decode -> detect notes -> filter -> [pitch-correct whole recording,
if stage=before] -> slice -> rank/select takes per pitch -> normalize ->
compress -> [pitch-correct each slice, if stage=after] -> peak ceiling ->
fades -> write WAVs, metadata.csv, <stem>.sfz and sampler_map.json.
"""

# ---------------------------------------------------------------------------
# Configuration: edit these to taste (command-line flags override them)
# ---------------------------------------------------------------------------
MIN_NOTE_DURATION_S = 0.15  # drop notes shorter than this (seconds)
MIN_CONFIDENCE = 0.3        # drop notes whose basic-pitch amplitude is below this (0-1)
PRE_ROLL_MS = 5.0           # padding kept before each detected onset (ms)
TAIL_MS = 5.0               # padding kept after each detected offset (ms)
FADE_MS = 5.0               # linear fade-in / fade-out length (ms) to prevent clicks
OUTPUT_SUBTYPE = "PCM_24"   # uncompressed 24-bit PCM WAV

# Take selection (per MIDI pitch)
TAKES_PER_PITCH = 1         # keep the N best takes of each pitch; 0 = keep all
RANK_BY = "score"           # score | rms | peak | confidence | duration
# Weights of the composite "score". Each metric is first divided by the best
# value among takes of the same pitch, so it lies in 0-1.
SCORE_WEIGHTS = {"confidence": 0.4, "rms": 0.3, "duration": 0.2, "peak": 0.1}

# Processing: on by default with conservative settings (--raw turns it all off)
NORMALIZE_LUFS = -18.0      # loudness target for each slice; None = off
COMPRESS = True
COMP_THRESHOLD_DB = -12.0   # gentle: only peaks above this are reduced
COMP_RATIO = 2.0
COMP_ATTACK_MS = 10.0       # slow enough to let each note's attack through
COMP_RELEASE_MS = 100.0
COMP_MAKEUP_DB = None       # dB added after compression; None = auto (restore pre-compression loudness)
PITCH_CORRECT = True        # snap slices to the nearest semitone (formant-preserving)
PITCH_TOLERANCE_CENTS = 5.0 # leave slices this close to the semitone untouched
PITCH_CORRECT_STAGE = "after"  # after: each slice separately; before: whole recording once
PEAK_CEILING_DB = -1.0      # sample-peak limit applied after any processing (dBFS)

# Sampler mapping
ZONE_MODE = "spread"        # spread: fill key gaps between roots; root: one key per root
ZONE_EDGE_SEMITONES = 12    # in spread mode, how far the lowest/highest zones extend

# Naming and exports
NOTE_NAMING = "ableton"     # ableton: MIDI 60 = C3; standard: MIDI 60 = C4
WRITE_METADATA = True       # metadata.csv
WRITE_SAMPLER_MAP = True    # sampler_map.json
WRITE_SFZ = True            # <stem>.sfz
# ---------------------------------------------------------------------------

import argparse
import contextlib
import csv
import importlib.util
import json
import math
import os
import re
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from collections import Counter
from dataclasses import asdict, dataclass, field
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
RANK_METRICS = ("score", "rms", "peak", "confidence", "duration")
AUDIO_EXTENSIONS = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".oga", ".opus",
                    ".m4a", ".aac", ".wma", ".mp4"}


@dataclass
class Settings:
    """All tunable options for one run (defaults come from the constants above)."""
    min_duration_s: float = MIN_NOTE_DURATION_S
    min_confidence: float = MIN_CONFIDENCE
    pre_roll_ms: float = PRE_ROLL_MS
    tail_ms: float = TAIL_MS
    fade_ms: float = FADE_MS
    takes_per_pitch: int = TAKES_PER_PITCH
    rank_by: str = RANK_BY
    normalize_lufs: float | None = NORMALIZE_LUFS
    compress: bool = COMPRESS
    comp_threshold_db: float = COMP_THRESHOLD_DB
    comp_ratio: float = COMP_RATIO
    comp_attack_ms: float = COMP_ATTACK_MS
    comp_release_ms: float = COMP_RELEASE_MS
    comp_makeup_db: float | None = COMP_MAKEUP_DB
    pitch_correct: bool = PITCH_CORRECT
    pitch_tolerance_cents: float = PITCH_TOLERANCE_CENTS
    peak_ceiling_db: float = PEAK_CEILING_DB
    zone_mode: str = ZONE_MODE
    pitch_correct_stage: str = PITCH_CORRECT_STAGE
    note_naming: str = NOTE_NAMING
    write_metadata: bool = WRITE_METADATA
    write_sampler_map: bool = WRITE_SAMPLER_MAP
    write_sfz: bool = WRITE_SFZ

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


def rms_of(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def apply_fades(segment: np.ndarray, fade_len: int) -> np.ndarray:
    """Apply a linear fade-in and fade-out of fade_len samples (in place on a copy)."""
    segment = segment.copy()
    n = segment.shape[0]
    fade_len = min(fade_len, n // 2)
    if fade_len <= 0:
        return segment
    ramp = np.linspace(0.0, 1.0, fade_len, dtype=segment.dtype)
    if segment.ndim == 2:
        ramp = ramp[:, np.newaxis]  # broadcast across channels
    segment[:fade_len] *= ramp
    segment[n - fade_len:] *= ramp[::-1]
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
    if s.pitch_correct and shutil.which("rubberband") is None:
        missing["pitch_correct"] = ("Pitch correction", "the Rubber Band CLI is not on PATH "
                                    "(brew install rubberband / sudo apt install rubberband-cli)")
    for step, (label, reason) in missing.items():
        if step in explicit:
            raise ToolMissing(f"{label} needs a missing tool: {reason}")
    if "normalize" in missing:
        s.normalize_lufs = None
    if "pitch_correct" in missing:
        s.pitch_correct = False
    return [f"{label} skipped: {reason}" for label, reason in missing.values()]


class ToolMissing(Exception):
    pass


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
def detect_notes(audio_path: Path):
    """Run basic-pitch and return its note events.

    Each event is (start_s, end_s, midi_pitch, amplitude, pitch_bends).
    Imported lazily because loading the model is slow.
    """
    from basic_pitch.inference import predict

    _model_output, _midi_data, note_events = predict(str(audio_path))
    return note_events


# ---------------------------------------------------------------------------
# 3. Selection and ranking (runs on raw slices, before any processing)
# ---------------------------------------------------------------------------
def rank_and_select(takes: list[Take], rank_by: str, takes_per_pitch: int) -> list[Take]:
    """Score takes within each pitch, set take_rank, and keep the best N per pitch."""
    groups: dict[int, list[Take]] = {}
    for t in takes:
        groups.setdefault(t.pitch, []).append(t)

    kept = []
    for group in groups.values():
        metrics = {
            "confidence": [t.confidence for t in group],
            "rms": [10 ** (t.rms_db / 20) if t.rms_db > -math.inf else 0.0 for t in group],
            "peak": [10 ** (t.peak_db / 20) if t.peak_db > -math.inf else 0.0 for t in group],
            "duration": [float(t.end_frame - t.start_frame) for t in group],
        }
        # Divide by the best value in the group so every metric lies in 0-1.
        rel = {k: [v / max(vals) if max(vals) > 0 else 0.0 for v in vals]
               for k, vals in metrics.items()}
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
# 4. Per-slice processing
# ---------------------------------------------------------------------------
def measure_lufs(x: np.ndarray, sr: int) -> float:
    """Integrated loudness (ITU-R BS.1770 via pyloudnorm).

    The standard 400 ms gating block is shortened for slices shorter than that,
    so short notes still get a K-weighted loudness estimate.
    """
    import pyloudnorm

    # One sample shorter than the slice, so float rounding can't make the block
    # longer than the audio (pyloudnorm rejects that).
    block = min(0.400, (x.shape[0] - 1) / sr)
    if block <= 0:
        return -math.inf
    return float(pyloudnorm.Meter(sr, block_size=block).integrated_loudness(x))


def loudness_db(x: np.ndarray, sr: int) -> float:
    """LUFS if pyloudnorm is installed, otherwise RMS in dBFS."""
    if importlib.util.find_spec("pyloudnorm") is not None:
        return measure_lufs(x, sr)
    return to_db(rms_of(x))


def normalize_loudness(x: np.ndarray, sr: int, target_lufs: float, info: dict) -> np.ndarray:
    lufs = measure_lufs(x, sr)
    info["lufs_before"] = round(lufs, 2) if math.isfinite(lufs) else None
    if not math.isfinite(lufs):
        info["gain_db"] = 0.0  # silent slice: nothing to normalize
        return x
    gain_db = target_lufs - lufs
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
    import librosa

    fmin = float(librosa.midi_to_hz(midi - 2))
    fmax = float(librosa.midi_to_hz(midi + 2))
    # About four periods of the lowest searched pitch per analysis frame.
    frame_length = max(2048, 1 << math.ceil(math.log2(4 * sr / fmin)))
    mono = x.mean(axis=1)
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


_RB_WARNED: set[str] = set()


def rubberband_shift(x: np.ndarray, sr: int, semitones: float, log=print) -> np.ndarray:
    """Formant-preserving pitch shift with the Rubber Band CLI (the engine
    pyrubberband wraps), using 32-bit float temp files to keep full resolution."""
    exe = shutil.which("rubberband")
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td, "in.wav"), Path(td, "out.wav")
        sf.write(str(src), x, sr, subtype="FLOAT")
        for engine in (["--fine"], []):  # --fine (R3) needs Rubber Band 3.x
            cmd = [exe, "-q", *engine, "--formant", f"--pitch={semitones:.6f}",
                   str(src), str(dst)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                break
        else:
            raise RuntimeError(f"rubberband failed: {result.stderr.strip()}")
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


def pitch_correct(x: np.ndarray, sr: int, midi: int, s: Settings, info: dict,
                  log=print) -> np.ndarray:
    offset = estimate_offset_cents(x, sr, midi)
    info["pitch_offset_cents"] = round(offset, 1) if offset is not None else None
    if offset is None or abs(offset) < s.pitch_tolerance_cents:
        info["pitch_shift_cents"] = 0.0
        return x
    info["pitch_shift_cents"] = round(-offset, 1)
    return rubberband_shift(x, sr, -offset / 100.0, log)


def correct_whole_recording(audio: np.ndarray, sr: int, notes: list, s: Settings,
                            log=print) -> tuple[np.ndarray, float | None, float]:
    """Pitch-correct the entire recording once, before slicing.

    Estimates the detuning of every detected note, takes the median as the
    recording's overall tuning offset, and shifts the whole recording by the
    opposite amount (a pitch shift doesn't move the notes in time, so the
    detected note positions stay valid). Returns (audio, offset, shift) in cents.
    """
    offsets = []
    for start_s, end_s, pitch, _conf in notes:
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
    """Normalize -> compress -> pitch-correct (stage=after) -> peak ceiling -> fades."""
    x, info = take.audio, take.processing
    if s.normalize_lufs is not None:
        x = normalize_loudness(x, sr, s.normalize_lufs, info)
    if s.compress:
        x = compress(x, sr, s, info)
    if s.pitch_correct and s.pitch_correct_stage == "after":
        x = pitch_correct(x, sr, take.pitch, s, info, log)
    if s.any_processing:
        ceiling = 10 ** (s.peak_ceiling_db / 20)
        peak = peak_of(x)
        info["peak_limit_db"] = 0.0
        if peak > ceiling:
            info["peak_limit_db"] = round(to_db(ceiling / peak), 2)
            x = x * (ceiling / peak)
    return apply_fades(x, int(round(s.fade_ms / 1000.0 * sr)))


# ---------------------------------------------------------------------------
# 5. Sampler exports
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


def group_by_pitch(takes: list[Take]) -> dict[int, list[Take]]:
    """Takes of one pitch form a round-robin group, ordered best take first."""
    by_pitch: dict[int, list[Take]] = {}
    for t in sorted(takes, key=lambda t: (t.pitch, t.take_rank)):
        by_pitch.setdefault(t.pitch, []).append(t)
    return by_pitch


def write_sfz(path: Path, takes: list[Take], mode: str) -> None:
    """Write a plain SFZ instrument: one <group> per root note, one opcode per
    line, CRLF line endings, and sample paths that are bare filenames, so they
    resolve from the .sfz file's own folder. No comments, <control> or
    default_path, for the widest player compatibility (sforzando, sfizz,
    SFZ Studio and other mobile players)."""
    by_pitch = group_by_pitch(takes)
    zones = key_zones(list(by_pitch), mode)
    lines = []
    for pitch, group in by_pitch.items():
        lo, hi = zones[pitch]
        lines += ["<group>", f"lokey={lo}", f"hikey={hi}", f"pitch_keycenter={pitch}",
                  "ampeg_release=0.05"]
        if len(group) > 1:
            lines.append(f"seq_length={len(group)}")
        for pos, t in enumerate(group, start=1):
            lines += ["<region>", f"sample={t.filename}"]
            if len(group) > 1:
                lines.append(f"seq_position={pos}")
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))


def write_sampler_map(path: Path, takes: list[Take], sr: int, mode: str,
                      source: str, naming: str) -> None:
    """Write the same zones and round-robin groups as sampler_map.json."""
    by_pitch = group_by_pitch(takes)
    zones = key_zones(list(by_pitch), mode)
    zone_list = []
    for pitch, group in by_pitch.items():
        lo, hi = zones[pitch]
        zone_list.append({
            "root_note": pitch, "root_name": midi_to_note_name(pitch, naming),
            "lokey": lo, "hikey": hi, "round_robin_count": len(group),
            "round_robin": [{"sample": t.filename, "seq_position": pos,
                             "take_rank": t.take_rank, "score": round(t.score, 4),
                             "confidence": round(t.confidence, 4)}
                            for pos, t in enumerate(group, start=1)],
        })
    label = "Ableton (MIDI 60 = C3)" if naming == "ableton" else "Standard (MIDI 60 = C4)"
    path.write_text(json.dumps({
        "source": source, "sample_rate": sr, "zone_mode": mode,
        "note_naming": label, "zones": zone_list,
    }, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def process(input_path: Path, parent_dir: Path, settings: Settings | None = None,
            log=print) -> dict:
    """Detect notes in input_path and write slices to a new folder in parent_dir.

    `log` receives every progress message (the GUI passes a thread-safe one).
    Returns a summary dict (output folder, counts, settings, and one entry per slice).
    """
    s = settings or Settings()
    log(f"Input file:    {input_path}")

    with tempfile.TemporaryDirectory() as td:
        audio, sr, analysis_path, decoder = load_audio(input_path, Path(td), log)
        total_frames, channels = audio.shape
        log(f"Audio:         {sr} Hz, {channels} channel(s), "
            f"{total_frames / sr:.2f} s (decoded with {decoder})")

        log("Running basic-pitch note detection (this can take a moment)...")
        note_events = detect_notes(analysis_path)
    log(f"Notes detected: {len(note_events)}")

    candidates = [
        (float(start), float(end), int(pitch), float(amp))
        for start, end, pitch, amp, *_ in note_events
        if (end - start) >= s.min_duration_s and amp >= s.min_confidence
    ]
    log(f"Notes kept:    {len(candidates)} "
        f"(min duration {s.min_duration_s}s, min confidence {s.min_confidence})")
    counts = Counter(c[2] for c in candidates)
    if counts:
        log("Pitches:       " + ", ".join(
            midi_to_note_name(p, s.note_naming) + (f" x{n}" if n > 1 else "")
            for p, n in sorted(counts.items())))

    global_offset, global_shift = None, None
    if s.pitch_correct and s.pitch_correct_stage == "before" and candidates:
        audio, global_offset, global_shift = correct_whole_recording(
            audio, sr, candidates, s, log)

    pre = int(round(s.pre_roll_ms / 1000.0 * sr))
    tail = int(round(s.tail_ms / 1000.0 * sr))
    takes = []
    for start_s, end_s, pitch, conf in candidates:
        # NOTE: this slices the ORIGINAL mixed waveform. basic-pitch tells us
        # *when* each note sounds, but it does not separate sources, so any
        # other notes overlapping this time window (chords, bass, drums, reverb
        # tails, ...) will still be audible in the slice.
        start_frame = max(0, int(round(start_s * sr)) - pre)
        end_frame = min(total_frames, int(round(end_s * sr)) + tail)
        if end_frame <= start_frame:
            continue
        seg = audio[start_frame:end_frame]
        takes.append(Take(pitch, midi_to_note_name(pitch, s.note_naming), conf,
                          start_frame, end_frame, seg,
                          rms_db=to_db(rms_of(seg)), peak_db=to_db(peak_of(seg))))

    takes = rank_and_select(takes, s.rank_by, s.takes_per_pitch)
    if s.takes_per_pitch > 0:
        log(f"Takes kept:    {len(takes)} (best {s.takes_per_pitch} per pitch, "
            f"ranked by {s.rank_by})")
    # Sort by pitch, then by time, so slice indices follow the browser order.
    takes.sort(key=lambda t: (t.pitch, t.start_frame))

    parent_dir.mkdir(parents=True, exist_ok=True)
    out_dir = unique_output_dir(parent_dir, input_path.stem)
    out_dir.mkdir()

    slices = []
    for idx, t in enumerate(takes, start=1):
        t.filename = f"{t.pitch:03d}_{t.note_name}_{idx:03d}.wav"
        segment = process_take(t, sr, s, log)
        if channels == 1:
            segment = segment[:, 0]  # write mono files as mono
        sf.write(str(out_dir / t.filename), segment, sr, subtype=OUTPUT_SUBTYPE)

        slice_start, slice_end = t.start_frame / sr, t.end_frame / sr
        slices.append({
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
        })
        log(f"  [{idx:3d}/{len(takes)}] {t.filename}")

    csv_path = out_dir / "metadata.csv" if s.write_metadata else None
    sfz_path = out_dir / f"{input_path.stem}.sfz" if s.write_sfz else None
    map_path = out_dir / "sampler_map.json" if s.write_sampler_map else None
    if csv_path:
        write_metadata_csv(csv_path, slices)
    if sfz_path:
        write_sfz(sfz_path, takes, s.zone_mode)
    if map_path:
        write_sampler_map(map_path, takes, sr, s.zone_mode, input_path.name, s.note_naming)

    log(f"Output folder: {out_dir}")
    return {
        "input_file": str(input_path),
        "decoder": decoder,
        "output_dir": str(out_dir),
        "metadata_csv": str(csv_path) if csv_path else None,
        "sfz": str(sfz_path) if sfz_path else None,
        "sampler_map": str(map_path) if map_path else None,
        "sample_rate": sr,
        "channels": channels,
        "notes_detected": len(note_events),
        "notes_passed_filters": len(candidates),
        "notes_kept": len(slices),
        "global_pitch_offset_cents": None if global_offset is None else round(global_offset, 1),
        "global_pitch_shift_cents": None if global_shift is None else round(global_shift, 1),
        "settings": asdict(s),
        "slices": slices,
    }

CSV_COLUMNS = [
    "filename", "midi_note", "note_name", "start_time_s", "end_time_s", "duration_s",
    "confidence", "take_rank", "takes_at_pitch", "score", "rms_db", "peak_db",
    "lufs_before", "gain_db", "comp_max_gr_db", "comp_makeup_db", "pitch_offset_cents",
    "pitch_shift_cents", "peak_limit_db",
]


def write_metadata_csv(path: Path, slices: list[dict]) -> None:
    """The first seven columns are the original ones; processing columns are
    left empty when that step was off."""
    fixed4 = {"start_time_s", "end_time_s", "duration_s", "confidence", "score"}
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for row in slices:
            writer.writerow([
                f"{row[c]:.4f}" if c in fixed4 else ("" if row.get(c) is None else row[c])
                for c in CSV_COLUMNS
            ])


# ---------------------------------------------------------------------------
# Command-line mode
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Detect notes with basic-pitch and slice an audio file into one "
            "24-bit WAV per note, named for Ableton (060_C3_001.wav), plus "
            "metadata.csv, an SFZ instrument and sampler_map.json. "
            "With no INPUT, opens file/folder dialogs instead."
        ),
        epilog=(
            "examples:\n"
            "  python pitch_splitter.py song.wav -o ./out\n"
            "  python pitch_splitter.py song.mp3 -o ./out --min-confidence 0.2 --tail-ms 30\n"
            "  python pitch_splitter.py keys.m4a -o ./out --takes-per-pitch 3 --no-pitch-correct\n"
            "  python pitch_splitter.py song.wav -o ./out --raw   # every take, no processing\n"
        "  python pitch_splitter.py song.wav -o ./out --raw --best-only --pitch-correct \\\n"
        "      --pitch-correct-stage before\n"
            "  python pitch_splitter.py song.wav -o ./out --json > result.json\n"
            "\n"
            "exit codes: 0 success, 1 processing error, 2 bad arguments or missing tool.\n"
            "With --json, progress goes to stderr and stdout holds only one JSON\n"
            "object: output_dir, sfz, sampler_map, notes_detected, notes_kept,\n"
            "settings, slices[]."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input", nargs="?", type=Path,
        help="audio file to split (WAV, AIFF, FLAC; MP3, OGG, M4A and more via "
             "ffmpeg). Omit to open the GUI.",
    )
    parser.add_argument(
        "--gui", action="store_true",
        help="open the GUI (an INPUT given here is pre-filled; set other options "
             "in the window)",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="parent folder for the new <input_stem>_slices folder "
             "(created if missing; default: current directory)",
    )

    g = parser.add_argument_group("detection and slicing")
    g.add_argument("--min-duration", type=float, default=MIN_NOTE_DURATION_S,
                   metavar="SECONDS",
                   help=f"drop notes shorter than this (default: {MIN_NOTE_DURATION_S})")
    g.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE, metavar="0-1",
                   help=f"drop notes below this amplitude/confidence (default: {MIN_CONFIDENCE})")
    g.add_argument("--pre-roll-ms", type=float, default=PRE_ROLL_MS, metavar="MS",
                   help=f"padding before each onset (default: {PRE_ROLL_MS})")
    g.add_argument("--tail-ms", type=float, default=TAIL_MS, metavar="MS",
                   help=f"padding after each note end (default: {TAIL_MS})")
    g.add_argument("--fade-ms", type=float, default=FADE_MS, metavar="MS",
                   help=f"fade-in/out length to prevent clicks (default: {FADE_MS})")

    g = parser.add_argument_group("take selection (per pitch, before processing)")
    g.add_argument("--takes-per-pitch", type=int, default=None, metavar="N",
                   help="keep only the N best takes of each pitch; extra kept takes "
                        f"become round robins; 0 = keep all (default: {TAKES_PER_PITCH}, "
                        "or 0 with --raw)")
    g.add_argument("--best-only", action="store_true",
                   help="export only the single best take of each pitch (no round "
                        "robins); same as --takes-per-pitch 1, and also applies with --raw")
    g.add_argument("--rank-by", choices=RANK_METRICS, default=RANK_BY,
                   help="how takes are ranked; 'score' combines confidence, RMS, "
                        f"duration and peak (default: {RANK_BY})")

    g = parser.add_argument_group(
        "processing (on by default with conservative settings)")
    g.add_argument("--raw", action="store_true",
                   help="keep every take and skip normalization, compression and pitch "
                        "correction (the original unprocessed output); flags given "
                        "alongside it still apply")
    g.add_argument("--normalize-lufs", type=float, default=None, metavar="LUFS",
                   help=f"loudness target for each slice (default: {NORMALIZE_LUFS}; "
                        "needs pyloudnorm)")
    g.add_argument("--no-normalize", action="store_true",
                   help="skip loudness normalization")
    g.add_argument("--compress", action=argparse.BooleanOptionalAction, default=None,
                   help=f"compress each slice after normalization (default: "
                        f"{'on' if COMPRESS else 'off'})")
    g.add_argument("--comp-threshold-db", type=float, default=COMP_THRESHOLD_DB, metavar="DB",
                   help=f"compressor threshold (default: {COMP_THRESHOLD_DB})")
    g.add_argument("--comp-ratio", type=float, default=COMP_RATIO, metavar="RATIO",
                   help=f"compressor ratio, >= 1 (default: {COMP_RATIO})")
    g.add_argument("--comp-attack-ms", type=float, default=COMP_ATTACK_MS, metavar="MS",
                   help=f"compressor attack (default: {COMP_ATTACK_MS})")
    g.add_argument("--comp-release-ms", type=float, default=COMP_RELEASE_MS, metavar="MS",
                   help=f"compressor release (default: {COMP_RELEASE_MS})")
    g.add_argument("--comp-makeup-db", type=float, default=COMP_MAKEUP_DB, metavar="DB",
                   help="gain added after compression (default: auto, which restores "
                        "each slice's loudness from before compression)")
    g.add_argument("--pitch-correct", action=argparse.BooleanOptionalAction, default=None,
                   help="snap each slice to the nearest semitone with Rubber Band, "
                        "preserving formants; needs the rubberband CLI (default: "
                        f"{'on' if PITCH_CORRECT else 'off'})")
    g.add_argument("--pitch-correct-stage", choices=("after", "before"),
                   default=PITCH_CORRECT_STAGE,
                   help="after: correct each slice separately; before: measure the "
                        "whole recording's overall tuning and correct it once, then "
                        f"slice (default: {PITCH_CORRECT_STAGE})")
    g.add_argument("--pitch-tolerance-cents", type=float, default=PITCH_TOLERANCE_CENTS,
                   metavar="CENTS",
                   help=f"skip correction when within this many cents (default: {PITCH_TOLERANCE_CENTS})")
    g.add_argument("--peak-ceiling-db", type=float, default=PEAK_CEILING_DB, metavar="DB",
                   help="lower processed slices whose peak exceeds this dBFS "
                        f"(default: {PEAK_CEILING_DB}; only when processing is on)")

    g = parser.add_argument_group("naming and export")
    g.add_argument("--note-naming", choices=("ableton", "standard"), default=NOTE_NAMING,
                   help="ableton: MIDI 60 = C3; standard: MIDI 60 = C4 "
                        f"(default: {NOTE_NAMING})")
    g.add_argument("--zone-mode", choices=("spread", "root"), default=ZONE_MODE,
                   help="spread: zones fill the keys between root notes; root: each "
                        f"zone is only its root key (default: {ZONE_MODE})")
    g.add_argument("--no-metadata", action="store_true", help="don't write metadata.csv")
    g.add_argument("--no-sampler-map", action="store_true",
                   help="don't write sampler_map.json")
    g.add_argument("--no-sfz", action="store_true", help="don't write the .sfz instrument")

    parser.add_argument("--json", action="store_true",
                        help="print a JSON summary to stdout; progress goes to stderr")
    return parser


def settings_from_args(args: argparse.Namespace,
                       parser: argparse.ArgumentParser) -> tuple[Settings, list[str]]:
    """Build Settings from the flags; returns (settings, warnings)."""
    for name in ("min_duration", "pre_roll_ms", "tail_ms", "fade_ms",
                 "comp_attack_ms", "comp_release_ms", "pitch_tolerance_cents",
                 "takes_per_pitch"):
        if (getattr(args, name) or 0) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")
    if args.comp_ratio < 1:
        parser.error("--comp-ratio must be >= 1")
    if args.normalize_lufs is not None and args.normalize_lufs > 0:
        parser.error("--normalize-lufs must be <= 0")
    if args.peak_ceiling_db > 0:
        parser.error("--peak-ceiling-db must be <= 0")
    if args.no_normalize and args.normalize_lufs is not None:
        parser.error("--no-normalize and --normalize-lufs can't be used together")
    if args.best_only and args.takes_per_pitch not in (None, 1):
        parser.error("--best-only can't be combined with --takes-per-pitch other than 1")

    def pick(value, default):  # a flag given on the command line wins over --raw
        return value if value is not None else default

    if args.no_normalize:
        normalize = None
    else:
        normalize = pick(args.normalize_lufs, None if args.raw else NORMALIZE_LUFS)
    settings = Settings(
        min_duration_s=args.min_duration, min_confidence=args.min_confidence,
        pre_roll_ms=args.pre_roll_ms, tail_ms=args.tail_ms, fade_ms=args.fade_ms,
        takes_per_pitch=1 if args.best_only else pick(
            args.takes_per_pitch, 0 if args.raw else TAKES_PER_PITCH),
        rank_by=args.rank_by, normalize_lufs=normalize,
        compress=pick(args.compress, False if args.raw else COMPRESS),
        comp_threshold_db=args.comp_threshold_db, comp_ratio=args.comp_ratio,
        comp_attack_ms=args.comp_attack_ms, comp_release_ms=args.comp_release_ms,
        comp_makeup_db=args.comp_makeup_db,
        pitch_correct=pick(args.pitch_correct, False if args.raw else PITCH_CORRECT),
        pitch_tolerance_cents=args.pitch_tolerance_cents,
        peak_ceiling_db=args.peak_ceiling_db, zone_mode=args.zone_mode,
        pitch_correct_stage=args.pitch_correct_stage, note_naming=args.note_naming,
        write_metadata=not args.no_metadata, write_sampler_map=not args.no_sampler_map,
        write_sfz=not args.no_sfz,
    )
    explicit = set()
    if args.normalize_lufs is not None:
        explicit.add("normalize")
    if args.pitch_correct:
        explicit.add("pitch_correct")
    try:
        warnings = drop_unavailable_steps(settings, explicit)
    except ToolMissing as exc:
        parser.error(str(exc))
    return settings, warnings


def run_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")
    settings, warnings = settings_from_args(args, parser)
    output_parent = args.output_dir if args.output_dir is not None else Path.cwd()
    for w in warnings:
        print(f"Warning: {w}", file=sys.stderr)

    try:
        if args.json:
            # Keep stdout clean for the JSON (basic-pitch prints to stdout too).
            with contextlib.redirect_stdout(sys.stderr):
                summary = process(args.input, output_parent, settings)
            summary["warnings"] = warnings
            print(json.dumps(summary, indent=2))
        else:
            process(args.input, output_parent, settings)
    except Exception as exc:
        traceback.print_exc()
        if args.json:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    return 0


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
def collect_inputs(text: str) -> list[Path]:
    """Expand the GUI's input field ("; "-separated files and/or folders) into
    audio files. Folders contribute their audio files (not subfolders)."""
    files = []
    for part in text.split(";"):
        part = part.strip().strip('"')
        if not part:
            continue
        p = Path(part).expanduser()
        if p.is_dir():
            files += sorted(f for f in p.iterdir()
                            if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Not found: {p}")
    return files


def open_folder(path: str) -> None:
    if sys.platform == "darwin":
        subprocess.Popen(["open", path])
    elif os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", path])


class PitchSplitterGUI:
    """Tkinter front end. Processing runs on a worker thread; it talks to the
    window only through a queue that the Tk main loop polls."""

    def __init__(self, root, prefill: Path | None = None):
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk
        self.tk, self.filedialog, self.messagebox = tk, filedialog, messagebox
        self.root = root
        self.queue: queue.Queue = queue.Queue()
        self.outputs: list[str] = []
        self.running = False
        d = Settings()
        self.have_rb = shutil.which("rubberband") is not None
        self.have_ln = importlib.util.find_spec("pyloudnorm") is not None

        root.title("Pitch Splitter")
        root.minsize(700, 640)
        V = tk.StringVar
        self.v_inputs = V(value=str(prefill) if prefill else "")
        self.v_output = V()
        self.v_best = tk.BooleanVar(value=d.takes_per_pitch == 1)
        self.v_min_dur = V(value=f"{d.min_duration_s * 1000:g}")
        self.v_min_conf = V(value=f"{d.min_confidence:g}")
        self.v_pre = V(value=f"{d.pre_roll_ms:g}")
        self.v_tail = V(value=f"{d.tail_ms:g}")
        self.v_ableton = tk.BooleanVar(value=d.note_naming == "ableton")
        self.v_norm = tk.BooleanVar(value=d.normalize_lufs is not None and self.have_ln)
        self.v_lufs = V(value=f"{d.normalize_lufs if d.normalize_lufs is not None else -18.0:g}")
        self.v_comp = tk.BooleanVar(value=d.compress)
        self.v_pitch = tk.BooleanVar(value=d.pitch_correct and self.have_rb)
        self.v_stage = V(value=d.pitch_correct_stage)
        self.v_csv = tk.BooleanVar(value=d.write_metadata)
        self.v_map = tk.BooleanVar(value=d.write_sampler_map)
        self.v_sfz = tk.BooleanVar(value=d.write_sfz)
        self.v_status = V(value="Ready")

        frm = ttk.Frame(root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(4, weight=1)

        # Files
        io = ttk.LabelFrame(frm, text="Files", padding=8)
        io.grid(row=0, column=0, columnspan=2, sticky="ew")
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

        # Slicing
        sl = ttk.LabelFrame(frm, text="Slicing", padding=8)
        sl.grid(row=1, column=0, sticky="nsew", pady=8, padx=(0, 4))
        ttk.Checkbutton(sl, text="Best take only (one slice per pitch)",
                        variable=self.v_best).grid(row=0, column=0, columnspan=2, sticky="w")
        self._spin(sl, 1, "Min duration (ms)", self.v_min_dur, 0, 5000, 10)
        self._spin(sl, 2, "Min confidence", self.v_min_conf, 0, 1, 0.05)
        ttk.Label(sl, text="Padding (ms)").grid(row=3, column=0, sticky="w", pady=2)
        pad = ttk.Frame(sl)
        pad.grid(row=3, column=1, sticky="w")
        ttk.Label(pad, text="before").pack(side="left")
        ttk.Spinbox(pad, from_=0, to=1000, increment=5, width=5,
                    textvariable=self.v_pre).pack(side="left", padx=(2, 6))
        ttk.Label(pad, text="after").pack(side="left")
        ttk.Spinbox(pad, from_=0, to=1000, increment=5, width=5,
                    textvariable=self.v_tail).pack(side="left", padx=2)
        ttk.Checkbutton(sl, text="Ableton note names (C3 = MIDI 60)",
                        variable=self.v_ableton).grid(row=4, column=0, columnspan=2,
                                                      sticky="w", pady=(4, 0))

        # Processing
        pr = ttk.LabelFrame(frm, text="Processing", padding=8)
        pr.grid(row=1, column=1, sticky="nsew", pady=8, padx=(4, 0))
        row = ttk.Frame(pr)
        row.grid(row=0, column=0, sticky="w")
        norm = ttk.Checkbutton(row, text="Normalize loudness to", variable=self.v_norm)
        norm.pack(side="left")
        lufs = ttk.Spinbox(row, from_=-40, to=0, increment=1, width=5, textvariable=self.v_lufs)
        lufs.pack(side="left", padx=4)
        ttk.Label(row, text="LUFS").pack(side="left")
        if not self.have_ln:
            norm.state(["disabled"])
            lufs.state(["disabled"])
            ttk.Label(pr, foreground="gray", text="pyloudnorm not installed").grid(
                row=1, column=0, sticky="w", padx=20)
        ttk.Checkbutton(pr, text="Compression (gentle)", variable=self.v_comp).grid(
            row=2, column=0, sticky="w", pady=(4, 0))
        pitch = ttk.Checkbutton(pr, text="Pitch correction (Rubber Band)",
                                variable=self.v_pitch)
        pitch.grid(row=3, column=0, sticky="w", pady=(4, 0))
        after = ttk.Radiobutton(pr, text="After slicing (each slice)", value="after",
                                variable=self.v_stage)
        before = ttk.Radiobutton(pr, text="Before slicing (whole recording)",
                                 value="before", variable=self.v_stage)
        after.grid(row=4, column=0, sticky="w", padx=20)
        before.grid(row=5, column=0, sticky="w", padx=20)
        if not self.have_rb:
            for w in (pitch, after, before):
                w.state(["disabled"])
            ttk.Label(pr, foreground="gray", text="Rubber Band CLI not found").grid(
                row=6, column=0, sticky="w", padx=20)

        # Export
        ex = ttk.LabelFrame(frm, text="Export", padding=8)
        ex.grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Checkbutton(ex, text="metadata.csv", variable=self.v_csv).pack(side="left")
        ttk.Checkbutton(ex, text="sampler_map.json", variable=self.v_map).pack(
            side="left", padx=12)
        ttk.Checkbutton(ex, text=".sfz instrument", variable=self.v_sfz).pack(side="left")

        # Run controls
        bar = ttk.Frame(frm)
        bar.grid(row=3, column=0, columnspan=2, sticky="ew", pady=8)
        self.run_btn = ttk.Button(bar, text="Run", command=self.run)
        self.run_btn.pack(side="left")
        self.open_btn = ttk.Button(bar, text="Open output folder", command=self.open_output)
        self.open_btn.pack(side="left", padx=8)
        self.open_btn.state(["disabled"])
        ttk.Label(bar, textvariable=self.v_status).pack(side="left", padx=8)

        # Log
        self.log_box = scrolledtext.ScrolledText(frm, height=14, state="disabled",
                                                 wrap="word")
        self.log_box.grid(row=4, column=0, columnspan=2, sticky="nsew")

        root.after(100, self._poll)

    def _spin(self, parent, row, label, var, lo, hi, step):
        from tkinter import ttk
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Spinbox(parent, from_=lo, to=hi, increment=step, width=8,
                    textvariable=var).grid(row=row, column=1, sticky="w", pady=2)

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
                elif kind == "done":
                    self._finish(*payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    # -- run
    def settings_from_form(self) -> Settings:
        def num(var, name, lo=None, hi=None):
            try:
                value = float(var.get())
            except ValueError:
                raise ValueError(f"{name} must be a number") from None
            if (lo is not None and value < lo) or (hi is not None and value > hi):
                raise ValueError(f"{name} must be between {lo} and {hi}")
            return value

        return Settings(
            min_duration_s=num(self.v_min_dur, "Min duration", 0, 60000) / 1000,
            min_confidence=num(self.v_min_conf, "Min confidence", 0, 1),
            pre_roll_ms=num(self.v_pre, "Padding before", 0, 10000),
            tail_ms=num(self.v_tail, "Padding after", 0, 10000),
            takes_per_pitch=1 if self.v_best.get() else 0,
            normalize_lufs=num(self.v_lufs, "Target LUFS", -70, 0) if self.v_norm.get() else None,
            compress=self.v_comp.get(),
            pitch_correct=self.v_pitch.get(),
            pitch_correct_stage=self.v_stage.get(),
            note_naming="ableton" if self.v_ableton.get() else "standard",
            write_metadata=self.v_csv.get(),
            write_sampler_map=self.v_map.get(),
            write_sfz=self.v_sfz.get(),
        )

    def run(self):
        if self.running:
            return
        try:
            files = collect_inputs(self.v_inputs.get())
            if not files:
                raise ValueError("Choose at least one input audio file or folder.")
            settings = self.settings_from_form()
        except (ValueError, OSError) as exc:
            self.messagebox.showerror("Pitch Splitter", str(exc), parent=self.root)
            return
        output = self.v_output.get().strip()
        self.running = True
        self.outputs = []
        self.run_btn.state(["disabled"])
        self.open_btn.state(["disabled"])
        self.v_status.set(f"Processing {len(files)} file(s)…")
        threading.Thread(target=self._work, args=(files, output, settings),
                         daemon=True).start()

    def _work(self, files: list[Path], output: str, settings: Settings):
        outputs, failures = [], 0
        for w in drop_unavailable_steps(settings):
            self.log(f"Warning: {w}")
        for n, path in enumerate(files, start=1):
            self.log(f"\n=== [{n}/{len(files)}] {path.name} ===")
            try:
                parent = Path(output).expanduser() if output else path.parent
                summary = process(path, parent, settings, log=self.log)
                outputs.append(summary["output_dir"])
            except Exception as exc:
                failures += 1
                self.log(f"ERROR processing {path.name}: {type(exc).__name__}: {exc}")
        self.queue.put(("done", outputs, failures))

    def _finish(self, outputs: list[str], failures: int):
        self.running = False
        self.outputs = outputs
        self.run_btn.state(["!disabled"])
        if outputs:
            self.open_btn.state(["!disabled"])
        status = f"Done: {len(outputs)} folder(s) written"
        if failures:
            status += f", {failures} failed (see log)"
        self.v_status.set(status)
        self._append(status)

    def open_output(self):
        if not self.outputs:
            return
        target = (self.outputs[0] if len(self.outputs) == 1
                  else os.path.commonpath(self.outputs))
        try:
            open_folder(target)
        except Exception as exc:
            self.messagebox.showerror("Pitch Splitter", f"Couldn't open {target}: {exc}",
                                      parent=self.root)


def run_gui(prefill: Path | None = None) -> int:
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
    PitchSplitterGUI(root, prefill)
    root.mainloop()
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.gui or args.input is None:
        return run_gui(args.input)
    return run_cli(args, parser)


if __name__ == "__main__":
    sys.exit(main())
