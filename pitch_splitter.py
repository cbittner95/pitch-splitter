#!/usr/bin/env python3
"""
pitch_splitter.py - Detect polyphonic notes in an audio clip with basic-pitch
and slice the clip into one 24-bit WAV sample per note, named for Ableton.
By default it keeps the best take of each pitch and applies conservative
loudness normalization, compression and formant-preserving pitch correction
(--raw turns all of that off), and writes SFZ/JSON sampler mappings.

Install (use Python 3.10 or 3.11; basic-pitch's TensorFlow pin does not
support 3.13):
    pip install basic-pitch soundfile librosa "numpy<2" "setuptools<81" pyloudnorm

Why the pins: basic-pitch installs TensorFlow 2.14, which crashes on import
with NumPy 2.x, and its `resampy` dependency still imports `pkg_resources`,
which setuptools 81+ no longer provides.

Optional system tools (if pyloudnorm, librosa, or Rubber Band is missing, the
default normalization or pitch correction is skipped with a warning):
  - ffmpeg: reads formats soundfile can't (M4A/AAC, Opus, WMA, video files...).
      macOS: brew install ffmpeg   Debian/Ubuntu: sudo apt install ffmpeg
  - Rubber Band CLI: needed for --pitch-correct (alongside librosa).
      macOS: brew install rubberband   Debian/Ubuntu: sudo apt install rubberband-cli
  - tkinter: needed only for dialog mode (Debian/Ubuntu: sudo apt install python3-tk).

Usage:
    Dialog mode (needs a display):
        python pitch_splitter.py
    Pick an input file, then a parent output folder, in the dialogs that open.

    Command-line mode (no dialogs, no display, no tkinter needed):
        python pitch_splitter.py INPUT [-o OUTPUT_PARENT_DIR] [options]
        python pitch_splitter.py INPUT -o out --json   # machine-readable summary
    See `python pitch_splitter.py --help` for every option.

Pipeline: decode -> detect notes -> filter -> slice -> rank/select takes per
pitch -> normalize -> compress -> pitch-correct -> peak ceiling -> fades ->
write WAVs, metadata.csv, <stem>.sfz and sampler_map.json.
"""

__version__ = "0.1.0"
SCHEMA_VERSION = 1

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
MAX_GAIN_DB = 24.0          # cap positive normalization boost to avoid raising noise floor
COMPRESS = True
COMP_THRESHOLD_DB = -12.0   # gentle: only peaks above this are reduced
COMP_RATIO = 2.0
COMP_ATTACK_MS = 10.0       # slow enough to let each note's attack through
COMP_RELEASE_MS = 100.0
COMP_MAKEUP_DB = None       # dB after compression; None = auto (restore pre-comp loudness)
PITCH_CORRECT = True        # snap slices to the nearest semitone (formant-preserving)
PITCH_TOLERANCE_CENTS = 5.0 # leave slices this close to the semitone untouched
MAX_PITCH_ANALYSIS_S = 3.0  # cap audio window sent to pYIN so long pads stay fast
PEAK_CEILING_DB = -1.0      # sample-peak limit applied after any processing (dBFS)

# Sampler mapping
ZONE_MODE = "spread"        # spread: fill key gaps between roots; root: one key per root
ZONE_EDGE_SEMITONES = 12    # in spread mode, how far the lowest/highest zones extend
# ---------------------------------------------------------------------------

import argparse
import contextlib
import csv
import functools
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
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
    max_gain_db: float | None = MAX_GAIN_DB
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
def midi_to_ableton_name(midi: int) -> str:
    """MIDI note number -> Ableton-style name, where MIDI 60 = C3 (sharps only)."""
    octave = midi // 12 - 2
    return f"{NOTE_NAMES[midi % 12]}{octave}"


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
def load_audio(input_path: Path, tmp_dir: Path):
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
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(input_path),
           "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", str(decoded)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {input_path.name}: "
                           f"{result.stderr.strip() or 'unknown error'}")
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

    fmin = float(librosa.midi_to_hz(midi - 2))
    fmax = float(librosa.midi_to_hz(midi + 2))
    # About four periods of the lowest searched pitch per analysis frame.
    frame_length = max(2048, 1 << math.ceil(math.log2(4 * sr / fmin)))
    mono = x.mean(axis=1)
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


def rubberband_shift(x: np.ndarray, sr: int, semitones: float) -> np.ndarray:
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
        y, _ = sf.read(str(dst), dtype="float32", always_2d=True)
    n = x.shape[0]
    if y.shape[0] >= n:
        return y[:n]
    return np.pad(y, ((0, n - y.shape[0]), (0, 0)))


def pitch_correct(x: np.ndarray, sr: int, midi: int, s: Settings, info: dict) -> np.ndarray:
    offset = estimate_offset_cents(x, sr, midi)
    info["pitch_offset_cents"] = round(offset, 1) if offset is not None else None
    if offset is None or abs(offset) < s.pitch_tolerance_cents:
        info["pitch_shift_cents"] = 0.0
        return x
    info["pitch_shift_cents"] = round(-offset, 1)
    return rubberband_shift(x, sr, -offset / 100.0)


def process_take(take: Take, sr: int, s: Settings) -> np.ndarray:
    """Normalize -> compress -> pitch-correct -> peak ceiling -> fades."""
    x, info = take.audio, take.processing
    if s.normalize_lufs is not None:
        x = normalize_loudness(x, sr, s.normalize_lufs, info, max_gain_db=s.max_gain_db)
    if s.compress:
        x = compress(x, sr, s, info)
    if s.pitch_correct:
        x = pitch_correct(x, sr, take.pitch, s, info)
    if s.any_processing:
        ceiling = 10 ** (s.peak_ceiling_db / 20)
        peak = peak_of(x)
        info["peak_limit_db"] = 0.0
        if peak > ceiling:
            info["peak_limit_db"] = round(to_db(ceiling / peak), 2)
            x = (x * (ceiling / peak)).astype(np.float32)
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


def write_sampler_files(out_dir: Path, stem: str, takes: list[Take], sr: int,
                        mode: str, source: str) -> tuple[Path, Path]:
    """Write <stem>.sfz and sampler_map.json. Takes of one pitch form a
    round-robin group, ordered best take first."""
    by_pitch: dict[int, list[Take]] = {}
    for t in sorted(takes, key=lambda t: (t.pitch, t.take_rank)):
        by_pitch.setdefault(t.pitch, []).append(t)
    zones = key_zones(list(by_pitch), mode)

    lines = [
        f"// Generated by pitch_splitter.py from {source}",
        "// One <group> per root note; multiple takes of a note are round robins",
        "// (seq_length / seq_position), best take first.",
        "<control>",
        "default_path=./",
        "<global>",
        "ampeg_release=0.05",
    ]
    zone_list = []
    for pitch, group in by_pitch.items():
        lo, hi = zones[pitch]
        header = f"<group> lokey={lo} hikey={hi} pitch_keycenter={pitch}"
        if len(group) > 1:
            header += f" seq_length={len(group)}"
        lines += ["", f"// {midi_to_ableton_name(pitch)}", header]
        rr = []
        for pos, t in enumerate(group, start=1):
            region = f"<region> sample={t.filename}"
            if len(group) > 1:
                region += f" seq_position={pos}"
            lines.append(region)
            rr.append({"sample": t.filename, "seq_position": pos,
                       "take_rank": t.take_rank, "score": round(t.score, 4),
                       "confidence": round(t.confidence, 4)})
        zone_list.append({"root_note": pitch, "root_name": midi_to_ableton_name(pitch),
                          "lokey": lo, "hikey": hi, "round_robin_count": len(group),
                          "round_robin": rr})

    sfz_path = out_dir / f"{stem}.sfz"
    sfz_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    map_path = out_dir / "sampler_map.json"
    map_path.write_text(json.dumps({
        "version": __version__, "schema_version": SCHEMA_VERSION,
        "source": source, "sample_rate": sr, "zone_mode": mode,
        "note_naming": "Ableton (MIDI 60 = C3)", "zones": zone_list,
    }, indent=2) + "\n", encoding="utf-8")
    return sfz_path, map_path


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def process(input_path: Path, parent_dir: Path, settings: Settings | None = None) -> dict:
    """Detect notes in input_path and write slices to a new folder in parent_dir.

    Returns a summary dict (output folder, counts, settings, and one entry per slice).
    """
    s = settings or Settings()
    warnings: list[str] = []
    print(f"Input file:    {input_path}")

    with tempfile.TemporaryDirectory() as td:
        audio, sr, analysis_path, decoder = load_audio(input_path, Path(td))
        total_frames, channels = audio.shape
        print(f"Audio:         {sr} Hz, {channels} channel(s), "
              f"{total_frames / sr:.2f} s (decoded with {decoder})")

        print("Running basic-pitch note detection (this can take a moment)...")
        note_events = detect_notes(analysis_path)
    print(f"Notes detected: {len(note_events)}")

    candidates = []
    out_of_range = 0
    for start, end, pitch, amp, *_ in note_events:
        pitch_int = int(pitch)
        if not 0 <= pitch_int <= 127:
            out_of_range += 1
            continue
        if (end - start) >= s.min_duration_s and amp >= s.min_confidence:
            candidates.append((float(start), float(end), pitch_int, float(amp)))
    if out_of_range:
        msg = f"Skipped {out_of_range} detected note(s) outside MIDI range 0-127."
        warnings.append(msg)
        print(f"Warning: {msg}", file=sys.stderr)
    print(f"Notes kept:    {len(candidates)} "
          f"(min duration {s.min_duration_s}s, min confidence {s.min_confidence})")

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
        takes.append(Take(pitch, midi_to_ableton_name(pitch), conf, start_frame,
                          end_frame, seg, rms_db=to_db(rms_of(seg)), peak_db=to_db(peak_of(seg))))

    takes = rank_and_select(takes, s.rank_by, s.takes_per_pitch)
    if s.takes_per_pitch > 0:
        print(f"Takes kept:    {len(takes)} (best {s.takes_per_pitch} per pitch, "
              f"ranked by {s.rank_by})")
    if not takes:
        msg = "No notes passed the filters; wrote empty metadata and sampler files."
        warnings.append(msg)
        print(f"Warning: {msg}", file=sys.stderr)
    # Sort by pitch, then by time, so slice indices follow the browser order.
    takes.sort(key=lambda t: (t.pitch, t.start_frame))

    parent_dir.mkdir(parents=True, exist_ok=True)
    out_dir = unique_output_dir(parent_dir, input_path.stem)
    out_dir.mkdir()

    slices = []
    for idx, t in enumerate(takes, start=1):
        t.filename = f"{t.pitch:03d}_{t.note_name}_{idx:03d}.wav"
        segment = process_take(t, sr, s)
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
        print(f"  [{idx:3d}/{len(takes)}] {t.filename}")

    write_metadata_csv(out_dir / "metadata.csv", slices)
    sfz_path, map_path = write_sampler_files(out_dir, input_path.stem, takes, sr,
                                             s.zone_mode, input_path.name)

    print(f"Output folder: {out_dir}")
    return {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "input_file": str(input_path),
        "decoder": decoder,
        "output_dir": str(out_dir),
        "metadata_csv": str(out_dir / "metadata.csv"),
        "sfz": str(sfz_path),
        "sampler_map": str(map_path),
        "sample_rate": sr,
        "channels": channels,
        "notes_detected": len(note_events),
        "notes_passed_filters": len(candidates),
        "notes_kept": len(slices),
        "settings": asdict(s),
        "warnings": warnings,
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
            "  python pitch_splitter.py song.wav -o ./out --json > result.json\n"
            "\n"
            "exit codes: 0 success, 1 processing error, 2 bad arguments or missing tool, "
            "130 interrupted.\n"
            "With --json, progress goes to stderr and stdout holds only one JSON\n"
            "object: output_dir, sfz, sampler_map, notes_detected, notes_kept,\n"
            "settings, warnings, slices[]. On failure it is {\"error\": \"...\"}."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input", nargs="?", type=Path,
        help="audio file to split (WAV, AIFF, FLAC; MP3, OGG, M4A and more via "
             "ffmpeg). Omit to use the dialogs.",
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
    g.add_argument("--pitch-tolerance-cents", type=float, default=None,
                   metavar="CENTS",
                   help=("skip correction when within this many cents "
                         f"(default: {PITCH_TOLERANCE_CENTS})"))
    g.add_argument("--peak-ceiling-db", type=float, default=None, metavar="DB",
                   help="lower processed slices whose peak exceeds this dBFS "
                        f"(default: {PEAK_CEILING_DB}; only when processing is on)")

    g = parser.add_argument_group("sampler export")
    g.add_argument("--zone-mode", choices=("spread", "root"), default=ZONE_MODE,
                   help="spread: zones fill the keys between root notes; root: each "
                        f"zone is only its root key (default: {ZONE_MODE})")

    parser.add_argument("--json", action="store_true",
                        help="print a JSON summary to stdout; progress goes to stderr")
    return parser


def settings_from_args(args: argparse.Namespace,
                       parser: argparse.ArgumentParser) -> tuple[Settings, list[str]]:
    """Build Settings from the flags; returns (settings, warnings)."""
    float_names = (
        "min_duration", "min_confidence", "pre_roll_ms", "tail_ms", "fade_ms",
        "normalize_lufs", "max_gain_db", "comp_threshold_db", "comp_ratio",
        "comp_attack_ms", "comp_release_ms", "comp_makeup_db",
        "pitch_tolerance_cents", "peak_ceiling_db",
    )
    for name in float_names:
        val = getattr(args, name)
        if val is not None and not math.isfinite(val):
            parser.error(f"--{name.replace('_', '-')} must be a finite number")

    def pick(value, default):  # a flag given on the command line wins over --raw
        return value if value is not None else default

    max_gain_db = pick(args.max_gain_db, MAX_GAIN_DB)
    comp_threshold_db = pick(args.comp_threshold_db, COMP_THRESHOLD_DB)
    comp_ratio = pick(args.comp_ratio, COMP_RATIO)
    comp_attack_ms = pick(args.comp_attack_ms, COMP_ATTACK_MS)
    comp_release_ms = pick(args.comp_release_ms, COMP_RELEASE_MS)
    comp_makeup_db = pick(args.comp_makeup_db, COMP_MAKEUP_DB)
    pitch_tolerance_cents = pick(args.pitch_tolerance_cents, PITCH_TOLERANCE_CENTS)
    peak_ceiling_db = pick(args.peak_ceiling_db, PEAK_CEILING_DB)

    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be between 0 and 1")
    for name, val in (
        ("min-duration", args.min_duration),
        ("pre-roll-ms", args.pre_roll_ms),
        ("tail-ms", args.tail_ms),
        ("fade-ms", args.fade_ms),
        ("max-gain-db", max_gain_db),
        ("comp-attack-ms", comp_attack_ms),
        ("comp-release-ms", comp_release_ms),
        ("pitch-tolerance-cents", pitch_tolerance_cents),
        ("takes-per-pitch", args.takes_per_pitch),
    ):
        if val is not None and val < 0:
            parser.error(f"--{name} must be >= 0")
    if comp_ratio < 1:
        parser.error("--comp-ratio must be >= 1")
    if args.normalize_lufs is not None and args.normalize_lufs > 0:
        parser.error("--normalize-lufs must be <= 0")
    if peak_ceiling_db > 0:
        parser.error("--peak-ceiling-db must be <= 0")
    if args.no_normalize and args.normalize_lufs is not None:
        parser.error("--no-normalize and --normalize-lufs can't be used together")

    if args.no_normalize:
        normalize = None
    else:
        normalize = pick(args.normalize_lufs, None if args.raw else NORMALIZE_LUFS)
    settings = Settings(
        min_duration_s=args.min_duration, min_confidence=args.min_confidence,
        pre_roll_ms=args.pre_roll_ms, tail_ms=args.tail_ms, fade_ms=args.fade_ms,
        takes_per_pitch=pick(args.takes_per_pitch, 0 if args.raw else TAKES_PER_PITCH),
        rank_by=args.rank_by, normalize_lufs=normalize, max_gain_db=max_gain_db,
        compress=pick(args.compress, False if args.raw else COMPRESS),
        comp_threshold_db=comp_threshold_db, comp_ratio=comp_ratio,
        comp_attack_ms=comp_attack_ms, comp_release_ms=comp_release_ms,
        comp_makeup_db=comp_makeup_db,
        pitch_correct=pick(args.pitch_correct, False if args.raw else PITCH_CORRECT),
        pitch_tolerance_cents=pitch_tolerance_cents,
        peak_ceiling_db=peak_ceiling_db, zone_mode=args.zone_mode,
    )

    warnings: list[str] = []
    if settings.normalize_lufs is None and args.max_gain_db is not None:
        warnings.append("--max-gain-db ignored because normalization is disabled")
    if not settings.compress and any(
        getattr(args, n) is not None
        for n in ("comp_threshold_db", "comp_ratio", "comp_attack_ms",
                  "comp_release_ms", "comp_makeup_db")
    ):
        warnings.append("compressor options ignored because compression is disabled")
    if not settings.pitch_correct and args.pitch_tolerance_cents is not None:
        warnings.append("--pitch-tolerance-cents ignored because pitch correction is disabled")
    if not settings.any_processing and args.peak_ceiling_db is not None:
        warnings.append("--peak-ceiling-db ignored because all processing is disabled")

    explicit = set()
    if args.normalize_lufs is not None:
        explicit.add("normalize")
    if args.pitch_correct:
        explicit.add("pitch_correct")
    try:
        warnings.extend(drop_unavailable_steps(settings, explicit))
    except ToolMissing as exc:
        parser.error(str(exc))
    return settings, warnings


def run_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if isinstance(parser, JsonAwareArgumentParser):
        parser.json_mode = args.json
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
            summary["warnings"] = warnings + summary.get("warnings", [])
            print(json.dumps(summary, indent=2))
        else:
            process(args.input, output_parent, settings)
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


# ---------------------------------------------------------------------------
# Dialog mode (uses the default settings from the top of the file)
# ---------------------------------------------------------------------------
def run_dialogs() -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
        root = tk.Tk()
    except Exception as exc:  # no tkinter installed, or no display available
        print(
            f"Cannot open dialogs ({type(exc).__name__}: {exc}).\n"
            "Run in command-line mode instead, e.g.:\n"
            "    python pitch_splitter.py INPUT.wav -o OUTPUT_DIR\n"
            "See --help for all options.",
            file=sys.stderr,
        )
        return 2

    root.withdraw()  # hide the empty main window; only the dialogs show
    root.attributes("-topmost", True)  # bring the dialogs to the front
    root.update()

    try:
        input_file = filedialog.askopenfilename(
            parent=root, title="Choose an audio file to split",
            filetypes=AUDIO_FILETYPES,
        )
        if not input_file:
            print("No input file chosen. Exiting.")
            return 0

        output_parent = filedialog.askdirectory(
            parent=root, title="Choose a folder for the slices",
            mustexist=True,
        )
        if not output_parent:
            print("No output folder chosen. Exiting.")
            return 0

        settings = Settings()
        warnings = drop_unavailable_steps(settings)
        for w in warnings:
            print(f"Warning: {w}", file=sys.stderr)
        try:
            summary = process(Path(input_file), Path(output_parent), settings)
        except Exception as exc:  # report any failure in a dialog too
            traceback.print_exc()
            messagebox.showerror(
                "Pitch Splitter: error", f"{type(exc).__name__}: {exc}", parent=root
            )
            return 1

        all_warnings = warnings + summary.get("warnings", [])
        messagebox.showinfo(
            "Pitch Splitter: done",
            f"Detected {summary['notes_detected']} notes, wrote "
            f"{summary['notes_kept']} slices to:\n\n{summary['output_dir']}"
            + "".join(f"\n\nWarning: {w}" for w in all_warnings),
            parent=root,
        )
        return 0
    finally:
        root.destroy()


def main(argv=None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser(json_mode="--json" in raw_argv)
    args = parser.parse_args(raw_argv)
    if args.input is None:
        return run_dialogs()
    return run_cli(args, parser)


if __name__ == "__main__":
    sys.exit(main())
