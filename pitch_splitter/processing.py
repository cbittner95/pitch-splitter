"""What happens to the sound of a slice: noise gate, loudness, compression, pitch
correction, peak ceiling and fades. process_take() does it all."""

import functools
import importlib.util
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import apply_fades, peak_of, rms_of, to_db, true_peak_of
from .config import MAX_GAIN_DB, MAX_PITCH_ANALYSIS_S, MIN_PITCH_PERIOD_SAMPLES
from .settings import Settings, ToolMissing
from .takes import Take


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
    bend_range_cents: float | None = None, log=print, semitones: int = 0,
) -> np.ndarray:
    """Move a slice of the note `midi` to that note's exact pitch, and by `semitones` from
    there. That's done in one go, as every pitch shift costs some quality."""
    offset = (None if _bends_too_much(bend_range_cents, s)
              else estimate_offset_cents(x, sr, midi))
    info["pitch_offset_cents"] = round(offset, 1) if offset is not None else None
    correction = 0.0 if offset is None or abs(offset) < s.pitch_tolerance_cents else -offset
    info["pitch_shift_cents"] = round(correction, 1)
    if not correction and not semitones:
        return x
    return rubberband_shift(x, sr, semitones + correction / 100.0, log)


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


def fade(x: np.ndarray, sr: int, s: Settings) -> np.ndarray:
    """Fade a slice in and out."""
    fade_in = int(round(s.fade_in_ms / 1000.0 * sr))
    fade_out = int(round(s.fade_out_ms / 1000.0 * sr))
    return apply_fades(x, fade_in, fade_out, curve=s.fade_curve)


def process_take(take: Take, sr: int, s: Settings, log=print) -> np.ndarray:
    """Gate -> normalize -> compress -> pitch-correct (stage=after) and move to the pitch that
    it fills in -> peak ceiling -> fades."""
    x, info = take.audio, take.processing
    if s.gate_threshold_db is not None:
        x = apply_gate(x, sr, s.gate_threshold_db, info)
    if s.normalize_lufs is not None:
        x = normalize_loudness(x, sr, s.normalize_lufs, info, max_gain_db=s.max_gain_db)
    if s.compress:
        x = compress(x, sr, s, info)
    if s.pitch_correct and s.pitch_correct_stage == "after":
        x = pitch_correct(x, sr, take.pitch - take.shift, s, info,
                          bend_range_cents=take.bend_range_cents, log=log, semitones=take.shift)
    elif take.shift:
        x = rubberband_shift(x, sr, take.shift, log)
    if s.any_processing or take.shift:  # which can raise peaks, too
        ceiling = 10 ** (s.peak_ceiling_db / 20)
        peak = true_peak_of(x) if s.true_peak else peak_of(x)
        info["peak_limit_db"] = 0.0
        if peak > ceiling:
            info["peak_limit_db"] = round(to_db(ceiling / peak), 2)
            x = (x * (ceiling / peak)).astype(np.float32)
    out = fade(x, sr, s)
    if (s.normalize_lufs is not None or s.compress) and importlib.util.find_spec("pyloudnorm"):
        lufs_after = measure_lufs(out, sr)
        info["lufs_after"] = round(lufs_after, 2) if math.isfinite(lufs_after) else None
    return out
