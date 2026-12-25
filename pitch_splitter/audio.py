"""Audio files, levels and fades."""

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

AUDIO_EXTENSIONS = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".oga", ".opus",
                    ".m4a", ".aac", ".wma", ".mp4"}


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
