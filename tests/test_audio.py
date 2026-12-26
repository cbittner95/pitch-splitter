import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import sine
from pitch_splitter import detection
from pitch_splitter.audio import apply_fades, peak_of
from pitch_splitter.pipeline import process
from pitch_splitter.settings import Settings


def test_apply_fades_bounds_and_short_audio():
    audio = np.ones((100, 2), dtype=np.float32)
    faded = apply_fades(audio, 10)
    assert faded.shape == audio.shape
    assert np.all(faded[0] == 0.0)
    assert np.all(faded[-1] == 0.0)
    assert np.all(faded[50] == 1.0)
    # Original array must not be mutated
    assert np.all(audio[0] == 1.0)

    # Very short audio clamps fade_len safely to n // 2
    tiny = np.ones((3, 1), dtype=np.float32)
    faded_tiny = apply_fades(tiny, 100)
    assert faded_tiny.shape == tiny.shape
    assert faded_tiny[0, 0] == 0.0
    assert faded_tiny[-1, 0] == 0.0

    # Zero-length fade returns copy unchanged
    assert np.array_equal(apply_fades(audio, 0), audio)


def test_apply_fades_separate_in_out_and_cosine():
    audio = np.ones((100, 1), dtype=np.float32)
    faded = apply_fades(audio, fade_in_len=10, fade_out_len=20, curve="cosine")
    assert faded[0, 0] == 0.0
    assert faded[-1, 0] == 0.0
    assert np.all(faded[10:80] == 1.0)
    # Cosine midpoint should be close to 0.5 and strictly smoother than linear at edges
    assert math.isclose(float(faded[1, 0]), 0.5 * (1 - math.cos(math.pi * (1 / 9))), rel_tol=1e-5)
    assert float(faded[1, 0]) < 1 / 9


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_ffmpeg_reads_other_formats(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), sine(261.63, sr=22050, duration_s=1.0), 22050)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), str(tmp_path / "clip.m4a")],
                   check=True)
    analysed = []

    def detect(path, *_):
        analysed.append(sf.info(str(path)))
        return [(0.2, 0.8, 60, 0.9, [])]

    monkeypatch.setattr(detection, "detect_notes", detect)
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=False)
    summary = process(tmp_path / "clip.m4a", tmp_path / "out", s)
    assert summary["decoder"] == "ffmpeg"
    assert (summary["sample_rate"], summary["channels"]) == (22050, 2)
    assert analysed[0].samplerate == 22050  # the detector reads the decoded copy
    written, _sr = sf.read(str(Path(summary["output_dir"]) / "060_C3_001.wav"))
    assert peak_of(written) == pytest.approx(0.5, abs=0.05)
