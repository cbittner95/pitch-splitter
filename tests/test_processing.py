import importlib.util
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import hz, make_take, plucks, sine
from pitch_splitter import detection, processing
from pitch_splitter.audio import peak_of, true_peak_of
from pitch_splitter.cli import main
from pitch_splitter.pipeline import process
from pitch_splitter.processing import (
    apply_gate,
    estimate_offset_cents,
    measure_lufs,
    normalize_loudness,
    pitch_correct,
    process_take,
)
from pitch_splitter.settings import RAW_SETTINGS, Settings


def test_measure_lufs_short_silent_and_non_finite():
    sr = 44100
    assert measure_lufs(np.zeros((0, 2), dtype=np.float32), sr) == -math.inf
    assert measure_lufs(np.zeros((1, 2), dtype=np.float32), sr) == -math.inf
    assert measure_lufs(np.zeros((5000, 2), dtype=np.float32), sr) == -math.inf

    with_nan = sine(440.0, sr=sr, duration_s=0.2)
    with_nan[10, 0] = np.nan
    assert measure_lufs(with_nan, sr) == -math.inf

    # Short slice (< 400 ms) still produces a finite loudness estimate
    short = sine(440.0, sr=sr, duration_s=0.18, amp=0.3)
    lufs = measure_lufs(short, sr)
    assert math.isfinite(lufs)


def test_normalize_loudness_caps_positive_gain():
    sr = 44100
    very_quiet = sine(440.0, sr=sr, duration_s=0.5, amp=1e-3)  # ~ -60 dBFS
    info: dict = {}
    out = normalize_loudness(very_quiet, sr, -18.0, info, max_gain_db=18.0)
    assert out.dtype == np.float32
    assert info["gain_db"] == 18.0
    assert info["lufs_before"] is not None
    assert info["lufs_before"] < -40.0


def test_normalize_loudness_silent_slice():
    sr = 44100
    silent = np.zeros((2000, 2), dtype=np.float32)
    info: dict = {}
    out = normalize_loudness(silent, sr, -18.0, info)
    assert info["lufs_before"] is None
    assert info["gain_db"] == 0.0
    assert np.array_equal(out, silent)


def test_compress_and_peak_ceiling_preserve_float32():
    sr = 44100
    audio = sine(440.0, sr=sr, duration_s=0.5, amp=0.9)
    take = make_take(69, 0, audio)
    settings = Settings(
        normalize_lufs=None, compress=True, pitch_correct=False, peak_ceiling_db=-3.0
    )
    out = process_take(take, sr, settings)
    assert out.dtype == np.float32
    assert take.processing["comp_max_gr_db"] > 0.0
    assert take.processing["peak_limit_db"] < 0.0
    assert peak_of(out) <= 10 ** (-3.0 / 20) + 1e-6


def test_true_peak_and_lufs_after_reported():
    sr = 44100
    # Construct a near-Nyquist signal whose inter-sample peak exceeds sample peak
    t = np.arange(sr // 2) / sr
    wave = (0.9 * np.sin(2 * np.pi * (sr * 0.25) * t + np.pi / 4)).astype(np.float32)
    audio = np.repeat(wave[:, np.newaxis], 2, axis=1)
    assert true_peak_of(audio) >= peak_of(audio)

    take = make_take(69, 0, sine(440.0, sr=sr, duration_s=0.5, amp=0.8))
    s = Settings(
        normalize_lufs=-18.0, compress=True, pitch_correct=False,
        peak_ceiling_db=-3.0, true_peak=True,
    )
    out = process_take(take, sr, s)
    assert out.dtype == np.float32
    assert math.isfinite(take.processing["lufs_after"])


@pytest.mark.parametrize("sr", [8000, 44100])
def test_apply_gate(sr):
    """A low note that decays into noise, after 0.2 s of noise alone."""
    t = np.arange(int(1.5 * sr)) / sr
    since = np.maximum(t - 0.2, 0)
    note = 0.5 * np.exp(-7 * since) * np.sin(2 * np.pi * 30 * since)
    x = np.stack([note, note / 2], axis=1)
    x = (x + 2e-4 * np.random.default_rng(0).standard_normal(x.shape)).astype(np.float32)
    loud = np.flatnonzero(np.abs(x).max(axis=1) >= 10 ** (-50 / 20))
    first, last = loud[0], loud[-1]

    info: dict = {}
    out = apply_gate(x, sr, -50.0, info)
    assert out.shape == x.shape and out.dtype == np.float32
    # Untouched from the first loud moment to the last, however low the note
    assert np.array_equal(out[first:last + 1], x[first:last + 1])
    assert not out[:first - int(0.025 * sr)].any() and not out[last + int(0.075 * sr):].any()
    assert info["gated_ms"] == pytest.approx(1500 - (last - first) / sr * 1000 - 72, abs=5)
    # No clicks: opening or closing takes about 20 ms.
    audible = np.abs(x[:, 0]) > 1e-5
    gain = out[audible, 0] / x[audible, 0]
    assert np.abs(np.diff(gain)).max() < 0.25 / (0.001 * sr)

    assert apply_gate(x[first:last], sr, -50.0, info) is not None and info["gated_ms"] == 0
    assert not apply_gate(x, sr, 0.0, info).any()


def test_rubberband_engine_probe_cached(monkeypatch):
    processing._rubberband_engine_args.cache_clear()
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="3.3.0\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert processing._rubberband_engine_args("/usr/bin/rubberband") == ("--fine",)
    assert processing._rubberband_engine_args("/usr/bin/rubberband") == ("--fine",)
    assert len(calls) == 1

    processing._rubberband_engine_args.cache_clear()

    def fake_run_v2(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="2.0.2\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_v2)
    assert processing._rubberband_engine_args("/opt/rb2/rubberband") == ()
    processing._rubberband_engine_args.cache_clear()


def test_estimate_offset_cents_rejects_extreme_midi():
    audio = sine(440.0, sr=44100, duration_s=0.5)
    assert estimate_offset_cents(audio, 44100, 0) is None
    assert estimate_offset_cents(audio, 44100, 128) is None


@pytest.mark.parametrize("sr, midi", [(8000, 90), (8000, 105), (44100, 108), (44100, 69)])
def test_estimate_offset_cents_is_accurate_for_high_notes(sr, midi):
    """Periods of only a few samples used to be read tens of cents off, or to crash."""
    pytest.importorskip("librosa")
    freq = 440 * 2 ** ((midi - 69 + 0.20) / 12)  # 20 cents sharp
    offset = estimate_offset_cents(sine(freq, sr=sr, duration_s=0.6), sr, midi)
    assert offset == pytest.approx(20, abs=3)
    # Too close to what the sample rate can hold, or above it: no reading, no error
    for too_high in (106, 108):
        assert estimate_offset_cents(sine(3700, sr=8000), 8000, too_high) is None


def test_pitch_correct_skips_wide_bend(monkeypatch):
    def should_not_run(*_args, **_kwargs):
        raise AssertionError("estimate_offset_cents should be skipped for bent note")

    monkeypatch.setattr(processing, "estimate_offset_cents", should_not_run)
    audio = sine(440.0)
    info: dict = {}
    s = Settings(pitch_correct=True, skip_bend_cents=60.0)
    out = pitch_correct(audio, 44100, 69, s, info, bend_range_cents=66.7)
    assert np.array_equal(out, audio)
    assert info["pitch_offset_cents"] is None
    assert info["pitch_shift_cents"] == 0.0


def test_pitch_correct_before_slicing_shifts_recording_once(tmp_path: Path, monkeypatch):
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), sine(261.63, duration_s=1.5), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (0.0, 0.4, 60, 0.9, []),
        (0.5, 0.9, 64, 0.9, []),
        (1.0, 1.4, 67, 0.9, [-3, 3]),  # bent: excluded from the tuning estimate
    ])
    offsets = {60: 20.0, 64: 30.0, 67: -45.0}
    monkeypatch.setattr(processing, "estimate_offset_cents", lambda _x, _sr, midi: offsets[midi])
    shifts = []

    def fake_shift(x, _sr, semitones, _log=print):
        shifts.append((x.shape[0], semitones))
        return x

    monkeypatch.setattr(processing, "rubberband_shift", fake_shift)
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=True,
                    pitch_correct_stage="before", skip_bend_cents=100.0)
    summary = process(wav_path, tmp_path / "out", s)
    assert shifts == [(66150, pytest.approx(-0.25))]
    assert summary["global_pitch_offset_cents"] == 25.0
    assert summary["global_pitch_shift_cents"] == -25.0

    # A dry run never processes audio
    s.dry_run = True
    assert process(wav_path, tmp_path / "out", s)["global_pitch_shift_cents"] is None
    assert len(shifts) == 1


@pytest.mark.skipif(not all(map(importlib.util.find_spec, ("basic_pitch", "librosa")))
                    or shutil.which("rubberband") is None,
                    reason="needs basic-pitch, librosa and the Rubber Band CLI")
def test_with_the_real_tools(tmp_path: Path, capsys):
    """Everything together, on a D major scale played 30 cents sharp."""
    scale = [50, 52, 54, 55, 57, 59, 61, 62]
    starts = [0.3 + 0.6 * i for i in range(len(scale))]
    clip = tmp_path / "scale.wav"
    sf.write(str(clip), plucks([(start, hz(pitch + 0.30))
                                for start, pitch in zip(starts, scale)], duration_s=5.5), 44100)

    assert main([str(clip), "-o", str(tmp_path / "out"), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    slices = {entry["midi_note"]: entry for entry in result["slices"]}
    assert set(scale) == set(slices) and result["estimated_key"] == "D major"
    assert not result["warnings"]
    for start, pitch in zip(starts, scale):
        assert slices[pitch]["start_time_s"] == pytest.approx(start, abs=0.05)
        assert slices[pitch]["pitch_offset_cents"] == pytest.approx(30, abs=5)
        audio, sr = sf.read(str(Path(result["output_dir"]) / slices[pitch]["filename"]),
                            dtype="float32", always_2d=True)
        assert abs(estimate_offset_cents(audio, sr, pitch)) < 5  # corrected
        assert measure_lufs(audio, sr) == pytest.approx(-18, abs=1)

    assert main([str(clip), "--json", "--dry-run", "--snap-edges", "--pre-roll-ms", "0"]) == 0
    slices = {entry["midi_note"]: entry
              for entry in json.loads(capsys.readouterr().out)["slices"]}
    assert [slices[pitch]["start_time_s"] for pitch in scale] == pytest.approx(starts, abs=0.002)


def test_notes_that_are_filled_in_are_moved_once(monkeypatch):
    moved, measured = [], []
    monkeypatch.setattr(processing, "rubberband_shift", lambda x, _sr, semitones, _log: (
        moved.append(semitones), x * 1.5)[1])
    monkeypatch.setattr(processing, "estimate_offset_cents", lambda _x, _sr, midi: (
        measured.append(midi), offset)[1])
    take = make_take(63, 0, sine(261.63, amp=0.9))
    take.shift = 3
    s = Settings(normalize_lufs=None, compress=False)
    for offset, expected in ((20.0, 2.8), (2.0, 3), (None, 3)):
        process_take(take, 44100, s)
        assert moved.pop() == pytest.approx(expected) and not moved
        assert take.processing["pitch_shift_cents"] == (-20 if offset == 20 else 0)
    assert measured == [60, 60, 60]  # at the pitch that it still has

    # It's moved without pitch correction too, and what that does to the peaks is dealt with.
    for s in (Settings(**RAW_SETTINGS), Settings(pitch_correct_stage="before")):
        out = process_take(take, 44100, s)
        assert moved.pop() == 3 and not moved
        assert np.abs(out).max() <= 10 ** (-1 / 20) + 1e-6
    assert len(measured) == 3
