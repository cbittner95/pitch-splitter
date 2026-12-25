import csv
import importlib.util
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import pitch_splitter as ps


def sine(freq_hz: float, sr: int = 44100, duration_s: float = 0.5,
         amp: float = 0.5, channels: int = 2) -> np.ndarray:
    t = np.arange(int(round(sr * duration_s)), dtype=np.float64) / sr
    wave = (amp * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)
    return np.repeat(wave[:, np.newaxis], channels, axis=1)


def make_take(pitch: int, start_frame: int, audio: np.ndarray,
              confidence: float = 0.8) -> ps.Take:
    return ps.Take(
        pitch=pitch,
        note_name=ps.midi_to_ableton_name(pitch),
        confidence=confidence,
        start_frame=start_frame,
        end_frame=start_frame + audio.shape[0],
        audio=audio,
        rms_db=ps.to_db(ps.rms_of(audio)),
        peak_db=ps.to_db(ps.peak_of(audio)),
    )


def test_midi_to_ableton_name():
    assert ps.midi_to_ableton_name(60) == "C3"
    assert ps.midi_to_ableton_name(61) == "C#3"
    assert ps.midi_to_ableton_name(69) == "A3"
    assert ps.midi_to_ableton_name(0) == "C-2"
    assert ps.midi_to_ableton_name(127) == "G8"


def test_unique_output_dir(tmp_path: Path):
    d1 = ps.unique_output_dir(tmp_path, "song")
    assert d1 == tmp_path / "song_slices"
    d1.mkdir()
    d2 = ps.unique_output_dir(tmp_path, "song")
    assert d2 == tmp_path / "song_slices_2"
    d2.mkdir()
    d3 = ps.unique_output_dir(tmp_path, "song")
    assert d3 == tmp_path / "song_slices_3"


def test_apply_fades_bounds_and_short_audio():
    audio = np.ones((100, 2), dtype=np.float32)
    faded = ps.apply_fades(audio, 10)
    assert faded.shape == audio.shape
    assert np.all(faded[0] == 0.0)
    assert np.all(faded[-1] == 0.0)
    assert np.all(faded[50] == 1.0)
    # Original array must not be mutated
    assert np.all(audio[0] == 1.0)

    # Very short audio clamps fade_len safely to n // 2
    tiny = np.ones((3, 1), dtype=np.float32)
    faded_tiny = ps.apply_fades(tiny, 100)
    assert faded_tiny.shape == tiny.shape
    assert faded_tiny[0, 0] == 0.0
    assert faded_tiny[-1, 0] == 0.0

    # Zero-length fade returns copy unchanged
    assert np.array_equal(ps.apply_fades(audio, 0), audio)


def test_rank_and_select_keeps_best_per_pitch_and_ties_by_time():
    quiet = make_take(60, 0, sine(261.63, amp=0.1), confidence=0.5)
    loud_late = make_take(60, 20000, sine(261.63, amp=0.8), confidence=0.9)
    loud_early = make_take(60, 5000, sine(261.63, amp=0.8), confidence=0.9)
    other = make_take(64, 0, sine(329.63, amp=0.5), confidence=0.7)

    kept = ps.rank_and_select([quiet, loud_late, loud_early, other], "score", 1)
    by_pitch = {t.pitch: t for t in kept}
    assert set(by_pitch) == {60, 64}
    assert by_pitch[60] is loud_early
    assert by_pitch[60].take_rank == 1
    assert by_pitch[60].takes_at_pitch == 3
    assert by_pitch[64].take_rank == 1
    assert by_pitch[64].takes_at_pitch == 1

    all_kept = ps.rank_and_select([quiet, loud_late, loud_early, other], "score", 0)
    assert len(all_kept) == 4


def test_measure_lufs_short_silent_and_non_finite():
    sr = 44100
    assert ps.measure_lufs(np.zeros((0, 2), dtype=np.float32), sr) == -math.inf
    assert ps.measure_lufs(np.zeros((1, 2), dtype=np.float32), sr) == -math.inf
    assert ps.measure_lufs(np.zeros((5000, 2), dtype=np.float32), sr) == -math.inf

    with_nan = sine(440.0, sr=sr, duration_s=0.2)
    with_nan[10, 0] = np.nan
    assert ps.measure_lufs(with_nan, sr) == -math.inf

    # Short slice (< 400 ms) still produces a finite loudness estimate
    short = sine(440.0, sr=sr, duration_s=0.18, amp=0.3)
    lufs = ps.measure_lufs(short, sr)
    assert math.isfinite(lufs)


def test_normalize_loudness_caps_positive_gain():
    sr = 44100
    very_quiet = sine(440.0, sr=sr, duration_s=0.5, amp=1e-3)  # ~ -60 dBFS
    info: dict = {}
    out = ps.normalize_loudness(very_quiet, sr, -18.0, info, max_gain_db=18.0)
    assert out.dtype == np.float32
    assert info["gain_db"] == 18.0
    assert info["lufs_before"] is not None
    assert info["lufs_before"] < -40.0


def test_normalize_loudness_silent_slice():
    sr = 44100
    silent = np.zeros((2000, 2), dtype=np.float32)
    info: dict = {}
    out = ps.normalize_loudness(silent, sr, -18.0, info)
    assert info["lufs_before"] is None
    assert info["gain_db"] == 0.0
    assert np.array_equal(out, silent)


def test_compress_and_peak_ceiling_preserve_float32():
    sr = 44100
    audio = sine(440.0, sr=sr, duration_s=0.5, amp=0.9)
    take = make_take(69, 0, audio)
    settings = ps.Settings(
        normalize_lufs=None, compress=True, pitch_correct=False, peak_ceiling_db=-3.0
    )
    out = ps.process_take(take, sr, settings)
    assert out.dtype == np.float32
    assert take.processing["comp_max_gr_db"] > 0.0
    assert take.processing["peak_limit_db"] < 0.0
    assert ps.peak_of(out) <= 10 ** (-3.0 / 20) + 1e-6


def test_drop_unavailable_steps_checks_librosa_and_rubberband(monkeypatch):
    def fake_find_spec(name: str):
        return None if name in ("pyloudnorm", "librosa") else importlib.util.find_spec(name)

    monkeypatch.setattr(ps.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(ps.shutil, "which", lambda _cmd: None)

    s = ps.Settings(normalize_lufs=-18.0, pitch_correct=True)
    warnings = ps.drop_unavailable_steps(s)
    assert s.normalize_lufs is None
    assert s.pitch_correct is False
    assert len(warnings) == 2
    assert "pyloudnorm" in warnings[0]
    assert "librosa" in warnings[1]
    assert "rubberband" in warnings[1].lower() or "Rubber Band" in warnings[1]

    s_explicit = ps.Settings(pitch_correct=True)
    with pytest.raises(ps.ToolMissing, match="librosa"):
        ps.drop_unavailable_steps(s_explicit, explicit={"pitch_correct"})


def test_rubberband_engine_probe_cached(monkeypatch):
    ps._rubberband_engine_args.cache_clear()
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="3.3.0\n", stderr="")

    monkeypatch.setattr(ps.subprocess, "run", fake_run)
    assert ps._rubberband_engine_args("/usr/bin/rubberband") == ("--fine",)
    assert ps._rubberband_engine_args("/usr/bin/rubberband") == ("--fine",)
    assert len(calls) == 1

    ps._rubberband_engine_args.cache_clear()

    def fake_run_v2(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="2.0.2\n", stderr="")

    monkeypatch.setattr(ps.subprocess, "run", fake_run_v2)
    assert ps._rubberband_engine_args("/opt/rb2/rubberband") == ()
    ps._rubberband_engine_args.cache_clear()


def test_estimate_offset_cents_rejects_extreme_midi():
    audio = sine(440.0, sr=44100, duration_s=0.5)
    assert ps.estimate_offset_cents(audio, 44100, 0) is None
    assert ps.estimate_offset_cents(audio, 44100, 128) is None


def test_key_zones_spread_and_root():
    assert ps.key_zones([60, 61], "spread") == {60: (48, 60), 61: (61, 73)}
    assert ps.key_zones([60, 64, 67], "root") == {60: (60, 60), 64: (64, 64), 67: (67, 67)}
    assert ps.key_zones([2, 125], "spread") == {2: (0, 63), 125: (64, 127)}


def test_write_sampler_files_and_metadata_csv(tmp_path: Path):
    sr = 44100
    t1 = make_take(60, 0, sine(261.63))
    t1.take_rank = 1
    t1.takes_at_pitch = 2
    t1.score = 1.0
    t1.filename = "060_C3_001.wav"
    t2 = make_take(60, 22050, sine(261.63, amp=0.3))
    t2.take_rank = 2
    t2.takes_at_pitch = 2
    t2.score = 0.6
    t2.filename = "060_C3_002.wav"

    sfz_path, map_path = tmp_path / "demo.sfz", tmp_path / "sampler_map.json"
    ps.write_sfz(sfz_path, [t2, t1], "spread")
    ps.write_sampler_map(map_path, [t2, t1], sr, "spread", "demo.wav")
    # Plain form: one opcode per line, CRLF, no comments/<control>/default_path
    assert sfz_path.read_bytes().decode("ascii").split("\r\n") == [
        "<group>", "lokey=48", "hikey=72", "pitch_keycenter=60", "ampeg_release=0.05",
        "seq_length=2",
        "<region>", "sample=060_C3_001.wav", "seq_position=1",
        "<region>", "sample=060_C3_002.wav", "seq_position=2",
        "",
    ]

    data = json.loads(map_path.read_text(encoding="utf-8"))
    assert data["version"] == ps.__version__
    assert data["schema_version"] == ps.SCHEMA_VERSION
    assert data["zones"][0]["round_robin"][0]["sample"] == "060_C3_001.wav"

    csv_path = tmp_path / "metadata.csv"
    ps.write_metadata_csv(csv_path, [{
        "filename": t1.filename, "midi_note": 60, "note_name": "C3",
        "start_time_s": 0.0, "end_time_s": 0.5, "duration_s": 0.5,
        "confidence": 0.8, "take_rank": 1, "takes_at_pitch": 2,
        "score": 1.0, "rms_db": -9.03, "peak_db": -6.02,
    }])
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ps.CSV_COLUMNS
    assert rows[1][0] == "060_C3_001.wav"


def test_json_error_on_exit_code_2(capsys, tmp_path: Path):
    with pytest.raises(SystemExit) as exc:
        ps.main([str(tmp_path / "missing.wav"), "--json"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert "not found" in payload["error"]

    with pytest.raises(SystemExit) as exc2:
        ps.main([str(tmp_path / "x.wav"), "--min-duration", "not-a-number", "--json"])
    assert exc2.value.code == 2
    captured2 = capsys.readouterr()
    payload2 = json.loads(captured2.out)
    assert "invalid float" in payload2["error"]


def test_settings_from_args_validation_and_warnings(tmp_path: Path):
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"")

    for bad_args in (
        [str(dummy), "--min-confidence", "1.5"],
        [str(dummy), "--min-confidence", "-0.1"],
        [str(dummy), "--normalize-lufs", "nan"],
        [str(dummy), "--max-gain-db", "-1"],
        [str(dummy), "--no-normalize", "--normalize-lufs", "-18"],
    ):
        parser = ps.build_parser()
        args = parser.parse_args(bad_args)
        with pytest.raises(SystemExit) as exc:
            ps.settings_from_args(args, parser)
        assert exc.value.code == 2

    parser = ps.build_parser()
    args = parser.parse_args([
        str(dummy), "--raw", "--peak-ceiling-db", "-3", "--comp-ratio", "4",
        "--max-gain-db", "12", "--pitch-tolerance-cents", "10",
    ])
    settings, warnings = ps.settings_from_args(args, parser)
    assert settings.any_processing is False
    assert settings.takes_per_pitch == 0
    assert any("--max-gain-db ignored" in w for w in warnings)
    assert any("compressor options ignored" in w for w in warnings)
    assert any("pitch-correction options ignored" in w for w in warnings)
    assert any("peak-ceiling options ignored" in w for w in warnings)


def test_end_to_end_process_with_mocked_detection(tmp_path: Path, monkeypatch):
    sr = 44100
    wav_path = tmp_path / "clip.wav"
    mix = np.concatenate([
        sine(261.63, sr=sr, duration_s=0.4, amp=0.5),
        sine(329.63, sr=sr, duration_s=0.4, amp=0.4),
    ], axis=0)
    sf.write(str(wav_path), mix, sr, subtype="PCM_24")

    # Include one out-of-range MIDI event to verify it is skipped with a warning
    monkeypatch.setattr(
        ps, "detect_notes",
        lambda *_: [
            (0.0, 0.35, 60, 0.9, []),
            (0.4, 0.75, 64, 0.8, []),
            (0.1, 0.3, 130, 0.9, []),
        ],
    )
    settings = ps.Settings(normalize_lufs=-18.0, compress=True, pitch_correct=False)
    summary = ps.process(wav_path, tmp_path / "out", settings)

    assert summary["version"] == ps.__version__
    assert summary["schema_version"] == ps.SCHEMA_VERSION
    assert summary["notes_detected"] == 3
    assert summary["notes_passed_filters"] == 2
    assert summary["notes_kept"] == 2
    assert any("outside MIDI range" in w for w in summary["warnings"])
    out_dir = Path(summary["output_dir"])
    assert (out_dir / "060_C3_001.wav").is_file()
    assert (out_dir / "064_E3_002.wav").is_file()
    assert (out_dir / "metadata.csv").is_file()
    assert (out_dir / "clip.sfz").is_file()
    assert (out_dir / "sampler_map.json").is_file()


def test_end_to_end_zero_notes_kept_warns(tmp_path: Path, monkeypatch):
    sr = 44100
    wav_path = tmp_path / "empty.wav"
    sf.write(str(wav_path), np.zeros((sr // 2, 1), dtype=np.float32), sr)
    monkeypatch.setattr(ps, "detect_notes", lambda *_: [])

    settings = ps.Settings(normalize_lufs=None, compress=False, pitch_correct=False)
    summary = ps.process(wav_path, tmp_path / "out", settings)
    assert summary["notes_kept"] == 0
    assert any("No notes passed" in w for w in summary["warnings"])


def test_run_cli_keyboard_interrupt_json(tmp_path: Path, monkeypatch, capsys):
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), np.zeros((1000, 1), dtype=np.float32), 44100)

    def raise_interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(ps, "process", raise_interrupt)
    code = ps.main([str(wav_path), "--raw", "--json"])
    assert code == 130
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "Interrupted"


def test_parse_note_name():
    assert ps.parse_note_name("60") == 60
    assert ps.parse_note_name("C3") == 60
    assert ps.parse_note_name("c#3") == 61
    assert ps.parse_note_name("Db3") == 61
    assert ps.parse_note_name("Bb4") == 82
    assert ps.parse_note_name("C-2") == 0
    assert ps.parse_note_name("G8") == 127
    for bad in ("H3", "128", "-1", "C9", "nope"):
        with pytest.raises(ValueError):
            ps.parse_note_name(bad)


def test_apply_fades_separate_in_out_and_cosine():
    audio = np.ones((100, 1), dtype=np.float32)
    faded = ps.apply_fades(audio, fade_in_len=10, fade_out_len=20, curve="cosine")
    assert faded[0, 0] == 0.0
    assert faded[-1, 0] == 0.0
    assert np.all(faded[10:80] == 1.0)
    # Cosine midpoint should be close to 0.5 and strictly smoother than linear at edges
    assert math.isclose(float(faded[1, 0]), 0.5 * (1 - math.cos(math.pi * (1 / 9))), rel_tol=1e-5)
    assert float(faded[1, 0]) < 1 / 9


def test_compute_overlap_ratios_uses_union_of_others():
    events = [
        (0.0, 1.0, 60, 0.9, None),
        (0.2, 0.7, 64, 0.8, None),
        (0.4, 0.8, 67, 0.8, None),  # overlaps 0.2..0.7 -> union is 0.2..0.8 (0.6 s)
        (2.0, 2.5, 62, 0.9, None),  # completely isolated
    ]
    ratios = ps.compute_overlap_ratios(events)
    assert math.isclose(ratios[0], 0.6, abs_tol=1e-6)
    assert math.isclose(ratios[1], 1.0, abs_tol=1e-6)
    assert math.isclose(ratios[2], 1.0, abs_tol=1e-6)
    assert ratios[3] == 0.0


def test_compute_overlap_ratios_matches_comparing_every_pair():
    def by_every_pair(events):
        ratios = []
        for i, (s1, e1, *_) in enumerate(events):
            spans = sorted((max(s1, s2), min(e1, e2)) for j, (s2, e2, *_) in enumerate(events)
                           if j != i and min(e1, e2) > max(s1, s2))
            covered, end = 0.0, s1
            merged = []
            for lo, hi in spans:
                if merged and lo <= end:
                    end = max(end, hi)
                    merged[-1][1] = end
                else:
                    merged.append([lo, hi])
                    end = hi
            for lo, hi in merged:
                covered += hi - lo
            ratios.append(min(1.0, covered / (e1 - s1)) if e1 > s1 else 0.0)
        return ratios

    rng = np.random.default_rng(1)
    for count in (0, 1, 2, 60):
        for grid in (0.0, 0.1):  # rounding to a grid gives equal starts, ends and lengths
            start = rng.uniform(0, 10, count)
            end = start + rng.choice([0.0, 0.2, 0.7, 6.0], count)
            if grid:
                start, end = np.round(start / grid) * grid, np.round(end / grid) * grid
            events = [(float(a), float(b), 60, 0.5, None) for a, b in zip(start, end)]
            assert ps.compute_overlap_ratios(events) == by_every_pair(events)


def test_merge_close_same_pitch():
    events = [
        (0.0, 0.3, 60, 0.7, 33.3),
        (0.32, 0.6, 60, 0.9, 66.7),  # gap = 20 ms
        (0.1, 0.5, 64, 0.8, None),   # different pitch
        (0.9, 1.2, 60, 0.6, None),   # gap = 300 ms
    ]
    merged = ps.merge_close_same_pitch(events, merge_gap_ms=30.0)
    assert len(merged) == 3
    c3_first = [e for e in merged if e[2] == 60][0]
    assert math.isclose(c3_first[0], 0.0)
    assert math.isclose(c3_first[1], 0.6)
    assert math.isclose(c3_first[3], 0.9)
    assert math.isclose(c3_first[4], 66.7)


def test_bend_range_cents_of():
    assert ps.bend_range_cents_of(None) is None
    assert ps.bend_range_cents_of([]) is None
    assert math.isclose(ps.bend_range_cents_of([-1, 0, 2]), 100.0, abs_tol=1e-6)


def test_rank_and_select_prefers_isolated_take():
    clean = make_take(60, 0, sine(261.63, amp=0.5), confidence=0.8)
    clean.overlap_ratio = 0.0
    buried = make_take(60, 20000, sine(261.63, amp=0.55), confidence=0.85)
    buried.overlap_ratio = 0.9

    kept = ps.rank_and_select([buried, clean], "score", 1)
    assert kept[0] is clean
    kept_iso = ps.rank_and_select([buried, clean], "isolation", 1)
    assert kept_iso[0] is clean
    assert math.isclose(kept_iso[0].score, 1.0)


def test_pitch_correct_skips_wide_bend(monkeypatch):
    def should_not_run(*_args, **_kwargs):
        raise AssertionError("estimate_offset_cents should be skipped for bent note")

    monkeypatch.setattr(ps, "estimate_offset_cents", should_not_run)
    audio = sine(440.0)
    info: dict = {}
    s = ps.Settings(pitch_correct=True, skip_bend_cents=60.0)
    out = ps.pitch_correct(audio, 44100, 69, s, info, bend_range_cents=66.7)
    assert np.array_equal(out, audio)
    assert info["pitch_offset_cents"] is None
    assert info["pitch_shift_cents"] == 0.0


def test_true_peak_and_lufs_after_reported():
    sr = 44100
    # Construct a near-Nyquist signal whose inter-sample peak exceeds sample peak
    t = np.arange(sr // 2) / sr
    wave = (0.9 * np.sin(2 * np.pi * (sr * 0.25) * t + np.pi / 4)).astype(np.float32)
    audio = np.repeat(wave[:, np.newaxis], 2, axis=1)
    assert ps.true_peak_of(audio) >= ps.peak_of(audio)

    take = make_take(69, 0, sine(440.0, sr=sr, duration_s=0.5, amp=0.8))
    s = ps.Settings(
        normalize_lufs=-18.0, compress=True, pitch_correct=False,
        peak_ceiling_db=-3.0, true_peak=True,
    )
    out = ps.process_take(take, sr, s)
    assert out.dtype == np.float32
    assert math.isfinite(take.processing["lufs_after"])


def test_velocity_layer_export_and_ampeg_release(tmp_path: Path):
    sr = 44100
    soft = make_take(60, 0, sine(261.63, amp=0.2), confidence=0.9)
    soft.take_rank = 1
    soft.filename = "060_C3_001.wav"
    mid = make_take(60, 22050, sine(261.63, amp=0.5), confidence=0.8)
    mid.take_rank = 2
    mid.filename = "060_C3_002.wav"
    loud = make_take(60, 44100, sine(261.63, amp=0.9), confidence=0.7)
    loud.take_rank = 3
    loud.filename = "060_C3_003.wav"

    sfz_path, map_path = tmp_path / "vel.sfz", tmp_path / "sampler_map.json"
    takes = [loud, soft, mid]
    ps.write_sfz(sfz_path, takes, "root", export_mode="velocity", ampeg_release_s=0.25)
    ps.write_sampler_map(map_path, takes, sr, "root", "vel.wav",
                         export_mode="velocity", ampeg_release_s=0.25)
    sfz = sfz_path.read_text(encoding="utf-8")  # universal newlines: CRLF -> LF
    assert "ampeg_release=0.25" in sfz
    assert "seq_length=" not in sfz
    assert "sample=060_C3_001.wav\nlovel=1\nhivel=42" in sfz
    assert "sample=060_C3_002.wav\nlovel=43\nhivel=84" in sfz
    assert "sample=060_C3_003.wav\nlovel=85\nhivel=127" in sfz

    data = json.loads(map_path.read_text(encoding="utf-8"))
    assert data["export_mode"] == "velocity"
    assert data["ampeg_release_s"] == 0.25
    assert data["zones"][0]["velocity_layer_count"] == 3


def test_dry_run_and_note_overlap_filters(tmp_path: Path, monkeypatch):
    sr = 44100
    wav_path = tmp_path / "poly.wav"
    sf.write(str(wav_path), sine(261.63, sr=sr, duration_s=1.0, amp=0.5), sr)

    monkeypatch.setattr(
        ps, "detect_notes",
        lambda *_: [
            (0.0, 0.4, 48, 0.9, []),       # C2 - below min_note C3
            (0.0, 0.4, 60, 0.9, [-1, 1]),  # C3 - overlaps C2 -> 1.0
            (0.5, 0.9, 64, 0.9, [0, 0]),   # E3 - isolated -> 0.0
        ],
    )
    out_parent = tmp_path / "out"
    s = ps.Settings(
        min_note=60, max_note=72, max_overlap=0.5, dry_run=True,
        normalize_lufs=-18.0, pitch_correct=True,
    )
    summary = ps.process(wav_path, out_parent, s)
    assert summary["dry_run"] is True
    assert summary["output_dir"] is None
    assert not out_parent.exists()
    assert summary["notes_kept"] == 1
    assert summary["slices"][0]["midi_note"] == 64
    assert summary["slices"][0]["overlap_ratio"] == 0.0


def test_settings_from_args_priority_2_flags(tmp_path: Path):
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"")

    parser = ps.build_parser()
    args = parser.parse_args([
        str(dummy), "--min-note", "C2", "--max-note", "C5",
        "--max-overlap", "0.4", "--merge-gap-ms", "25",
        "--fade-in-ms", "1.5", "--fade-out-ms", "12", "--fade-curve", "linear",
        "--export-mode", "velocity", "--ampeg-release", "0.2", "--dry-run",
    ])
    s, _warnings = ps.settings_from_args(args, parser)
    assert s.min_note == 48
    assert s.max_note == 84
    assert s.max_overlap == 0.4
    assert s.merge_gap_ms == 25.0
    assert s.fade_in_ms == 1.5
    assert s.fade_out_ms == 12.0
    assert s.fade_curve == "linear"
    assert s.export_mode == "velocity"
    assert s.ampeg_release_s == 0.2
    assert s.dry_run is True

    # --raw keeps original 5 ms linear fades
    raw_args = parser.parse_args([str(dummy), "--raw"])
    raw_s, _ = ps.settings_from_args(raw_args, parser)
    assert raw_s.fade_in_ms == ps.FADE_MS
    assert raw_s.fade_out_ms == ps.FADE_MS
    assert raw_s.fade_curve == "linear"

    # --min-note > --max-note rejected
    bad_args = parser.parse_args([str(dummy), "--min-note", "C5", "--max-note", "C2"])
    with pytest.raises(SystemExit) as exc:
        ps.settings_from_args(bad_args, parser)
    assert exc.value.code == 2


def test_note_naming_applies_to_names_and_filters(tmp_path: Path):
    assert ps.midi_to_note_name(60, "ableton") == "C3"
    assert ps.midi_to_note_name(60, "standard") == "C4"
    assert ps.parse_note_name("C4", "standard") == 60
    assert ps.parse_note_name("C-1", "standard") == 0

    parser = ps.build_parser()
    args = parser.parse_args(["x.wav", "--raw", "--note-naming", "standard", "--min-note", "C4"])
    s, _ = ps.settings_from_args(args, parser)
    assert s.min_note == 60


def test_best_only_and_stage_flags():
    parser = ps.build_parser()
    s, _ = ps.settings_from_args(parser.parse_args(["x.wav", "--raw", "--best-only"]), parser)
    assert s.takes_per_pitch == 1

    args = parser.parse_args(["x.wav", "--raw", "--pitch-correct-stage", "before"])
    s, warnings = ps.settings_from_args(args, parser)
    assert s.pitch_correct_stage == "before"
    assert any("pitch-correction options ignored" in w for w in warnings)

    args = parser.parse_args(["x.wav", "--best-only", "--takes-per-pitch", "3"])
    with pytest.raises(SystemExit) as exc:
        ps.settings_from_args(args, parser)
    assert exc.value.code == 2


def test_export_toggles_naming_and_log_callback(tmp_path: Path, monkeypatch, capsys):
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), sine(261.63), 44100)
    monkeypatch.setattr(
        ps, "detect_notes", lambda *_: [(0.0, 0.4, 60, 0.9, []), (0.0, 0.4, 130, 0.9, [])])
    s = ps.Settings(
        normalize_lufs=None, compress=False, pitch_correct=False, note_naming="standard",
        write_metadata=False, write_sampler_map=False, write_sfz=False,
    )
    messages: list[str] = []
    summary = ps.process(wav_path, tmp_path / "out", s, log=messages.append)
    assert [p.name for p in Path(summary["output_dir"]).iterdir()] == ["060_C4_001.wav"]
    assert summary["metadata_csv"] is summary["sfz"] is summary["sampler_map"] is None
    assert any("Pitches:" in m and "C4" in m for m in messages)
    assert any("Warning: Skipped 1" in m for m in messages)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_pitch_correct_before_slicing_shifts_recording_once(tmp_path: Path, monkeypatch):
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), sine(261.63, duration_s=1.5), 44100)
    monkeypatch.setattr(ps, "detect_notes", lambda *_: [
        (0.0, 0.4, 60, 0.9, []),
        (0.5, 0.9, 64, 0.9, []),
        (1.0, 1.4, 67, 0.9, [-3, 3]),  # bent: excluded from the tuning estimate
    ])
    offsets = {60: 20.0, 64: 30.0, 67: -45.0}
    monkeypatch.setattr(ps, "estimate_offset_cents", lambda _x, _sr, midi: offsets[midi])
    shifts = []

    def fake_shift(x, _sr, semitones, _log=print):
        shifts.append((x.shape[0], semitones))
        return x

    monkeypatch.setattr(ps, "rubberband_shift", fake_shift)
    s = ps.Settings(normalize_lufs=None, compress=False, pitch_correct=True,
                    pitch_correct_stage="before", skip_bend_cents=100.0)
    summary = ps.process(wav_path, tmp_path / "out", s)
    assert shifts == [(66150, pytest.approx(-0.25))]
    assert summary["global_pitch_offset_cents"] == 25.0
    assert summary["global_pitch_shift_cents"] == -25.0

    # A dry run never processes audio
    s.dry_run = True
    assert ps.process(wav_path, tmp_path / "out", s)["global_pitch_shift_cents"] is None
    assert len(shifts) == 1


def test_collect_inputs(tmp_path: Path):
    for name in ("b.wav", "a.MP3", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    names = [p.name for p in ps.collect_inputs(str(tmp_path))]
    assert names == ["a.MP3", "b.wav"]
    pair = f"{tmp_path / 'b.wav'}; {tmp_path / 'a.MP3'}"
    assert [p.name for p in ps.collect_inputs(pair)] == ["b.wav", "a.MP3"]
    assert ps.collect_inputs(" ; ") == []
    with pytest.raises(FileNotFoundError):
        ps.collect_inputs(str(tmp_path / "missing.wav"))


def pump(gui, until):
    """Run the window's event loop until the condition holds."""
    deadline = time.monotonic() + 30
    while not until():
        assert time.monotonic() < deadline, "timed out"
        gui.root.update()
        time.sleep(0.005)


def tk_root():
    tk = pytest.importorskip("tkinter")
    try:
        return tk.Tk()
    except tk.TclError:
        if os.environ.get("CI"):  # CI has a virtual display, so this is a fault there
            raise
        pytest.skip("no display")


def test_gui_form_and_batch_run(tmp_path: Path, monkeypatch):
    root = tk_root()
    try:
        for name in ("one.wav", "two.wav"):
            sf.write(str(tmp_path / name), sine(261.63), 44100)
        monkeypatch.setattr(ps, "detect_notes", lambda *_: [(0.0, 0.4, 60, 0.9, [])])
        gui = ps.PitchSplitterGUI(root, tmp_path)
        gui.v_norm.set(False)
        gui.v_pitch.set(False)
        gui.v_ableton.set(False)
        gui.v_min_dur.set("nan")
        with pytest.raises(ValueError, match="finite"):
            gui.settings_from_form()
        gui.v_min_dur.set("100")
        assert gui.settings_from_form().min_duration_s == 0.1

        gui.run()
        pump(gui, until=lambda: not gui.running)
        assert len(gui.outputs) == 2
        for stem in ("one", "two"):
            assert (tmp_path / f"{stem}_slices" / "060_C4_001.wav").is_file()
        assert "2 folder(s) written" in gui.v_status.get()
    finally:
        root.destroy()


# Every field differs from its default, with values that %g or ms/s conversion would lose.
CUSTOM = ps.Settings(
    onset_threshold=0.45, frame_threshold=0.123456, min_duration_s=0.1234567891,
    min_confidence=0.123456789, audible_only=False, one_per_chord=True,
    min_note=0, max_note=66, max_overlap=0.25,
    merge_gap_ms=0.0, snap_edges=True, pre_roll_ms=12345.678, tail_ms=0.0,
    fade_in_ms=1.5, fade_out_ms=33.0, fade_curve="linear", takes_per_pitch=3,
    rank_by="isolation", gate_threshold_db=-55.5, normalize_lufs=-23.5, max_gain_db=None,
    compress=False, comp_threshold_db=-20.25, comp_ratio=4.0, comp_attack_ms=3.0,
    comp_release_ms=250.0, comp_makeup_db=-1.5, pitch_correct=False, pitch_tolerance_cents=7.0,
    skip_bend_cents=66.7, peak_ceiling_db=-0.3, true_peak=True, zone_mode="root",
    export_mode="velocity", ampeg_release_s=0.4, pitch_correct_stage="before",
    note_naming="standard", write_metadata=False, write_sampler_map=False, write_sfz=False,
)


def test_settings_from_dict():
    d = ps.Settings()
    for f in fields(ps.Settings):
        if f.name != "dry_run":
            assert getattr(CUSTOM, f.name) != getattr(d, f.name), f.name
    for s in (d, CUSTOM):
        assert ps.settings_from_dict(json.loads(json.dumps(asdict(s)))) == s
    assert ps.settings_from_dict({"nope": 1, "dry_run": True, "comp_ratio": 3}) == replace(
        d, comp_ratio=3.0)
    assert ps.settings_from_dict({"min_note": "C4", "note_naming": "standard"}).min_note == 60


@pytest.mark.parametrize("data, message", [
    ([], "JSON object"),
    ({"compress": "false"}, "true or false"),
    ({"comp_ratio": True}, "must be a number"),
    ({"comp_ratio": None}, "must be a number"),
    ({"tail_ms": float("nan")}, "finite"),
    ({"tail_ms": 10 ** 400}, "finite"),
    ({"takes_per_pitch": 1.5}, "whole number"),
    ({"rank_by": "loudest"}, "one of"),
    ({"rank_by": ["score"]}, "one of"),
    ({"min_note": 61, "max_note": 60}, "Min note must be <= Max note"),
])
def test_settings_from_dict_rejects_bad_values(data, message):
    with pytest.raises(ValueError, match=message):
        ps.settings_from_dict(data)


@pytest.fixture
def make_gui(monkeypatch):
    """Factory for a GUI with the given optional tools missing (all others found)."""
    root = tk_root()

    def make(*missing):
        monkeypatch.setattr(ps.importlib.util, "find_spec",
                            lambda name: None if name in missing else object())
        monkeypatch.setattr(ps.shutil, "which",
                            lambda name: None if name in missing else f"/bin/{name}")
        gui = ps.PitchSplitterGUI(root)
        gui.errors = []
        monkeypatch.setattr(gui.messagebox, "showerror",
                            lambda _title, message, **_kw: gui.errors.append(message))
        return gui

    yield make
    root.destroy()


def choose(monkeypatch, gui, path: Path):
    for name in ("askopenfilename", "asksaveasfilename"):
        monkeypatch.setattr(gui.filedialog, name, lambda **_kw: str(path))


@pytest.mark.parametrize("settings", [
    ps.Settings(),
    CUSTOM,
    replace(CUSTOM, normalize_lufs=None, max_gain_db=12.0, compress=True, pitch_correct=True),
    replace(ps.Settings(), min_duration_s=0.0, min_note=127, comp_makeup_db=0.0,
            skip_bend_cents=0.0, takes_per_pitch=0),
])
def test_gui_preset_round_trip(make_gui, monkeypatch, tmp_path: Path, settings):
    gui = make_gui()
    assert gui.settings_from_form() == ps.Settings()
    preset = tmp_path / "preset.json"
    choose(monkeypatch, gui, preset)
    gui._fill_form(settings)
    assert gui.settings_from_form() == settings
    gui.save_preset()
    assert json.loads(preset.read_text("utf-8")) == asdict(settings)
    gui.reset_defaults()
    assert gui.settings_from_form() == ps.Settings()
    gui.load_preset()
    assert gui.settings_from_form() == settings
    assert not gui.errors


def test_gui_preset_with_missing_tools(make_gui, monkeypatch, tmp_path: Path):
    gui = make_gui("rubberband", "pyloudnorm", "scipy")
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"pitch_correct": True, "normalize_lufs": -20,
                                  "true_peak": True, "tail_ms": 9, "future": 1}))
    choose(monkeypatch, gui, preset)
    gui.load_preset()
    s = gui.settings_from_form()
    assert (s.pitch_correct, s.normalize_lufs, s.true_peak, s.tail_ms) == (False, None, False, 9)
    assert gui.true_peak_check.instate(["disabled"])
    assert all(w.instate(["disabled"]) for w in gui.norm_widgets + gui.pitch_widgets)
    log = [item[1] for item in gui.queue.queue]
    assert sum("skipped" in line for line in log) == 3

    # A bad preset reports an error and leaves the form alone.
    for text in ("{oops", "[]", '{"tail_ms": 1, "comp_ratio": 0}'):
        preset.write_text(text)
        gui.load_preset()
        assert "preset.json" in gui.errors.pop()
        assert gui.settings_from_form() == s


def test_gui_toggles_disable_children(make_gui):
    gui = make_gui()
    for toggle, widgets in ((gui.v_norm, gui.norm_widgets), (gui.v_comp, gui.comp_widgets),
                            (gui.v_pitch, gui.pitch_widgets)):
        for on in (False, True):
            toggle.set(on)
            assert all(w.instate(["!disabled" if on else "disabled"]) for w in widgets)


@pytest.mark.parametrize("var, text, message", [
    ("v_min_dur", "-1", "Min duration must be >= 0"),
    ("v_min_dur", "", "Min duration must be a number"),
    ("v_min_conf", "1.1", "Min confidence must be between 0 and 1"),
    ("v_max_overlap", "2", "Max overlap must be between 0 and 1"),
    ("v_merge_gap", "-1", "Merge gap must be >= 0"),
    ("v_fade_in", "inf", "Fade in must be a finite number"),
    ("v_takes", "1.5", "Takes per pitch must be a whole number"),
    ("v_min_note", "H2", "Min note: invalid note"),
    ("v_min_note", "C5", "Min note must be <= Max note"),
    ("v_gate", "3", "Noise gate must be <= 0"),
    ("v_lufs", "1", "Target LUFS must be <= 0"),
    ("v_lufs", "", "Target LUFS must be a number"),
    ("v_max_gain", "-1", "Max gain must be >= 0"),
    ("v_ratio", "0.5", "Compressor ratio must be >= 1"),
    ("v_makeup", "x", "Compressor makeup gain must be a number"),
    ("v_skip_bend", "-1", "Skip bends must be >= 0"),
    ("v_ceiling", "0.1", "Peak ceiling must be <= 0"),
    ("v_ampeg", "-1", "Release time must be >= 0"),
])
def test_gui_validation(make_gui, tmp_path: Path, var, text, message):
    gui = make_gui()
    sf.write(str(tmp_path / "in.wav"), sine(261.63), 44100)
    gui.v_inputs.set(str(tmp_path))
    gui.v_max_note.set("C4")
    getattr(gui, var).set(text)
    gui.run()
    assert not gui.running
    assert len(gui.errors) == 1 and gui.errors[0].startswith(message)


def test_gui_error_in_switched_off_step_names_the_step(make_gui):
    gui = make_gui()
    gui.v_ratio.set("0")
    gui.v_comp.set(False)
    with pytest.raises(ValueError, match="switch on Compression"):
        gui.settings_from_form()


@pytest.mark.parametrize("sr, midi", [(8000, 90), (8000, 105), (44100, 108), (44100, 69)])
def test_estimate_offset_cents_is_accurate_for_high_notes(sr, midi):
    """Periods of only a few samples used to be read tens of cents off, or to crash."""
    pytest.importorskip("librosa")
    freq = 440 * 2 ** ((midi - 69 + 0.20) / 12)  # 20 cents sharp
    offset = ps.estimate_offset_cents(sine(freq, sr=sr, duration_s=0.6), sr, midi)
    assert offset == pytest.approx(20, abs=3)
    # Too close to what the sample rate can hold, or above it: no reading, no error
    for too_high in (106, 108):
        assert ps.estimate_offset_cents(sine(3700, sr=8000), 8000, too_high) is None


@pytest.mark.parametrize("error", [RuntimeError("rubberband failed"), KeyboardInterrupt()])
def test_failed_run_leaves_no_partial_folder(tmp_path: Path, monkeypatch, error):
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), sine(261.63, duration_s=1.0), 44100)
    monkeypatch.setattr(ps, "detect_notes", lambda *_: [
        (0.0, 0.3, 60, 0.9, []), (0.4, 0.8, 64, 0.9, [])])
    out_dir = tmp_path / "out" / "clip_slices"
    process_take = ps.process_take

    def fail_on_second(take, *args, **kwargs):
        if take.pitch == 64:
            assert (out_dir / "060_C3_001.wav").is_file()
            if user_file:
                (out_dir / "notes.txt").write_text("mine")
            raise error
        return process_take(take, *args, **kwargs)

    monkeypatch.setattr(ps, "process_take", fail_on_second)
    s = ps.Settings(normalize_lufs=None, compress=False, pitch_correct=False)
    for user_file in (False, True):  # a file this run didn't write is never removed
        with pytest.raises(type(error)):
            ps.process(wav_path, tmp_path / "out", s)
        left = [p.name for p in out_dir.iterdir()] if out_dir.exists() else None
        assert left == (["notes.txt"] if user_file else None)


@pytest.mark.parametrize("mode, limit", [("round-robin", 100), ("velocity", 127)])
def test_more_takes_than_a_sampler_can_map(tmp_path: Path, monkeypatch, mode, limit):
    wav_path = tmp_path / "riff.wav"
    sf.write(str(wav_path), sine(261.63, duration_s=2.0, channels=1), 44100)
    monkeypatch.setattr(ps, "detect_notes", lambda *_: [
        (i * 0.01, i * 0.01 + 0.2, 60, 0.9, []) for i in range(130)])
    s = ps.Settings(normalize_lufs=None, compress=False, pitch_correct=False,
                    takes_per_pitch=0, export_mode=mode, audible_only=False)
    summary = ps.process(wav_path, tmp_path / "out", s)
    assert any("C3 (130)" in w and f"best {limit}" in w for w in summary["warnings"])
    assert summary["notes_kept"] == len(list(Path(summary["output_dir"]).glob("*.wav"))) == 130
    sfz = Path(summary["sfz"]).read_text()
    assert sfz.count("<region>") == limit
    if mode == "round-robin":
        assert "seq_length=100" in sfz and "seq_position=101" not in sfz
    else:  # each velocity plays exactly one layer
        bounds = [int(line.split("=")[1]) for line in sfz.split() if "vel=" in line]
        assert bounds == [v for v in range(1, 128) for _ in range(2)]


def test_collect_inputs_skips_hidden_files(tmp_path: Path):
    for name in ("song.wav", "._song.wav"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in ps.collect_inputs(str(tmp_path))] == ["song.wav"]


def test_gui_opens_output_without_a_common_folder(make_gui, monkeypatch):
    gui = make_gui()
    opened = []
    monkeypatch.setattr(ps, "open_folder", opened.append)
    for outputs in (["/a/x/one", "/a/x/two"], ["relative/one", "/absolute/two"]):
        gui.outputs = outputs
        gui.open_output()
    assert opened == ["/a/x", "relative/one"]


def cli_settings(*argv, module=ps):
    parser = module.build_parser()
    return module.settings_from_args(parser.parse_args(["x.wav", *map(str, argv)]), parser)


def test_preset_flag_order_and_warnings(tmp_path: Path, capsys):
    preset = tmp_path / "preset.json"
    # A dry run skips the checks for installed tools, so nothing is switched off.
    assert cli_settings("--dry-run") == (ps.Settings(dry_run=True), [])
    preset.write_text(json.dumps(asdict(CUSTOM)))
    assert cli_settings("--dry-run", "--preset", preset) == (replace(CUSTOM, dry_run=True), [])

    # defaults < preset < --raw < flags
    s, _ = cli_settings("--dry-run", "--preset", preset, "--raw", "--tail-ms", "7",
                        "--compress", "--no-true-peak", "--sfz", "--max-note", "C4")
    assert s == replace(CUSTOM, dry_run=True, **{
        **ps.RAW_SETTINGS, "tail_ms": 7.0, "compress": True, "true_peak": False,
        "write_sfz": True, "max_note": 60})  # C4 in the preset's standard naming

    # A saved --json result works too; settings it doesn't know are reported.
    preset.write_text(json.dumps({"version": "9", "settings": {"tail_ms": 3, "tail_sm": 4}}))
    s, warnings = cli_settings("--dry-run", "--preset", preset)
    assert s == ps.Settings(tail_ms=3.0, dry_run=True)
    assert warnings == ["unknown setting(s) in preset.json ignored: tail_sm"]

    for text, message in (("{oops", "couldn't load preset"), ('{"comp_ratio": 0}', ">= 1")):
        preset.write_text(text)
        with pytest.raises(SystemExit) as exc:
            cli_settings("--preset", preset)
        assert exc.value.code == 2
        assert message in capsys.readouterr().err


def test_constants_at_the_top_reach_the_command_line(tmp_path: Path, monkeypatch):
    """The CLI used to ignore MIN_NOTE, MAX_OVERLAP, TRUE_PEAK, WRITE_SFZ and others."""
    source = Path(ps.__file__).read_text("utf-8")
    constants = dict(re.findall(r"^    (\w+): .* = ([A-Z_]+)$", source, flags=re.M))
    assert set(constants) == {f.name for f in fields(ps.Settings)} - {"dry_run"}
    values = {**asdict(CUSTOM), "min_note": "C-1", "max_note": "F#4"}  # CUSTOM's, as names
    for name, constant in constants.items():
        source, count = re.subn(rf"^{constant} = (\"[^\"]*\"|\S+)",
                                f"{constant} = {values[name]!r}", source, flags=re.M)
        assert count == 1, constant
    path = tmp_path / "edited_splitter.py"
    path.write_text(source, "utf-8")
    spec = importlib.util.spec_from_file_location("edited_splitter", path)
    edited = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, edited)
    spec.loader.exec_module(edited)

    expected = asdict(CUSTOM)
    assert asdict(edited.Settings()) == expected
    s, warnings = cli_settings("--dry-run", module=edited)
    assert asdict(s) == {**expected, "dry_run": True} and warnings == []


@pytest.fixture
def two_clips(tmp_path: Path, monkeypatch):
    """A folder with a good clip, a file that isn't audio, and another good clip."""
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.wav", "c.wav"):
        sf.write(str(folder / name), sine(261.63), 44100)
    (folder / "b.wav").write_text("not audio")
    (folder / "readme.txt").write_text("ignored")
    monkeypatch.setattr(ps, "detect_notes", lambda *_: [(0.0, 0.4, 60, 0.9, [])])
    monkeypatch.setattr(ps.shutil, "which", lambda _name: None)  # no ffmpeg to try b.wav with
    return folder


def test_cli_batch(two_clips: Path, tmp_path: Path, capsys):
    out = tmp_path / "out"
    assert ps.main([str(two_clips), "-o", str(out), "--raw", "--json"]) == 1
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert "[3/3] c.wav" in captured.err and "2 of 3 file(s) processed, 1 failed" in captured.err
    assert (result["succeeded"], result["failed"], result["warnings"]) == (2, 1, [])
    assert result["schema_version"] == ps.SCHEMA_VERSION
    good, bad, last = result["results"]
    assert bad == {"input_file": str(two_clips / "b.wav"), "error": bad["error"]}
    for summary, stem in ((good, "a"), (last, "c")):
        assert summary["output_dir"] == str(out / f"{stem}_slices")
        assert (out / f"{stem}_slices" / "060_C3_001.wav").is_file()
        assert summary["settings"] == result["settings"]

    # Files may come before and after options. Without --json, progress is on stdout.
    a, c = str(two_clips / "a.wav"), str(two_clips / "c.wav")
    assert ps.main([a, "-o", str(out), "--raw", c]) == 0
    captured = capsys.readouterr()
    assert "Done: 2 of 2 file(s) processed\n" in captured.out and captured.err == ""
    assert (out / "a_slices_2").is_dir() and (out / "c_slices_2").is_dir()

    # The batch result doubles as a preset.
    saved = tmp_path / "result.json"
    saved.write_text(json.dumps(result))
    assert cli_settings("--preset", saved, "--dry-run")[0] == replace(
        ps.Settings(**result["settings"]), dry_run=True)


def test_cli_json_shape_depends_on_the_arguments(two_clips: Path, tmp_path: Path, capsys):
    (two_clips / "b.wav").unlink()
    (two_clips / "c.wav").unlink()
    common = ["-o", str(tmp_path / "out"), "--raw", "--dry-run", "--json"]
    assert ps.main([str(two_clips / "a.wav"), *common]) == 0
    single = json.loads(capsys.readouterr().out)
    assert "results" not in single and single["notes_kept"] == 1
    assert ps.main([str(two_clips), *common]) == 0  # a folder that happens to hold one file
    batch = json.loads(capsys.readouterr().out)
    assert batch["results"] == [single]


def test_cli_batch_interrupted(two_clips: Path, tmp_path: Path, monkeypatch, capsys):
    process = ps.process

    def interrupt_on_c(path, *args, **kwargs):
        if path.name == "c.wav":
            raise KeyboardInterrupt
        return process(path, *args, **kwargs)

    monkeypatch.setattr(ps, "process", interrupt_on_c)
    assert ps.main([str(two_clips), "-o", str(tmp_path / "out"), "--raw", "--json"]) == 130
    result = json.loads(capsys.readouterr().out)
    assert result["error"] == "Interrupted"
    assert (result["succeeded"], result["failed"], len(result["results"])) == (1, 1, 2)


def test_cli_input_errors_come_before_any_work(two_clips: Path, tmp_path: Path, monkeypatch,
                                               capsys):
    monkeypatch.setattr(ps, "process", lambda *_a, **_k: pytest.fail("must not run"))
    (tmp_path / "empty").mkdir()
    for path, message in ((tmp_path / "missing.wav", "input file not found"),
                          (tmp_path / "empty", "no audio files in")):
        with pytest.raises(SystemExit) as exc:
            ps.main([str(two_clips / "a.wav"), str(path), "--json"])
        assert exc.value.code == 2
        assert message in json.loads(capsys.readouterr().out)["error"]


def test_cli_accepts_names_starting_with_a_dash(two_clips: Path, tmp_path: Path, monkeypatch,
                                                capsys):
    (two_clips / "a.wav").rename(two_clips / "-a.wav")
    monkeypatch.chdir(two_clips)
    assert ps.main(["-o", str(tmp_path / "out"), "--raw", "--json", "--", "-a.wav"]) == 0
    assert json.loads(capsys.readouterr().out)["input_file"] == "-a.wav"


def test_main_opens_the_gui_with_inputs_and_preset(make_gui, monkeypatch, tmp_path: Path):
    opened = []
    monkeypatch.setattr(ps, "run_gui", lambda *args: opened.append(args) or 0)
    preset = tmp_path / "p.json"
    assert ps.main(["--preset", str(preset)]) == 0
    assert ps.main(["a.wav", "b.wav", "--gui"]) == 0
    assert opened == [([], preset), ([Path("a.wav"), Path("b.wav")], None)]

    gui = make_gui()
    preset.write_text(json.dumps({"tail_ms": 9, "tail_sm": 1}))
    gui.load_preset(preset)
    assert gui.settings_from_form() == ps.Settings(tail_ms=9.0) and not gui.errors
    assert any("tail_sm" in item[1] for item in gui.queue.queue)


@pytest.fixture
def fake_basic_pitch(monkeypatch):
    """Stand-in for basic-pitch that records its calls (it isn't installed in CI)."""
    calls = {"models": 0, "predict": [], "windows": []}

    class Model:
        def __init__(self, _path):
            calls["models"] += 1

        def predict(self, window):
            calls["windows"].append(window)

    def predict(path, model, **options):
        assert isinstance(model, Model)
        calls["predict"].append((Path(path).name, options))
        for window in range(3):
            model.predict(window)
        return {}, None, [(0.0, 0.4, 60, 0.9, [0, 1])]

    package, inference = types.ModuleType("basic_pitch"), types.ModuleType("inference")
    package.ICASSP_2022_MODEL_PATH = "model"
    inference.Model, inference.predict = Model, predict
    monkeypatch.setitem(sys.modules, "basic_pitch", package)
    monkeypatch.setitem(sys.modules, "basic_pitch.inference", inference)
    monkeypatch.setattr(ps, "_DETECTIONS", {})
    ps._detector_model.cache_clear()
    yield calls
    ps._detector_model.cache_clear()


def test_detect_notes_passes_the_settings_on(fake_basic_pitch, tmp_path: Path):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), sine(261.63), 44100)

    def options(**settings):
        ps.detect_notes(clip, ps.Settings(**settings))
        return fake_basic_pitch["predict"][-1][1]

    # By default, basic-pitch gets its own defaults, so results stay what they were.
    assert options() == {"onset_threshold": 0.5, "frame_threshold": 0.3}
    assert options(min_duration_s=0.128) == options()
    changed = options(onset_threshold=0.6, frame_threshold=0.2, min_duration_s=0.05)
    length_ms = changed.pop("minimum_note_length")
    assert changed == {"onset_threshold": 0.6, "frame_threshold": 0.2}
    # basic-pitch keeps notes longer than this many frames: here 4 or more, 46 ms
    assert round(length_ms / 1000 * 22050 / 256, 6) == 3
    assert round(options(min_duration_s=0.0)["minimum_note_length"] * 22.05 / 256, 6) == 2


def test_detect_notes_loads_the_model_once_and_remembers_results(
        fake_basic_pitch, tmp_path: Path, monkeypatch):
    clip, copy, other = (tmp_path / name for name in ("clip.wav", "copy.wav", "other.wav"))
    for path, freq in ((clip, 440), (copy, 440), (other, 220)):
        sf.write(str(path), sine(freq), 44100)
    s = ps.Settings()
    first = ps.detect_notes(clip, s)
    # Filters don't matter to the detector, and neither does the file's name.
    assert ps.detect_notes(copy, replace(s, min_confidence=0.9, tail_ms=50.0)) == first
    assert len(fake_basic_pitch["predict"]) == 1
    ps.detect_notes(other, s)
    ps.detect_notes(clip, replace(s, onset_threshold=0.4))
    names = [name for name, _options in fake_basic_pitch["predict"]]
    assert names == ["clip.wav", "other.wav", "clip.wav"]
    assert fake_basic_pitch["models"] == 1

    monkeypatch.setattr(ps, "MAX_CACHED_DETECTIONS", 2)
    ps.detect_notes(other, replace(s, onset_threshold=0.4))
    assert len(ps._DETECTIONS) == 2


def test_progress_and_cancelling(fake_basic_pitch, tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), sine(261.63, duration_s=4.0), 44100)
    out = tmp_path / "out"
    s = ps.Settings(normalize_lufs=None, compress=False, pitch_correct=False)

    seen = []
    ps.process(clip, out, s, log=lambda _m: None, progress=seen.append)
    assert seen == sorted(seen) and seen[0] == 0 and 0.3 < seen[-1] < 1
    assert len(seen) == 4  # three detector windows and one slice
    assert fake_basic_pitch["windows"] == [0, 1, 2]

    # Whenever the callback raises, the run stops and leaves nothing behind.
    for last in range(1, 5):
        ps._DETECTIONS.clear()
        calls = itertools.count(1)

        def cancel(_fraction):
            if next(calls) == last:
                raise ps.Cancelled

        with pytest.raises(ps.Cancelled):
            ps.process(clip, tmp_path / "cancelled", s, log=lambda _m: None, progress=cancel)
        assert list((tmp_path / "cancelled").glob("*")) == []
    # A cancelled detection isn't remembered as a result.
    ps._DETECTIONS.clear()
    with pytest.raises(ps.Cancelled):
        ps.detect_notes(clip, s, lambda _f: (_ for _ in ()).throw(ps.Cancelled()))
    assert not ps._DETECTIONS


def test_dry_run_lists_the_slices(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), np.tile(sine(261.63, duration_s=1.0, channels=1), (70, 1)), 44100)
    monkeypatch.setattr(ps, "detect_notes", lambda *_: [
        (1.0, 1.5, 60, 0.8, []), (59.999, 61.0, 60, 0.9, []), (62.0, 63.0, 64, 0.5, [])])
    log: list[str] = []
    ps.process(clip, tmp_path / "out", ps.Settings(dry_run=True, pre_roll_ms=0), log=log.append)
    lines = [line for line in log if line.startswith("  [")]
    assert lines == [
        "  [  1/2] 060_C3_001.wav     1:00.00   1.01 s  conf 0.90  overlap   0%  take 1/2",
        "  [  2/2] 064_E3_002.wav     1:02.00   1.00 s  conf 0.50  overlap   0%  take 1/1"]


def plucks(notes, sr: int = 44100, duration_s: float = 3.0, partials: int = 3) -> np.ndarray:
    """Quiet noise plus decaying tones, given as (start in seconds, frequency[, level])."""
    t = np.arange(int(sr * duration_s)) / sr
    mix = 1e-4 * np.random.default_rng(0).standard_normal(t.size)
    for start, freq, level in ((*note, 0.2)[:3] for note in notes):
        since = np.maximum(t - start, 0)
        mix += level * np.exp(-4 * since) * sum(
            np.sin(2 * np.pi * freq * k * since) / k for k in range(1, partials + 1))
    return mix.astype(np.float32)[:, np.newaxis]


def hz(pitch: float) -> float:
    return 440 * 2 ** ((pitch - 69) / 12)


@pytest.mark.parametrize("sr", [8000, 44100, 96000])
def test_find_attacks(sr):
    notes = [(0.0, 262), (0.5, 262), (1.0, 330), (1.5, 65), (2.0, 1047), (2.35, 392)]
    audio = plucks(notes, sr)
    for late in (-0.03, 0.01, 0.05):  # how far off the detector is
        found = ps.find_attacks(audio, sr, [start + late for start, _freq in notes])
        assert found == pytest.approx([start for start, _freq in notes], abs=0.0005)

    # No attack to find: move 15 ms earlier, but not to before the recording.
    t = np.arange(2 * sr) / sr
    tone = np.sin(2 * np.pi * 262 * t)
    for sound in (tone * 0.3, tone * t / 4, tone * 0):  # steady, swelling, silent
        audio = sound.astype(np.float32)[:, np.newaxis]
        assert ps.find_attacks(audio, sr, [0.5, 1.0]) == pytest.approx([0.485, 0.985])
    for frames in (0, 1, 100, sr):
        assert ps.find_attacks(audio[:frames], sr, [0.01, 1.0]) == pytest.approx([0, 0.985])


def test_snap_edges(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), plucks([(0.5, 262), (1.0, 330), (1.1, 392), (2.0, 262)]), 44100)
    monkeypatch.setattr(ps, "detect_notes", lambda *_: [
        (0.52, 1.04, 60, 0.9, []),   # 20 ms late, and runs into the next note
        (1.03, 1.6, 64, 0.9, []),    # the note 0.1 s in is too early to end this one at
        (1.12, 1.7, 67, 0.9, []),
        (1.8, 2.3, 71, 0.2, []),     # below the minimum confidence: neither kept nor avoided
        (2.02, 2.5, 60, 0.9, [])])

    def edges(**settings):
        summary = ps.process(clip, tmp_path, ps.Settings(
            dry_run=True, takes_per_pitch=0, **settings), log=lambda _m: None)
        return np.array(sorted((e["start_time_s"], e["end_time_s"]) for e in summary["slices"]))

    assert edges() == pytest.approx(np.array(
        [(0.515, 1.045), (1.025, 1.605), (1.115, 1.705), (2.015, 2.505)]), abs=0.0001)
    assert edges(snap_edges=True) == pytest.approx(np.array(
        [(0.495, 0.996), (0.995, 1.605), (1.095, 1.705), (1.995, 2.505)]), abs=0.001)
    # Padding still applies before the attack, and never brings the next one back.
    assert edges(snap_edges=True, pre_roll_ms=20, tail_ms=30)[0] == pytest.approx(
        (0.48, 0.996), abs=0.001)
    # A slice keeps its minimum duration, even if that takes in the next attack.
    assert edges(snap_edges=True, min_duration_s=0.51)[0] == pytest.approx(
        (0.495, 1.045), abs=0.001)

    # The same pitch twice, 30 cents sharp, each time reported in two parts: the first is
    # one held note, the second is played again halfway.
    sf.write(str(clip), plucks([
        (0.5, hz(60.3)), (1.5, hz(60.3)), (1.9, hz(60.3)), (0.9, 392)]), 44100)
    monkeypatch.setattr(ps, "detect_notes", lambda *_: [
        (0.51, 0.91, 60, 0.6, []), (0.91, 1.4, 60, 0.9, []),
        (1.51, 1.91, 60, 0.9, []), (1.91, 2.4, 60, 0.9, [])])
    assert len(edges(audible_only=False)) == 4 and len(edges()) == 3
    for audible_only in (True, False):
        assert edges(snap_edges=True, audible_only=audible_only) == pytest.approx(np.array(
            [(0.495, 1.405), (1.495, 1.896), (1.895, 2.405)]), abs=0.001)
    assert len(edges(snap_edges=True, merge_gap_ms=0)) == 2  # merges them regardless
    for sr in (8000, 44100):  # near the ends, and pitches the sample rate can't hold
        for start in (0.0, 2.99, 3.0, 4.0):
            for pitch in (0, 60, 127):
                assert ps.Listener(plucks([], sr), sr).starts(pitch, start) in (True, False)

    assert cli_settings("--dry-run", "--snap-edges")[0].snap_edges is True
    assert cli_settings("--dry-run", "--raw")[0].snap_edges is False
    assert cli_settings("--dry-run", "--raw", "--snap-edges")[0].snap_edges is True


@pytest.fixture
def found(tmp_path: Path, monkeypatch):
    """Returns a function that runs made-up detections through all the filters, and returns
    (start, pitch) of each slice in order of time, and the log."""
    def run(audio, events, **settings):
        clip = tmp_path / "clip.wav"
        sf.write(str(clip), audio, 44100)
        monkeypatch.setattr(ps, "detect_notes", lambda *_: events)
        log: list[str] = []
        s = ps.Settings(dry_run=True, takes_per_pitch=0, pre_roll_ms=0, tail_ms=0, **settings)
        summary = ps.process(clip, tmp_path, s, log=log.append)
        return (sorted((round(entry["start_time_s"], 2), entry["midi_note"])
                       for entry in summary["slices"]), "\n".join(log))
    return run


def test_overtones_are_not_notes(found):
    # A low C twice. basic-pitch also reports its overtones, but the second time, two of those
    # pitches are really played: one along with it and one later.
    audio = plucks([(0.3, hz(36), 0.3), (1.5, hz(36), 0.3), (1.5, hz(55), 0.2),
                    (2.0, hz(60), 0.1)], partials=10)
    events = [(0.3, 1.3, 36, 0.8, []), (0.3, 1.0, 48, 0.44, []), (0.31, 1.0, 55, 0.42, []),
              (0.6, 1.0, 60, 0.4, []),
              (1.5, 2.7, 36, 0.8, []), (1.5, 2.2, 48, 0.44, []), (1.5, 2.3, 55, 0.6, []),
              (2.0, 2.7, 60, 0.5, []), (2.0, 2.7, 84, 0.25, [])]
    slices, log = found(audio, events)
    assert slices == [(0.3, 36), (1.5, 36), (1.5, 55), (2.0, 60)]
    assert "Left out:      4 that a listener would hardly hear as notes" in log
    slices, log = found(audio, events, audible_only=False)
    assert len(slices) == 8 and "Left out" not in log

    # What counts is the balance of the sound, not its level.
    assert len(found(audio * 0.003, events)[0]) == 4
    # Overtones don't count as overlapping the note that they belong to.
    assert found(audio, events, max_overlap=0.1)[0] == [(0.3, 36)]
    assert (0.3, 36) in found(np.zeros((44100, 2)), events[:4])[0]
    assert found(audio, [])[0] == []

    assert cli_settings("--dry-run")[0].audible_only is True
    assert cli_settings("--dry-run", "--no-audible-only")[0].audible_only is False
    assert cli_settings("--dry-run", "--raw")[0].audible_only is False
    assert cli_settings("--dry-run", "--raw", "--audible-only")[0].audible_only is True


def test_onset_strength_decides_with_the_sound(found):
    """The same small swell is a new note only if basic-pitch is sure that one starts."""
    audio = plucks([(0.3, hz(60)), (0.9, hz(60), 0.02)])
    for onset, starts in ((0.95, [0.3, 0.9]), (0.52, [0.3])):
        events = [(0.3, 0.9, 60, 0.8, [], 0.9), (0.9, 1.5, 60, 0.8, [], onset)]
        assert found(audio, events)[0] == [(start, 60) for start in starts]

    onsets = np.zeros((1400, 88))
    onsets[866, 60 - 21] = 0.9  # 10 s in
    assert ps.onset_near(onsets, 10.0, 60) == ps.onset_near(onsets, 10.03, 60) == 0.9
    assert ps.onset_near(onsets, 10.1, 60) == ps.onset_near(onsets, 10.0, 61) == 0
    for nowhere in ((None, 10.0, 60), (onsets, 10.0, 20), (onsets, 10.0, 109), (onsets, 99, 60)):
        assert ps.onset_near(*nowhere) is None


def test_one_slice_per_chord(found):
    # E is the loudest note of the first chord, and C of the second. G is quiet and found late.
    # A high A is played while the first chord still sounds.
    audio = plucks([(0.5, hz(48), 0.1), (0.52, hz(52), 0.25), (0.54, hz(55), 0.04),
                    (1.2, hz(69), 0.1),
                    (2.0, hz(48), 0.25), (2.0, hz(52), 0.1), (2.0, hz(55), 0.1)], partials=10)
    events = [(0.5, 1.7, 48, 0.9, []), (0.56, 1.7, 52, 0.7, []), (0.75, 1.5, 55, 0.5, []),
              (1.2, 1.7, 69, 0.6, []),
              (2.0, 2.9, 52, 0.9, []), (2.01, 2.9, 48, 0.7, []), (2.02, 2.9, 55, 0.8, [])]
    everything = [(start, pitch) for start, _end, pitch, *_ in events]
    assert found(audio, events)[0] == sorted(everything)
    for audible_only in (True, False):
        slices, log = found(audio, events, one_per_chord=True, audible_only=audible_only)
        assert slices == [(0.5, 52), (1.2, 69), (2.0, 48)]
        assert "Chords:        4 note(s) left out" in log
    # The second chord counts as its C, even if that isn't wanted.
    assert found(audio, events, one_per_chord=True, min_note=50)[0] == [(0.5, 52), (1.2, 69)]
    assert found(audio, events, one_per_chord=True, snap_edges=True)[0] == [
        (0.5, 52), (1.2, 69), (2.0, 48)]
    # Its notes overlap, although only one of them gets a slice.
    assert found(audio, events, one_per_chord=True, max_overlap=0.5)[0] == []
    assert found(audio, [], one_per_chord=True)[0] == []

    # Notes in quick succession are no chord, unless they are held.
    run = plucks([(0.5 + 0.07 * i, hz(60 + 2 * i)) for i in range(4)])
    for length, count in ((0.07, 4), (0.5, 1)):
        events = [(0.5 + 0.07 * i, 0.5 + 0.07 * i + length, 60 + 2 * i, 0.9, []) for i in range(4)]
        assert len(found(run, events, one_per_chord=True, min_duration_s=0.05)[0]) == count

    assert cli_settings("--dry-run")[0].one_per_chord is False
    assert cli_settings("--dry-run", "--one-per-chord")[0].one_per_chord is True
    assert cli_settings("--dry-run", "--raw", "--one-per-chord")[0].one_per_chord is True


def notes_of(*pitches):
    return [(i * 0.5, i * 0.5 + 0.5, pitch, 0.8, None) for i, pitch in enumerate(pitches)]


def test_estimate_key():
    major_scale = [0, 2, 4, 5, 7, 9, 11, 12]
    for tonic, name in ((60, "C major"), (66, "F# major"), (58, "Bb major")):
        keys, clear = ps.estimate_key(notes_of(*(tonic + step for step in major_scale)))
        assert keys[0] == name and clear
    # i iv V i in F# minor, with the raised seventh
    chords = (54, 57, 61), (59, 62, 66), (61, 65, 68), (54, 57, 61, 66)
    keys, clear = ps.estimate_key(notes_of(*(p for chord in chords for p in chord)))
    assert keys[0] == "F# minor" and clear

    keys, clear = ps.estimate_key(notes_of(60, 64, 67))  # one chord isn't a key
    assert keys[0] == "C major" and not clear
    assert not ps.estimate_key(notes_of(60, 61, 62, 63, 66, 67, 68, 69))[1]
    for nothing_to_go_on in ([], notes_of(*range(60, 72)), [(1.0, 1.0, 60, 0.9, None)] * 9):
        assert ps.estimate_key(nothing_to_go_on) == ([], False)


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
    out = ps.apply_gate(x, sr, -50.0, info)
    assert out.shape == x.shape and out.dtype == np.float32
    # Untouched from the first loud moment to the last, however low the note
    assert np.array_equal(out[first:last + 1], x[first:last + 1])
    assert not out[:first - int(0.025 * sr)].any() and not out[last + int(0.075 * sr):].any()
    assert info["gated_ms"] == pytest.approx(1500 - (last - first) / sr * 1000 - 72, abs=5)
    # No clicks: opening or closing takes about 20 ms.
    audible = np.abs(x[:, 0]) > 1e-5
    gain = out[audible, 0] / x[audible, 0]
    assert np.abs(np.diff(gain)).max() < 0.25 / (0.001 * sr)

    assert ps.apply_gate(x[first:last], sr, -50.0, info) is not None and info["gated_ms"] == 0
    assert not ps.apply_gate(x, sr, 0.0, info).any()


def test_gate_and_key_in_a_run(tmp_path: Path, monkeypatch):
    sr = 44100
    clip = tmp_path / "clip.wav"
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    audio = np.concatenate([np.concatenate([
        sine(440 * 2 ** ((pitch - 69) / 12), duration_s=0.3, amp=0.002 if pitch == 65 else 0.3),
        sine(1000, duration_s=0.2, amp=0.001)]) for pitch in scale])
    sf.write(str(clip), audio, sr, subtype="PCM_24")
    monkeypatch.setattr(ps, "detect_notes", lambda *_: notes_of(*scale))

    def run(**settings):
        log: list[str] = []
        s = ps.Settings(compress=False, pitch_correct=False, normalize_lufs=None,
                        pre_roll_ms=0, tail_ms=0, fade_in_ms=0, fade_out_ms=0, **settings)
        return ps.process(clip, tmp_path / "out", s, log=log.append), "\n".join(log)

    summary, log = run()
    assert "Key:           C major (estimate)" in log and "Noise gate" not in log
    assert summary["estimated_key"] == "C major" and summary["notes_kept"] == 8
    assert "gated_ms" not in summary["slices"][0]
    # Notes outside the range still count towards the key.
    assert run(max_note=64)[0]["estimated_key"] == "C major"
    summary, log = run(min_confidence=0.9)
    assert summary["estimated_key"] is None and "Key:" not in log

    summary, log = run(gate_threshold_db=-40.0)
    assert ("Noise gate:    -40 dBFS (the recording's quietest parts reach about -60); "
            "1 note(s) dropped as too quiet") in log
    assert (summary["notes_passed_filters"], summary["notes_kept"]) == (7, 7)
    assert 65 not in [entry["midi_note"] for entry in summary["slices"]]
    first = summary["slices"][0]
    assert first["gated_ms"] == pytest.approx(200 - 61, abs=3)
    written, _sr = sf.read(str(Path(summary["output_dir"]) / first["filename"]), always_2d=True)
    assert np.allclose(written[:int(0.29 * sr)], audio[:int(0.29 * sr)], atol=1e-6)
    assert not written[int(0.38 * sr):].any()

    preview, _log = run(gate_threshold_db=-40.0, dry_run=True)
    assert preview["notes_kept"] == 7
    assert cli_settings("--dry-run", "--gate-threshold-db", "-48")[0].gate_threshold_db == -48


@pytest.fixture
def working_gui(make_gui, monkeypatch, tmp_path: Path):
    """A GUI set up to process one.wav and two.wav. Detection of two.wav waits
    for gui.release, so a test can act while the run is in progress."""
    for name in ("one.wav", "two.wav"):
        sf.write(str(tmp_path / name), sine(261.63), 44100)
    gui = make_gui()
    gui.v_inputs.set(str(tmp_path))
    for toggle in (gui.v_norm, gui.v_comp, gui.v_pitch):
        toggle.set(False)
    gui.waiting, gui.release = threading.Event(), threading.Event()

    def detect(path, _settings, progress):
        progress(0.5)
        if path.name == "two.wav":
            gui.waiting.set()
            assert gui.release.wait(20)
            progress(0.6)
        return [(0.0, 0.3, 60, 0.9, []), (0.3, 0.5, 64, 0.9, [])]

    monkeypatch.setattr(ps, "detect_notes", detect)
    return gui


def test_gui_preview_then_run(working_gui, tmp_path: Path):
    gui = working_gui
    gui.release.set()
    gui.preview_btn.invoke()
    assert gui.running and gui.run_btn.instate(["disabled"])
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Preview: a run would write 4 slice(s) from 2 file(s)"
    log = gui.log_box.get("1.0", "end")
    assert log.count("064_E3_002.wav") == 2 and "conf 0.90" in log
    assert not list(tmp_path.glob("*_slices")) and gui.open_btn.instate(["disabled"])

    gui.run_btn.invoke()
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Done: 2 folder(s) written"
    assert gui.progress["value"] == 1 and gui.stop_btn.instate(["disabled"])
    folders = [str(tmp_path / f"{stem}_slices") for stem in ("one", "two")]
    assert gui.outputs == folders and gui.open_btn.instate(["!disabled"])
    gui.preview()  # keeps the last run's folders within reach
    pump(gui, until=lambda: not gui.running)
    assert gui.outputs == folders and gui.open_btn.instate(["!disabled"])


def test_gui_stop_keeps_finished_files(working_gui, tmp_path: Path):
    gui = working_gui
    gui.run()
    # File 1 of 2 is done and file 2 is halfway through detection, 40% of its work.
    pump(gui, until=lambda: gui.progress["value"] == pytest.approx((1 + 0.5 * 0.4) / 2))
    gui.stop_btn.invoke()
    assert gui.v_status.get() == "Stopping…" and gui.stop_btn.instate(["disabled"])
    gui.release.set()
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Stopped: 1 folder(s) written"
    assert [p.name for p in tmp_path.glob("*_slices")] == ["one_slices"]
    assert gui.run_btn.instate(["!disabled"]) and gui.progress["value"] == 0

    gui.run()  # and it can run again
    pump(gui, until=lambda: not gui.running)
    assert gui.v_status.get() == "Done: 2 folder(s) written"


def test_gui_asks_before_closing_during_a_run(working_gui, monkeypatch, tmp_path: Path):
    gui = working_gui
    answers = [False, True]
    monkeypatch.setattr(gui.messagebox, "askokcancel", lambda *_a, **_k: answers.pop(0))
    destroyed = []
    destroy = gui.root.destroy
    monkeypatch.setattr(gui.root, "destroy", lambda: destroyed.append(1))
    gui.run()
    pump(gui, until=gui.waiting.is_set)
    gui.close()
    assert not gui.stopping.is_set()
    gui.close()
    assert gui.stopping.is_set() and not destroyed  # the worker still has to clean up
    gui.release.set()
    pump(gui, until=lambda: destroyed)
    assert [p.name for p in tmp_path.glob("*_slices")] == ["one_slices"]
    gui.close()  # nothing running: closes without asking
    assert len(destroyed) == 2 and not answers
    monkeypatch.setattr(gui.root, "destroy", destroy)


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

    monkeypatch.setattr(ps, "detect_notes", detect)
    s = ps.Settings(normalize_lufs=None, compress=False, pitch_correct=False)
    summary = ps.process(tmp_path / "clip.m4a", tmp_path / "out", s)
    assert summary["decoder"] == "ffmpeg"
    assert (summary["sample_rate"], summary["channels"]) == (22050, 2)
    assert analysed[0].samplerate == 22050  # the detector reads the decoded copy
    written, _sr = sf.read(str(Path(summary["output_dir"]) / "060_C3_001.wav"))
    assert ps.peak_of(written) == pytest.approx(0.5, abs=0.05)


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

    assert ps.main([str(clip), "-o", str(tmp_path / "out"), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    slices = {entry["midi_note"]: entry for entry in result["slices"]}
    assert set(scale) == set(slices) and result["estimated_key"] == "D major"
    assert not result["warnings"]
    for start, pitch in zip(starts, scale):
        assert slices[pitch]["start_time_s"] == pytest.approx(start, abs=0.05)
        assert slices[pitch]["pitch_offset_cents"] == pytest.approx(30, abs=5)
        audio, sr = sf.read(str(Path(result["output_dir"]) / slices[pitch]["filename"]),
                            dtype="float32", always_2d=True)
        assert abs(ps.estimate_offset_cents(audio, sr, pitch)) < 5  # corrected
        assert ps.measure_lufs(audio, sr) == pytest.approx(-18, abs=1)

    assert ps.main([str(clip), "--json", "--dry-run", "--snap-edges", "--pre-roll-ms", "0"]) == 0
    slices = {entry["midi_note"]: entry
              for entry in json.loads(capsys.readouterr().out)["slices"]}
    assert [slices[pitch]["start_time_s"] for pitch in scale] == pytest.approx(starts, abs=0.002)


@pytest.mark.skipif(not importlib.util.find_spec("basic_pitch"), reason="needs basic-pitch")
def test_chords_with_basic_pitch(tmp_path: Path, capsys):
    """Four chords with overtones, in each of which the last note is the loudest."""
    chords = {0.3: (36, 52, 55), 1.5: (41, 60, 57), 2.7: (43, 50, 59), 3.9: (36, 48, 52)}
    clip = tmp_path / "chords.wav"
    sf.write(str(clip), plucks([
        (start, hz(pitch), 0.25 if pitch == chord[-1] else 0.1)
        for start, chord in chords.items() for pitch in chord], duration_s=5.2, partials=12), 44100)

    def found(*flags):
        assert ps.main([str(clip), "--json", "--dry-run", "--takes-per-pitch", "0", *flags]) == 0
        slices = json.loads(capsys.readouterr().out)["slices"]
        return sorted((min(chords, key=lambda start: abs(entry["start_time_s"] - start)),
                       entry["midi_note"]) for entry in slices)

    played = [(start, pitch) for start in chords for pitch in sorted(chords[start])]
    assert len(found("--raw")) > len(played)  # with overtones, and notes in two parts
    assert found() == played
    assert found("--one-per-chord") == [(start, chord[-1]) for start, chord in chords.items()]
