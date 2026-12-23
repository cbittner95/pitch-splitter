import csv
import importlib.util
import json
import math
import subprocess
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

    sfz_path, map_path = ps.write_sampler_files(
        tmp_path, "demo", [t2, t1], sr, "spread", "demo.wav"
    )
    sfz = sfz_path.read_text(encoding="utf-8")
    assert "lokey=48 hikey=72 pitch_keycenter=60 seq_length=2" in sfz
    assert "sample=060_C3_001.wav seq_position=1" in sfz
    assert "sample=060_C3_002.wav seq_position=2" in sfz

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
    assert any("--pitch-tolerance-cents ignored" in w for w in warnings)
    assert any("--peak-ceiling-db ignored" in w for w in warnings)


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
        lambda _p: [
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
    monkeypatch.setattr(ps, "detect_notes", lambda _p: [])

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
