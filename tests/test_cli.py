import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import CUSTOM, cli_settings, sine
from pitch_splitter import SCHEMA_VERSION, detection, pipeline
from pitch_splitter.cli import build_parser, main, settings_from_args
from pitch_splitter.config import FADE_MS
from pitch_splitter.gui import window
from pitch_splitter.notes import midi_to_note_name, parse_note_name
from pitch_splitter.pipeline import process
from pitch_splitter.settings import OPTIONS, RAW_SETTINGS, Settings, flag_label


def test_json_error_on_exit_code_2(capsys, tmp_path: Path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path / "missing.wav"), "--json"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert "not found" in payload["error"]

    with pytest.raises(SystemExit) as exc2:
        main([str(tmp_path / "x.wav"), "--min-duration", "not-a-number", "--json"])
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
        parser = build_parser()
        args = parser.parse_args(bad_args)
        with pytest.raises(SystemExit) as exc:
            settings_from_args(args, parser)
        assert exc.value.code == 2

    parser = build_parser()
    args = parser.parse_args([
        str(dummy), "--raw", "--peak-ceiling-db", "-3", "--comp-ratio", "4",
        "--max-gain-db", "12", "--pitch-tolerance-cents", "10",
    ])
    settings, warnings = settings_from_args(args, parser)
    assert settings.any_processing is False
    assert settings.takes_per_pitch == 0
    assert any("--max-gain-db ignored" in w for w in warnings)
    assert any("compressor options ignored" in w for w in warnings)
    assert any("pitch-correction options ignored" in w for w in warnings)
    assert any("peak-ceiling options ignored" in w for w in warnings)


def test_options_of_a_step_that_is_off_are_reported():
    for name, option in OPTIONS.items():
        if option.part_of not in ("", name):
            value = option.slider.high if option.slider else list(option.choices)[0]
            _, warnings = cli_settings("--raw", flag_label(name), value)
            assert len(warnings) == 1 and "ignored because" in warnings[0], name


def test_settings_from_args_priority_2_flags(tmp_path: Path):
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"")

    parser = build_parser()
    args = parser.parse_args([
        str(dummy), "--min-note", "C2", "--max-note", "C5",
        "--max-overlap", "0.4", "--merge-gap-ms", "25",
        "--fade-in-ms", "1.5", "--fade-out-ms", "12", "--fade-curve", "linear",
        "--export-mode", "velocity", "--ampeg-release", "0.2", "--dry-run",
    ])
    s, _warnings = settings_from_args(args, parser)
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
    raw_s, _ = settings_from_args(raw_args, parser)
    assert raw_s.fade_in_ms == FADE_MS
    assert raw_s.fade_out_ms == FADE_MS
    assert raw_s.fade_curve == "linear"

    # --min-note > --max-note rejected
    bad_args = parser.parse_args([str(dummy), "--min-note", "C5", "--max-note", "C2"])
    with pytest.raises(SystemExit) as exc:
        settings_from_args(bad_args, parser)
    assert exc.value.code == 2


def test_note_naming_applies_to_names_and_filters(tmp_path: Path):
    assert midi_to_note_name(60, "ableton") == "C3"
    assert midi_to_note_name(60, "standard") == "C4"
    assert parse_note_name("C4", "standard") == 60
    assert parse_note_name("C-1", "standard") == 0

    parser = build_parser()
    args = parser.parse_args(["x.wav", "--raw", "--note-naming", "standard", "--min-note", "C4"])
    s, _ = settings_from_args(args, parser)
    assert s.min_note == 60


def test_best_only_and_ignored_flags():
    parser = build_parser()
    s, _ = settings_from_args(parser.parse_args(["x.wav", "--raw", "--best-only"]), parser)
    assert s.takes_per_pitch == 1

    args = parser.parse_args(["x.wav", "--raw", "--pitch-tolerance-cents", "9"])
    s, warnings = settings_from_args(args, parser)
    assert s.pitch_tolerance_cents == 9
    assert any("pitch-correction options ignored" in w for w in warnings)

    args = parser.parse_args(["x.wav", "--best-only", "--takes-per-pitch", "3"])
    with pytest.raises(SystemExit) as exc:
        settings_from_args(args, parser)
    assert exc.value.code == 2


def test_preset_flag_order_and_warnings(tmp_path: Path, capsys):
    preset = tmp_path / "preset.json"
    # A dry run skips the checks for installed tools, so nothing is switched off.
    assert cli_settings("--dry-run") == (Settings(dry_run=True), [])
    preset.write_text(json.dumps(asdict(CUSTOM)))
    assert cli_settings("--dry-run", "--preset", preset) == (replace(CUSTOM, dry_run=True), [])

    # defaults < preset < --raw < flags
    s, _ = cli_settings("--dry-run", "--preset", preset, "--raw", "--tail-ms", "7",
                        "--compress", "--no-true-peak", "--sfz", "--max-note", "C4")
    assert s == replace(CUSTOM, dry_run=True, **{
        **RAW_SETTINGS, "tail_ms": 7.0, "compress": True, "true_peak": False,
        "write_sfz": True, "max_note": 60})  # C4 in the preset's standard naming

    # A saved --json result works too; settings it doesn't know are reported.
    preset.write_text(json.dumps({"version": "9", "settings": {"tail_ms": 3, "tail_sm": 4}}))
    s, warnings = cli_settings("--dry-run", "--preset", preset)
    assert s == Settings(tail_ms=3.0, dry_run=True)
    assert warnings == ["unknown setting(s) in preset.json ignored: tail_sm"]

    for text, message in (("{oops", "couldn't load preset"), ('{"comp_ratio": 0}', ">= 1")):
        preset.write_text(text)
        with pytest.raises(SystemExit) as exc:
            cli_settings("--preset", preset)
        assert exc.value.code == 2
        assert message in capsys.readouterr().err


def test_run_cli_keyboard_interrupt_json(tmp_path: Path, monkeypatch, capsys):
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), np.zeros((1000, 1), dtype=np.float32), 44100)

    def raise_interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "process", raise_interrupt)
    code = main([str(wav_path), "--raw", "--json"])
    assert code == 130
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "Interrupted"


@pytest.fixture
def two_clips(tmp_path: Path, monkeypatch):
    """A folder with a good clip, a file that isn't audio, and another good clip."""
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.wav", "c.wav"):
        sf.write(str(folder / name), sine(261.63), 44100)
    (folder / "b.wav").write_text("not audio")
    (folder / "readme.txt").write_text("ignored")
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [(0.0, 0.4, 60, 0.9, [])])
    monkeypatch.setattr(shutil, "which", lambda _name: None)  # no ffmpeg to try b.wav with
    return folder


def test_cli_batch(two_clips: Path, tmp_path: Path, capsys):
    out = tmp_path / "out"
    assert main([str(two_clips), "-o", str(out), "--raw", "--json"]) == 1
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert "[3/3] c.wav" in captured.err and "2 of 3 file(s) processed, 1 failed" in captured.err
    assert (result["succeeded"], result["failed"], result["warnings"]) == (2, 1, [])
    assert result["schema_version"] == SCHEMA_VERSION
    good, bad, last = result["results"]
    assert bad == {"input_file": str(two_clips / "b.wav"), "error": bad["error"]}
    for summary, stem in ((good, "a"), (last, "c")):
        assert summary["output_dir"] == str(out / f"{stem}_slices")
        assert (out / f"{stem}_slices" / "060_C3_001.wav").is_file()
        assert summary["settings"] == result["settings"]

    # Files may come before and after options. Without --json, progress is on stdout.
    a, c = str(two_clips / "a.wav"), str(two_clips / "c.wav")
    assert main([a, "-o", str(out), "--raw", c]) == 0
    captured = capsys.readouterr()
    assert "Done: 2 of 2 file(s) processed\n" in captured.out and captured.err == ""
    assert (out / "a_slices_2").is_dir() and (out / "c_slices_2").is_dir()

    # The batch result doubles as a preset.
    saved = tmp_path / "result.json"
    saved.write_text(json.dumps(result))
    assert cli_settings("--preset", saved, "--dry-run")[0] == replace(
        Settings(**result["settings"]), dry_run=True)


def test_cli_json_shape_depends_on_the_arguments(two_clips: Path, tmp_path: Path, capsys):
    (two_clips / "b.wav").unlink()
    (two_clips / "c.wav").unlink()
    common = ["-o", str(tmp_path / "out"), "--raw", "--dry-run", "--json"]
    assert main([str(two_clips / "a.wav"), *common]) == 0
    single = json.loads(capsys.readouterr().out)
    assert "results" not in single and single["notes_kept"] == 1
    assert main([str(two_clips), *common]) == 0  # a folder that happens to hold one file
    batch = json.loads(capsys.readouterr().out)
    assert batch["results"] == [single]


def test_cli_batch_interrupted(two_clips: Path, tmp_path: Path, monkeypatch, capsys):

    def interrupt_on_c(path, *args, **kwargs):
        if path.name == "c.wav":
            raise KeyboardInterrupt
        return process(path, *args, **kwargs)

    monkeypatch.setattr(pipeline, "process", interrupt_on_c)
    assert main([str(two_clips), "-o", str(tmp_path / "out"), "--raw", "--json"]) == 130
    result = json.loads(capsys.readouterr().out)
    assert result["error"] == "Interrupted"
    assert (result["succeeded"], result["failed"], len(result["results"])) == (1, 1, 2)


def test_cli_input_errors_come_before_any_work(two_clips: Path, tmp_path: Path, monkeypatch,
                                               capsys):
    monkeypatch.setattr(pipeline, "process", lambda *_a, **_k: pytest.fail("must not run"))
    (tmp_path / "empty").mkdir()
    for path, message in ((tmp_path / "missing.wav", "input file not found"),
                          (tmp_path / "empty", "no audio files in")):
        with pytest.raises(SystemExit) as exc:
            main([str(two_clips / "a.wav"), str(path), "--json"])
        assert exc.value.code == 2
        assert message in json.loads(capsys.readouterr().out)["error"]


def test_cli_accepts_names_starting_with_a_dash(two_clips: Path, tmp_path: Path, monkeypatch,
                                                capsys):
    (two_clips / "a.wav").rename(two_clips / "-a.wav")
    monkeypatch.chdir(two_clips)
    assert main(["-o", str(tmp_path / "out"), "--raw", "--json", "--", "-a.wav"]) == 0
    assert json.loads(capsys.readouterr().out)["input_file"] == "-a.wav"


def test_main_opens_the_gui_with_inputs_and_preset(make_gui, monkeypatch, tmp_path: Path):
    opened = []
    monkeypatch.setattr(window, "run_gui", lambda *args: opened.append(args) or 0)
    preset = tmp_path / "p.json"
    assert main(["--preset", str(preset)]) == 0
    assert main(["a.wav", "b.wav", "--gui"]) == 0
    assert opened == [([], preset), ([Path("a.wav"), Path("b.wav")], None)]

    gui = make_gui()
    preset.write_text(json.dumps({"tail_ms": 9, "tail_sm": 1}))
    gui.panel.load_preset(preset)
    assert gui.panel.settings() == Settings(tail_ms=9.0) and not gui.errors
    assert any("tail_sm" in item[1] for item in gui.threads.queue.queue)


def test_parts_of_a_recording(tmp_path: Path, monkeypatch, capsys):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), sine(261.63, duration_s=2), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (start, start + 0.3, 60 + number, 0.9, []) for number, start in enumerate((0.1, 0.6, 1.1))])

    def kept(*flags):
        assert main([str(clip), "-o", str(tmp_path), "--dry-run", "--json", *flags]) == 0
        summary = json.loads(capsys.readouterr().out)
        return [entry["midi_note"] for entry in summary["slices"]], summary["ignored_sections"]

    assert kept() == ([60, 61, 62], [])
    assert kept("--ignore", "0:00.5-1") == ([60, 62], [[0.5, 1]])
    assert kept("--ignore", "0-0.5", "--ignore", "1-") == ([61], [[0, 0.5], [1, 2]])
    assert kept("--keep-only", "0.5-1") == ([61], [[0, 0.5], [1, 2]])
    assert kept("--keep-only", "0-1", "--ignore", "0.5-0.7") == ([60], [[0.5, 0.7], [1, 2]])

    for flags, problem in ((["--ignore", "1-0.5"], "ends before it starts"),
                           (["--keep-only", "x-1"], "not a time"),
                           ([str(clip), "--ignore", "0-1"], "single input file")):
        with pytest.raises(SystemExit) as exc:
            main([str(clip), "--json", *flags])
        assert exc.value.code == 2
        assert problem in json.loads(capsys.readouterr().out)["error"]
