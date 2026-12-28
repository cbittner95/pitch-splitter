import csv
import itertools
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import CUSTOM, cli_settings, hz, notes_of, plucks, sine
from pitch_splitter import SCHEMA_VERSION, __version__, detection, processing
from pitch_splitter.detection import detect_notes
from pitch_splitter.listening import Listener
from pitch_splitter.pipeline import Cancelled, choose_notes, cut_takes, process
from pitch_splitter.processing import process_take
from pitch_splitter.settings import OPTIONS, Settings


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
        detection, "detect_notes",
        lambda *_: [
            (0.0, 0.35, 60, 0.9, []),
            (0.4, 0.75, 64, 0.8, []),
            (0.1, 0.3, 130, 0.9, []),
        ],
    )
    settings = Settings(normalize_lufs=-18.0, compress=True, pitch_correct=False)
    summary = process(wav_path, tmp_path / "out", settings)

    assert summary["version"] == __version__
    assert summary["schema_version"] == SCHEMA_VERSION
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
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [])

    settings = Settings(normalize_lufs=None, compress=False, pitch_correct=False)
    summary = process(wav_path, tmp_path / "out", settings)
    assert summary["notes_kept"] == 0
    assert any("No notes passed" in w for w in summary["warnings"])


def test_dry_run_and_note_overlap_filters(tmp_path: Path, monkeypatch):
    sr = 44100
    wav_path = tmp_path / "poly.wav"
    sf.write(str(wav_path), sine(261.63, sr=sr, duration_s=1.0, amp=0.5), sr)

    monkeypatch.setattr(
        detection, "detect_notes",
        lambda *_: [
            (0.0, 0.4, 48, 0.9, []),       # C2 - below min_note C3
            (0.0, 0.4, 60, 0.9, [-1, 1]),  # C3 - overlaps C2 -> 1.0
            (0.5, 0.9, 64, 0.9, [0, 0]),   # E3 - isolated -> 0.0
        ],
    )
    out_parent = tmp_path / "out"
    s = Settings(
        min_note=60, max_note=72, max_overlap=0.5, dry_run=True,
        normalize_lufs=-18.0, pitch_correct=True,
    )
    summary = process(wav_path, out_parent, s)
    assert summary["dry_run"] is True
    assert summary["output_dir"] is None
    assert not out_parent.exists()
    assert summary["notes_kept"] == 1
    assert summary["slices"][0]["midi_note"] == 64
    assert summary["slices"][0]["overlap_ratio"] == 0.0


def test_dry_run_lists_the_slices(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), np.tile(sine(261.63, duration_s=1.0, channels=1), (70, 1)), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (1.0, 1.5, 60, 0.8, []), (59.999, 61.0, 60, 0.9, []), (62.0, 63.0, 64, 0.5, [])])
    log: list[str] = []
    s = Settings(dry_run=True, pre_roll_ms=0, snap_edges=False)
    process(clip, tmp_path / "out", s, log=log.append)
    lines = [line for line in log if line.startswith("  [")]
    assert lines == [
        "  [  1/2] 060_C3_001.wav     1:00.00   1.01 s  conf 0.90  overlap   0%  take 1/2",
        "  [  2/2] 064_E3_002.wav     1:02.00   1.00 s  conf 0.50  overlap   0%  take 1/1"]


def test_export_toggles_naming_and_log_callback(tmp_path: Path, monkeypatch, capsys):
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), sine(261.63), 44100)
    monkeypatch.setattr(
        detection, "detect_notes", lambda *_: [(0.0, 0.4, 60, 0.9, []), (0.0, 0.4, 130, 0.9, [])])
    s = Settings(
        normalize_lufs=None, compress=False, pitch_correct=False, note_naming="standard",
        write_metadata=False, write_sampler_map=False, write_sfz=False,
    )
    messages: list[str] = []
    summary = process(wav_path, tmp_path / "out", s, log=messages.append)
    assert [p.name for p in Path(summary["output_dir"]).iterdir()] == ["060_C4_001.wav"]
    assert summary["metadata_csv"] is summary["sfz"] is summary["sampler_map"] is None
    assert any("Pitches:" in m and "C4" in m for m in messages)
    assert any("Warning: Skipped 1" in m for m in messages)
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


@pytest.mark.parametrize("error", [RuntimeError("rubberband failed"), KeyboardInterrupt()])
def test_failed_run_leaves_no_partial_folder(tmp_path: Path, monkeypatch, error):
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), sine(261.63, duration_s=1.0), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (0.0, 0.3, 60, 0.9, []), (0.4, 0.8, 64, 0.9, [])])
    out_dir = tmp_path / "out" / "clip_slices"

    def fail_on_second(take, *args, **kwargs):
        if take.pitch == 64:
            assert (out_dir / "060_C3_001.wav").is_file()
            if user_file:
                (out_dir / "notes.txt").write_text("mine")
            raise error
        return process_take(take, *args, **kwargs)

    monkeypatch.setattr(processing, "process_take", fail_on_second)
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=False)
    for user_file in (False, True):  # a file this run didn't write is never removed
        with pytest.raises(type(error)):
            process(wav_path, tmp_path / "out", s)
        left = [p.name for p in out_dir.iterdir()] if out_dir.exists() else None
        assert left == (["notes.txt"] if user_file else None)


@pytest.mark.parametrize("mode, limit", [("round-robin", 100), ("velocity", 127)])
def test_more_takes_than_a_sampler_can_map(tmp_path: Path, monkeypatch, mode, limit):
    wav_path = tmp_path / "riff.wav"
    sf.write(str(wav_path), sine(261.63, duration_s=2.0, channels=1), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (i * 0.01, i * 0.01 + 0.2, 60, 0.9, []) for i in range(130)])
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=False,
                    takes_per_pitch=0, export_mode=mode, audible_only=False, snap_edges=False)
    summary = process(wav_path, tmp_path / "out", s)
    assert any("C3 (130)" in w and f"best {limit}" in w for w in summary["warnings"])
    assert summary["notes_kept"] == len(list(Path(summary["output_dir"]).glob("*.wav"))) == 130
    sfz = Path(summary["sfz"]).read_text()
    assert sfz.count("<region>") == limit
    if mode == "round-robin":
        assert "seq_length=100" in sfz and "seq_position=101" not in sfz
    else:  # each velocity plays exactly one layer
        bounds = [int(line.split("=")[1]) for line in sfz.split() if "vel=" in line]
        assert bounds == [v for v in range(1, 128) for _ in range(2)]


def test_progress_and_cancelling(fake_basic_pitch, tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), sine(261.63, duration_s=4.0), 44100)
    out = tmp_path / "out"
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=False)

    seen = []
    process(clip, out, s, log=lambda _m: None, progress=seen.append)
    assert seen == sorted(seen) and seen[0] == 0 and 0.3 < seen[-1] < 1
    assert len(seen) == 4  # three detector windows and one slice
    assert fake_basic_pitch["windows"] == [0, 1, 2]

    # Whenever the callback raises, the run stops and leaves nothing behind.
    for last in range(1, 5):
        detection._DETECTIONS.clear()
        calls = itertools.count(1)

        def cancel(_fraction):
            if next(calls) == last:
                raise Cancelled

        with pytest.raises(Cancelled):
            process(clip, tmp_path / "cancelled", s, log=lambda _m: None, progress=cancel)
        assert list((tmp_path / "cancelled").glob("*")) == []
    # A cancelled detection isn't remembered as a result.
    detection._DETECTIONS.clear()
    with pytest.raises(Cancelled):
        detect_notes(clip, s, lambda _f: (_ for _ in ()).throw(Cancelled()))
    assert not detection._DETECTIONS


def no_log(_message):
    pass


def test_every_left_out_note_has_a_reason(tmp_path: Path):
    sr = 44100
    audio = plucks([(0.1, hz(60)), (0.6, hz(64)), (1.1, hz(60), 0.1), (1.6, hz(67)),
                    (2.1, hz(72)), (2.4, hz(48)), (2.7, hz(84))])
    notes = [(0.1, 0.5, 60, 0.9), (0.6, 1.0, 64, 0.8), (1.1, 1.5, 60, 0.7), (1.6, 2.0, 67, 0.2),
             (2.1, 2.2, 72, 0.9), (2.4, 2.65, 48, 0.9), (2.7, 2.95, 84, 0.9)]

    def plan(picks=None, notes=notes, audio=audio, **settings):
        s = replace(Settings(audible_only=False, pre_roll_ms=0, tail_ms=0), **settings)
        choice = choose_notes(notes, Listener(audio, sr), s, no_log, no_log, picks)
        slices, others = cut_takes(choice, audio, sr, s, no_log)
        assert not any(take.left_out for take in slices) and all(take.why for take in others)
        assert sorted(take.source for take in slices + others) == sorted(
            (note[2], note[0]) for note in notes)  # every note is in one of the lists
        return [take.source for take in slices], {take.source: take.left_out for take in others}

    slices, others = plan(min_note=50, max_note=80)
    assert slices == [(60, 0.1), (64, 0.6)]
    assert others == {(60, 1.1): "takes_per_pitch", (67, 1.6): "min_confidence",
                      (72, 2.1): "min_duration_s", (48, 2.4): "min_note", (84, 2.7): "max_note"}
    assert plan(gate_threshold_db=-12)[1][60, 1.1] == "gate_threshold_db"
    assert plan(one_per_chord=True, notes=[(0.1, 0.5, 60, 0.9), (0.11, 0.5, 64, 0.8)])[1] == {
        (64, 0.11): "one_per_chord"}
    assert set(plan(max_overlap=0.1, notes=[(0.1, 0.5, 60, 0.9), (0.3, 0.9, 64, 0.8)])[1]) == {
        (60, 0.1), (64, 0.3)}
    overtone = [(0.1, 0.5, 60, 0.9), (0.1, 0.5, 72, 0.4)]
    assert plan(audible_only=True, notes=overtone)[1] == {(72, 0.1): "audible_only"}

    # The user's own choices beat every setting. They still hold if the detector now finds
    # the note a little earlier or later, but not for other notes.
    by_hand = {(60, 0.1): False, (67, 1.63): True, (72, 2.1): True, (48, 2.4): True,
               (84, 2.0): True, (50, 0.1): False}
    slices, others = plan(by_hand, min_note=50, max_note=80)
    assert slices == [(48, 2.4), (60, 1.1), (64, 0.6), (67, 1.6), (72, 2.1)]
    assert others == {(60, 0.1): "picks", (84, 2.7): "max_note"}
    assert plan({(60, 1.1): True})[0][1:3] == [(60, 0.1), (60, 1.1)]  # beyond Takes per pitch
    assert plan({(72, 0.1): True}, notes=overtone, audible_only=True)[0] == [(60, 0.1), (72, 0.1)]


def test_settings_that_make_no_difference_to_the_slices():
    """When only these change, the window doesn't look for notes again."""
    sr = 44100
    played = [  # start, end, pitch, level; confidence of the detector (it finds them a bit late)
        (0.1, 0.5, 65, 0.0005, 0.9),                          # hardly to be heard
        (0.6, 0.8, 60, 0.1, 0.5),                             # not as good, but alone
        (1.1, 1.7, 60, 0.3, 0.95), (1.1, 1.7, 64, 0.1, 0.9),  # a chord
        (1.8, 1.93, 67, 0.2, 0.9),                            # short
        (2.1, 2.3, 62, 0.2, 0.9), (2.3, 2.6, 62, 0, 0.9),     # one note, found as two
        (2.7, 3.1, 69, 0.2, 0.9), (2.7, 3.1, 81, 0, 0.4),     # with an overtone
        (3.2, 3.5, 57, 0.1, 0.9), (3.5, 3.9, 57, 0.6, 0.9),   # one after the other
        (4.0, 4.3, 55, 0.2, 0.2)]
    audio = plucks([(start - 0.02, hz(pitch), level) for start, _, pitch, level, _ in played], sr,
                   duration_s=4.5)
    listener = Listener(audio, sr)
    notes = [(start, end, pitch, sure, None) for start, end, pitch, _level, sure in played]

    def slices(**changes):
        s = replace(Settings(), **changes)
        choice = choose_notes(notes, listener, s, no_log, no_log)
        return [(take.source, take.note_name, take.start_frame, take.end_frame, take.why)
                for takes in cut_takes(choice, audio, sr, s, no_log) for take in takes]

    usual = slices()
    different = {name for name in OPTIONS if slices(**{name: getattr(CUSTOM, name)}) != usual}
    assert len(different) >= 14  # so this recording would show it
    assert not [name for name in different if OPTIONS[name].same_slices]


def test_run_with_notes_picked_by_hand(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), plucks([(0.1, hz(60)), (0.6, hz(60), 0.1), (1.1, hz(64))]), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (0.1, 0.5, 60, 0.9, []), (0.6, 1.0, 60, 0.8, []), (1.1, 1.5, 64, 0.9, [])])
    log: list[str] = []
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=False)
    summary = process(clip, tmp_path, s, log=log.append,
                         picks={(60, 0.6): True, (64, 1.1): False})
    assert [entry["filename"] for entry in summary["slices"]] == [
        "060_C3_001.wav", "060_C3_002.wav"]
    assert "Your choices:  1 note(s) added, 1 left out" in log


def test_gate_and_key_in_a_run(tmp_path: Path, monkeypatch):
    sr = 44100
    clip = tmp_path / "clip.wav"
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    audio = np.concatenate([np.concatenate([
        sine(440 * 2 ** ((pitch - 69) / 12), duration_s=0.3, amp=0.002 if pitch == 65 else 0.3),
        sine(1000, duration_s=0.2, amp=0.001)]) for pitch in scale])
    sf.write(str(clip), audio, sr, subtype="PCM_24")
    monkeypatch.setattr(detection, "detect_notes", lambda *_: notes_of(*scale))

    def run(**settings):
        log: list[str] = []
        s = Settings(compress=False, pitch_correct=False, normalize_lufs=None,
                        pre_roll_ms=0, tail_ms=0, fade_in_ms=0, fade_out_ms=0, **settings)
        return process(clip, tmp_path / "out", s, log=log.append), "\n".join(log)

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


def test_run_that_fills_in_missing_notes(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), plucks([(0.1, hz(60)), (0.6, hz(62)), (1.1, hz(64))]), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (0.1, 0.5, 60, 0.9, []), (0.6, 1.0, 62, 0.8, []), (1.1, 1.5, 64, 0.9, [])])
    moved: list[float] = []
    monkeypatch.setattr(processing, "rubberband_shift", lambda x, _sr, semitones, _log: (
        moved.append(semitones), x)[1])
    log: list[str] = []
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=False, zone_mode="root",
                 fill_missing=True, fill_high=67, fill_max_shift=2)
    # A note that the user leaves out is filled in like any other, but from other notes.
    summary = process(clip, tmp_path, s, log=log.append, picks={(62, 0.6): False})
    assert [(entry["filename"], entry["filled_from"], entry["fill_shift_semitones"])
            for entry in summary["slices"]] == [
        ("060_C3_001.wav", None, None), ("061_C#3_002.wav", "C3", 1),
        ("062_D3_003.wav", "E3", -2), ("063_D#3_004.wav", "E3", -1),
        ("064_E3_005.wav", None, None), ("065_F3_006.wav", "E3", 1),
        ("066_F#3_007.wav", "E3", 2)]
    assert moved == [1, -2, -1, 1, 2]
    assert (summary["notes_kept"], summary["notes_filled"]) == (2, 5)
    assert summary["warnings"] == [
        "1 missing note(s) not filled in, as no slice is within 2 semitone(s): G3"]
    assert any(line.startswith("Filled in:     5 missing note(s), C#3 to F#3") for line in log)

    folder = Path(summary["output_dir"])
    assert len(list(folder.glob("*.wav"))) == 7
    rows = list(csv.DictReader((folder / "metadata.csv").open(encoding="utf-8")))
    assert [row["filled_from"] for row in rows] == ["", "C3", "E3", "E3", "", "E3", "E3"]
    zones = json.loads((folder / "sampler_map.json").read_text("utf-8"))["zones"]
    assert [zone["lokey"] for zone in zones] == [*range(60, 67)]
    assert [zone["round_robin"][0].get("fill_shift_semitones") for zone in zones] == [
        None, 1, -2, -1, None, 1, 2]
    assert (folder / "clip.sfz").read_text("ascii").count("<group>") == 7

    log.clear()
    preview = process(clip, tmp_path, replace(s, dry_run=True), log=log.append)
    assert len(preview["slices"]) == 7 and len(moved) == 5
    assert any(line.endswith("filled in from E3 (+1)") for line in log)


@pytest.mark.skipif(not shutil.which("rubberband"), reason="needs Rubber Band")
def test_notes_that_are_filled_in_have_the_right_pitch(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), sine(hz(60), duration_s=1.0, amp=0.9), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [(0.0, 1.0, 60, 0.9, [])])
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=False, fill_missing=True,
                 fill_low=57, fill_high=67)
    summary = process(clip, tmp_path, s, log=no_log)
    assert [entry["midi_note"] for entry in summary["slices"]] == [*range(57, 68)]
    for entry in summary["slices"]:
        sound, sr = sf.read(str(Path(summary["output_dir"]) / entry["filename"]))
        spectrum = np.abs(np.fft.rfft(sound[:, 0] * np.hanning(len(sound)), 8 * len(sound)))
        found = np.argmax(spectrum) * sr / (8 * len(sound))
        assert abs(1200 * np.log2(found / hz(entry["midi_note"]))) < 5, entry["filename"]
        if entry["filled_from"]:
            assert np.abs(sound).max() <= 10 ** (-1 / 20) + 1e-4


def test_ignored_sections_give_no_slices():
    sr = 44100
    played = [(0.1, 60), (0.6, 64), (1.1, 65), (1.6, 67), (2.1, 72)]
    audio = plucks([(start, hz(pitch)) for start, pitch in played])
    notes = [(start, start + 0.4, pitch, 0.9) for start, pitch in played]
    notes[1] = (0.6, 1.4, 64, 0.9)  # still sounds as the next one starts

    def plan(*ignored, picks=None, notes=notes, **settings):
        s = replace(Settings(audible_only=False), **settings)
        choice = choose_notes(notes, Listener(audio, sr), s, no_log, no_log, picks, ignored)
        slices, others = cut_takes(choice, audio, sr, s, no_log)
        assert len(slices) + len(others) == len(notes)
        return {take.source: take for take in slices}, {take.source: take for take in others}

    # A note that starts there is left out, and one that reaches into it ends there.
    slices, others = plan((1.0, 1.3))
    assert set(slices) == {(60, 0.1), (64, 0.6), (67, 1.6), (72, 2.1)}
    assert others[65, 1.1].left_out == "ignored"
    assert others[65, 1.1].why == "starts in an ignored section (0:01.00 to 0:01.30)"
    assert slices[64, 0.6].end_frame == sr  # without the usual padding
    assert plan()[0][64, 0.6].end_frame > 1.05 * sr
    # So they no longer overlap. But a note that goes on after the section still counts there.
    assert plan()[0][64, 0.6].overlap_ratio > 0.3 and slices[64, 0.6].overlap_ratio == 0
    ringing = [(0.6, 2.0, 64, 0.9), (1.6, 2.0, 67, 0.9)]
    assert plan((0.5, 1.5), notes=ringing)[0][67, 1.6].overlap_ratio == 1
    # Neither padding nor the attack reaches into a section that ends just before the note.
    assert plan((1.3, 1.6))[0][67, 1.6].start_frame == round(1.6 * sr)
    assert plan()[0][67, 1.6].start_frame < 1.599 * sr

    # The settings, and choices made by hand, are only about the rest.
    by_hand = {(65, 1.1): True, (60, 0.1): False}
    slices, others = plan((1.0, 1.3), picks=by_hand)
    assert (others[65, 1.1].left_out, others[60, 0.1].left_out) == ("ignored", "picks")
    assert (65, 1.1) in plan(picks=by_hand)[0]
    # A note that's cut short may be too short by then.
    assert plan((0.7, 1.0))[1][64, 0.6].left_out == "min_duration_s"
    assert not plan((0, 9))[0]
    # Without attacks to snap to, too
    assert plan((1.0, 1.3), snap_edges=False)[0][64, 0.6].end_frame == sr


def test_ignored_notes_do_not_count_towards_the_key():
    c_major, far = [60, 62, 64, 65, 67, 69, 71, 72], [61, 63, 66, 68, 70, 73, 75, 78]
    notes = [(start, end, pitch, 0.9) for start, end, pitch, *_ in notes_of(*c_major, *far)]
    listener = Listener(np.zeros((9 * 8000, 1), np.float32), 8000)
    s = Settings(audible_only=False, snap_edges=False)
    choice = choose_notes(notes, listener, s, no_log, no_log, ignored=[(4, 9)])
    assert choice.keys[0] == "C major" and choice.key_is_clear
    assert choose_notes(notes, listener, s, no_log, no_log).keys != choice.keys


def test_run_that_ignores_sections(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), plucks([(0.1, hz(60)), (0.6, hz(62)), (1.1, hz(64))]), 44100)
    before = clip.read_bytes()
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (0.1, 0.5, 60, 0.9, []), (0.6, 1.0, 62, 0.8, []), (1.1, 1.5, 64, 0.9, [])])
    log: list[str] = []
    s = Settings(normalize_lufs=None, compress=False, pitch_correct=False)
    summary = process(clip, tmp_path, s, log=log.append,
                      ignored=[(0.55, 0.8), (0.7, 1.05), (2, math.inf), (7, 8)])
    assert [entry["midi_note"] for entry in summary["slices"]] == [60, 64]
    assert summary["ignored_sections"] == [[0.55, 1.05], [2, 3]]
    assert ("Ignored:       0:00.55 to 0:01.05, 0:02.00 to 0:03.00; 1 note(s) start there") in log
    assert summary["warnings"] == [
        "Nothing to ignore from 0:07.00 to 0:08.00: the recording ends at 0:03.00."]
    assert clip.read_bytes() == before
    summary = process(clip, tmp_path, s, log=log.append, ignored=[(0, math.inf)])
    assert not summary["slices"] and "no slices were written" in summary["warnings"][0]
