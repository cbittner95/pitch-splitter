import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import cli_settings, hz, plucks
from pitch_splitter import detection
from pitch_splitter.cli import main
from pitch_splitter.detection import onset_near
from pitch_splitter.listening import Listener, find_attacks, merge_close_same_pitch
from pitch_splitter.pipeline import process
from pitch_splitter.settings import Settings


def test_merge_close_same_pitch():
    events = [
        (0.0, 0.3, 60, 0.7, 33.3),
        (0.32, 0.6, 60, 0.9, 66.7),  # gap = 20 ms
        (0.1, 0.5, 64, 0.8, None),   # different pitch
        (0.9, 1.2, 60, 0.6, None),   # gap = 300 ms
    ]
    merged = merge_close_same_pitch(events, merge_gap_ms=30.0)
    assert len(merged) == 3
    c3_first = [e for e in merged if e[2] == 60][0]
    assert math.isclose(c3_first[0], 0.0)
    assert math.isclose(c3_first[1], 0.6)
    assert math.isclose(c3_first[3], 0.9)
    assert math.isclose(c3_first[4], 66.7)


@pytest.mark.parametrize("sr", [8000, 44100, 96000])
def test_find_attacks(sr):
    notes = [(0.0, 262), (0.5, 262), (1.0, 330), (1.5, 65), (2.0, 1047), (2.35, 392)]
    audio = plucks(notes, sr)
    for late in (-0.03, 0.01, 0.05):  # how far off the detector is
        found = find_attacks(audio, sr, [start + late for start, _freq in notes])
        assert found == pytest.approx([start for start, _freq in notes], abs=0.0005)

    # No attack to find: move 15 ms earlier, but not to before the recording.
    t = np.arange(2 * sr) / sr
    tone = np.sin(2 * np.pi * 262 * t)
    for sound in (tone * 0.3, tone * t / 4, tone * 0):  # steady, swelling, silent
        audio = sound.astype(np.float32)[:, np.newaxis]
        assert find_attacks(audio, sr, [0.5, 1.0]) == pytest.approx([0.485, 0.985])
    for frames in (0, 1, 100, sr):
        assert find_attacks(audio[:frames], sr, [0.01, 1.0]) == pytest.approx([0, 0.985])


def test_snap_edges(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), plucks([(0.5, 262), (1.0, 330), (1.1, 392), (2.0, 262)]), 44100)
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (0.52, 1.04, 60, 0.9, []),   # 20 ms late, and runs into the next note
        (1.03, 1.6, 64, 0.9, []),    # the note 0.1 s in is too early to end this one at
        (1.12, 1.7, 67, 0.9, []),
        (1.8, 2.3, 71, 0.2, []),     # below the minimum confidence: neither kept nor avoided
        (2.02, 2.5, 60, 0.9, [])])

    def edges(**settings):
        summary = process(clip, tmp_path, Settings(
            dry_run=True, takes_per_pitch=0, **settings), log=lambda _m: None)
        return np.array(sorted((e["start_time_s"], e["end_time_s"]) for e in summary["slices"]))

    assert edges(snap_edges=False) == pytest.approx(np.array(
        [(0.515, 1.045), (1.025, 1.605), (1.115, 1.705), (2.015, 2.505)]), abs=0.0001)
    assert edges() == pytest.approx(np.array(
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
    monkeypatch.setattr(detection, "detect_notes", lambda *_: [
        (0.51, 0.91, 60, 0.6, []), (0.91, 1.4, 60, 0.9, []),
        (1.51, 1.91, 60, 0.9, []), (1.91, 2.4, 60, 0.9, [])])
    assert len(edges(snap_edges=False, audible_only=False)) == 4
    assert len(edges(snap_edges=False)) == 3
    for audible_only in (True, False):
        assert edges(snap_edges=True, audible_only=audible_only) == pytest.approx(np.array(
            [(0.495, 1.405), (1.495, 1.896), (1.895, 2.405)]), abs=0.001)
    assert len(edges(snap_edges=True, merge_gap_ms=0)) == 2  # merges them regardless
    for sr in (8000, 44100):  # near the ends, and pitches the sample rate can't hold
        for start in (0.0, 2.99, 3.0, 4.0):
            for pitch in (0, 60, 127):
                assert Listener(plucks([], sr), sr).starts(pitch, start) in (True, False)

    assert cli_settings("--dry-run")[0].snap_edges is True
    assert cli_settings("--dry-run", "--no-snap-edges")[0].snap_edges is False
    assert cli_settings("--dry-run", "--raw")[0].snap_edges is False
    assert cli_settings("--dry-run", "--raw", "--snap-edges")[0].snap_edges is True


@pytest.fixture
def found(tmp_path: Path, monkeypatch):
    """Returns a function that runs made-up detections through all the filters, and returns
    (start, pitch) of each slice in order of time, and the log."""
    def run(audio, events, **settings):
        clip = tmp_path / "clip.wav"
        sf.write(str(clip), audio, 44100)
        monkeypatch.setattr(detection, "detect_notes", lambda *_: events)
        log: list[str] = []
        s = Settings(**{"dry_run": True, "takes_per_pitch": 0, "pre_roll_ms": 0, "tail_ms": 0,
                        "snap_edges": False, **settings})
        summary = process(clip, tmp_path, s, log=log.append)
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
    assert onset_near(onsets, 10.0, 60) == onset_near(onsets, 10.03, 60) == 0.9
    assert onset_near(onsets, 10.1, 60) == onset_near(onsets, 10.0, 61) == 0
    for nowhere in ((None, 10.0, 60), (onsets, 10.0, 20), (onsets, 10.0, 109), (onsets, 99, 60)):
        assert onset_near(*nowhere) is None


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


@pytest.mark.skipif(not importlib.util.find_spec("basic_pitch"), reason="needs basic-pitch")
def test_chords_with_basic_pitch(tmp_path: Path, capsys):
    """Four chords with overtones, in each of which the last note is the loudest."""
    chords = {0.3: (36, 52, 55), 1.5: (41, 60, 57), 2.7: (43, 50, 59), 3.9: (36, 48, 52)}
    clip = tmp_path / "chords.wav"
    sf.write(str(clip), plucks([
        (start, hz(pitch), 0.25 if pitch == chord[-1] else 0.1)
        for start, chord in chords.items() for pitch in chord], duration_s=5.2, partials=12), 44100)

    def found(*flags):
        assert main([str(clip), "--json", "--dry-run", "--takes-per-pitch", "0", *flags]) == 0
        slices = json.loads(capsys.readouterr().out)["slices"]
        return sorted((min(chords, key=lambda start: abs(entry["start_time_s"] - start)),
                       entry["midi_note"]) for entry in slices)

    played = [(start, pitch) for start in chords for pitch in sorted(chords[start])]
    assert len(found("--raw")) > len(played)  # with overtones, and notes in two parts
    assert found() == played
    assert found("--one-per-chord") == [(start, chord[-1]) for start, chord in chords.items()]
