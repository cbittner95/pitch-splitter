"""The scores in quality/ are only worth something if they notice what's wrong."""

import json

import numpy as np
import pytest

pytest.importorskip("librosa")
pytest.importorskip("mir_eval")
pytest.importorskip("pretty_midi")

import quality.__main__ as quality_main  # noqa: E402
from pitch_splitter import detection  # noqa: E402
from pitch_splitter.settings import Settings  # noqa: E402
from quality import scores  # noqa: E402
from quality.pieces import PIECES, SR, SoundFont, piece  # noqa: E402

PLAIN = Settings(audible_only=False, merge_gap_ms=None, snap_edges=False, pitch_correct=False)


@pytest.fixture(scope="module")
def solo():
    mix, notes = piece(SoundFont(), *PIECES["solo0"])
    return mix[:, np.newaxis], notes


@pytest.fixture
def detects(monkeypatch):
    """Makes the detector find these notes."""
    def use(notes, late=0.0, higher=0):
        events = [(n.start + late, n.end + late, n.midi + higher, 0.8, None) for n in notes]
        monkeypatch.setattr(detection, "detect_notes", lambda _path, _settings: events)
    return use


def test_each_notes_true_sound_adds_up_to_the_mix(solo):
    mix, notes = solo
    rest = mix[:, 0] - sum(note.between(0, len(mix)) for note in notes)
    assert np.std(rest) < 0.05 * np.std(mix)  # only the quiet noise is left


def test_perfect_detection_scores_perfectly(solo, detects):
    mix, notes = solo
    detects(notes)
    result = scores.score(mix, SR, PLAIN, notes)
    assert (result["missed"], result["false"], result["ghosts"], result["late"]) == (0, 0, 0, 0)
    assert result["clean"] > 10


def test_scores_notice_late_missing_and_wrong_notes(solo, detects):
    mix, notes = solo
    detects(notes)
    good = scores.score(mix, SR, PLAIN, notes)
    detects(notes[::2], late=0.04)
    late = scores.score(mix, SR, PLAIN, notes)
    assert late["missed"] == len(notes) - len(notes[::2]) and late["false"] == 0
    assert late["late"] == 100
    detects(notes, higher=40)
    wrong = scores.score(mix, SR, PLAIN, notes)
    assert wrong["false"] == wrong["missed"] == len(notes)
    assert wrong["ghosts"] == wrong["slices"]
    assert good["replay"] > late["replay"]


@pytest.mark.parametrize("cents", [-35, 0, 12.5])
def test_detuning_reads_a_known_shift(cents):
    font = SoundFont()
    plain, moved = (scores.detuning(font.play("Clarinet", 65, 0.5, c), SR, 65) for c in (0, cents))
    assert moved - plain == pytest.approx(cents, abs=1)


def test_likeness_is_1_for_the_same_sound_and_low_for_other_notes(solo):
    x = solo[0][:, 0]
    assert scores.likeness(x, x * 0.5, SR) == pytest.approx(1, abs=0.001)
    assert scores.likeness(x, np.zeros_like(x), SR) == 0
    assert scores.likeness(x, np.roll(x, len(x) // 3), SR) < 0.5


def test_scores_are_compared_with_the_saved_ones(tmp_path, monkeypatch, capsys):
    result = {"missed": 2, "false": 5, "slices": 9, "ghosts": 0, "late": 10.0, "cents": 7.0,
              "clean": 1.0, "length": 0.5, "replay": 0.5}
    monkeypatch.setattr(quality_main, "score", lambda *_args: dict(result))
    saved = tmp_path / "saved.json"
    run = ["solo1", "--baseline", str(saved), "--no-pitch-correct"]
    assert quality_main.main([*run, "--update"]) == 0
    assert json.loads(saved.read_text())["solo1"] == result
    result.update(false=3, cents=9.0)
    capsys.readouterr()
    quality_main.main(run)
    shown = capsys.readouterr().out
    assert "3 (-2 +)" in shown and "9.0 (+2.0 !)" in shown
    assert json.loads(saved.read_text())["solo1"]["false"] == 5  # only --update saves


def test_own_recordings_stay_out_of_the_shared_scores(tmp_path, monkeypatch):
    shared = tmp_path / "baseline.json"
    monkeypatch.setattr(quality_main, "BASELINE", shared)
    monkeypatch.setattr(quality_main, "score", lambda *_args: {"slices": 1})
    monkeypatch.setattr(quality_main, "load_audio", lambda *_args: (np.zeros((9, 1)), SR, None))
    recording = tmp_path / "private song.wav"
    recording.touch()
    quality_main.main([str(recording), "--baseline", str(shared), "--update"])
    assert "private" not in shared.read_text()
