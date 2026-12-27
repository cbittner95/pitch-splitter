import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import hz, plucks, sine
from pitch_splitter import detection
from pitch_splitter.detection import detect_notes
from pitch_splitter.pipeline import Cancelled
from pitch_splitter.settings import Settings


def test_detect_notes_passes_the_settings_on(fake_basic_pitch, tmp_path: Path):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), sine(261.63), 44100)

    def options(**settings):
        detect_notes(clip, Settings(**settings))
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
    s = Settings()
    first = detect_notes(clip, s)
    # Filters don't matter to the detector, and neither does the file's name.
    assert detect_notes(copy, replace(s, min_confidence=0.9, tail_ms=50.0)) == first
    assert len(fake_basic_pitch["predict"]) == 1
    detect_notes(other, s)
    detect_notes(clip, replace(s, onset_threshold=0.4))
    names = [name for name, _options in fake_basic_pitch["predict"]]
    assert names == ["clip.wav", "other.wav", "clip.wav"]
    assert fake_basic_pitch["models"] == 1

    monkeypatch.setattr(detection, "MAX_CACHED_DETECTIONS", 2)
    detect_notes(other, replace(s, onset_threshold=0.4))
    assert len(detection._DETECTIONS) == 2


def test_other_thresholds_need_no_new_answers_from_the_network(
        fake_basic_pitch, tmp_path: Path, monkeypatch):
    clip, other = tmp_path / "clip.wav", tmp_path / "other.wav"
    sf.write(str(clip), sine(261.63, duration_s=4.0), 44100)  # three detector windows
    sf.write(str(other), sine(440, duration_s=4.0), 44100)
    s, windows = Settings(), fake_basic_pitch["windows"]

    def cancel(fraction):
        if fraction > 0.5:
            raise Cancelled

    with pytest.raises(Cancelled):
        detect_notes(clip, s, cancel)
    assert windows == [0, 1]
    detect_notes(clip, s)  # goes on where it was cancelled
    assert windows == [0, 1, 2]
    seen = []
    detect_notes(clip, replace(s, onset_threshold=0.4), seen.append)
    assert windows == [0, 1, 2] and len(seen) == 3
    assert [name for name, _ in fake_basic_pitch["predict"]] == ["clip.wav"] * 3

    # Several files are remembered, as long as there's room.
    def listens_to(path, threshold):
        windows.clear()
        detect_notes(path, replace(s, onset_threshold=threshold))
        return windows

    assert listens_to(other, 0.3) == [0, 1, 2] and listens_to(clip, 0.3) == []
    monkeypatch.setattr(detection, "MAX_CACHED_WINDOWS", 5)
    assert listens_to(other, 0.2) == [] and listens_to(clip, 0.2) == [0, 1, 2]
    monkeypatch.setattr(detection, "MAX_CACHED_WINDOWS", 1)  # not even enough for one file
    detection._ANSWERS.clear()
    assert listens_to(clip, 0.6) == [0, 1, 2] and listens_to(clip, 0.7) == [1, 2]


def test_the_detector_gets_silence_after_the_recording(
        fake_basic_pitch, tmp_path: Path, monkeypatch):
    clip, heard = tmp_path / "clip.wav", []
    audio = sine(440, duration_s=2.0, channels=2) * np.float32([1, 0.5])
    sf.write(str(clip), audio, 48000, subtype="FLOAT")
    duration = len(audio) / 48000

    def predict(path, _model, **_options):
        heard.append(sf.read(path, dtype="float32"))
        return {}, None, [(0.1, 0.5, 60, 0.9, None), (0.5, duration + 0.2, 62, 0.8, None),
                          (duration + 0.1, duration + 0.4, 64, 0.7, None)]

    monkeypatch.setattr(sys.modules["basic_pitch.inference"], "predict", predict)
    found = detect_notes(clip, Settings())
    sound, sr = heard[0]
    assert sr == 48000 and sound.ndim == 1
    assert np.allclose(sound[:len(audio)], audio.mean(axis=1))
    assert len(sound) > len(audio) + 0.5 * sr and not sound[len(audio):].any()
    # Notes end with the recording, and there are none in the silence.
    assert [event[:3] for event in found] == [(0.1, 0.5, 60), (0.5, duration, 62)]


@pytest.mark.skipif(importlib.util.find_spec("basic_pitch") is None, reason="needs basic-pitch")
def test_notes_at_the_very_end_are_found(tmp_path: Path):
    """basic-pitch by itself leaves out the last 0.6 s of this."""
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), plucks([(1.0, hz(60)), (89.6, hz(60))], duration_s=90.0), 44100)
    start, end, pitch, *_rest = max(detect_notes(clip, Settings()))
    assert (start, pitch) == (pytest.approx(89.6, abs=0.05), 60)
    assert 89.9 < end <= 90
