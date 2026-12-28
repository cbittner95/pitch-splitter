"""Fixtures that several of the test files use."""

import gc
import importlib.util
import os
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from helpers import hz, plucks, pump, settle
from pitch_splitter import detection
from pitch_splitter.gui import sounds
from pitch_splitter.gui.window import PitchSplitterGUI


@pytest.fixture
def fake_basic_pitch(monkeypatch):
    """Stand-in for basic-pitch that records its calls (it isn't installed in CI)."""
    calls = {"models": 0, "files": [], "options": [], "windows": []}

    class Model:
        def __init__(self, _path):
            calls["models"] += 1

        def predict(self, window):
            calls["windows"].append(window)

    def run_inference(path, model):
        assert isinstance(model, Model)
        calls["files"].append(Path(path).name)
        for number in range(3):
            model.predict(number)
        return {"note": np.zeros((100, 88)), "onset": np.zeros((100, 88))}

    def model_output_to_notes(_answer, melodia_trick, **options):
        calls["options"].append(options)
        return None, [(0.0, 0.4, 60, 0.9, [0, 1])]

    package, inference, note_creation = map(
        types.ModuleType, ("basic_pitch", "inference", "note_creation"))
    package.ICASSP_2022_MODEL_PATH = "model"
    package.note_creation = note_creation
    inference.Model, inference.run_inference = Model, run_inference
    note_creation.get_infered_onsets = lambda onsets, _notes: onsets.copy()
    note_creation.model_output_to_notes = model_output_to_notes
    monkeypatch.setitem(sys.modules, "basic_pitch", package)
    monkeypatch.setitem(sys.modules, "basic_pitch.inference", inference)
    monkeypatch.setitem(sys.modules, "basic_pitch.note_creation", note_creation)
    monkeypatch.setattr(detection, "_DETECTIONS", {})
    monkeypatch.setattr(detection, "_ANSWERS", {})
    detection._detector_model.cache_clear()
    yield calls
    detection._detector_model.cache_clear()


def tk_root():
    tk = pytest.importorskip("tkinter")
    try:
        return tk.Tk()
    except tk.TclError:
        if os.environ.get("CI"):  # CI has a virtual display, so this is a fault there
            raise
        pytest.skip("no display")


@pytest.fixture
def make_gui(monkeypatch):
    """Factory for a GUI with the given optional tools missing (all others found)."""
    gc.collect()  # Tk crashes if another thread happens to clean up after an earlier window
    root = tk_root()
    guis = []

    def make(*missing, prefill=None):
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name: None if name in missing else object())
        monkeypatch.setattr(shutil, "which",
                            lambda name: None if name in missing else f"/bin/{name}")
        monkeypatch.setattr(sounds, "LivePlayer", lambda _folder: FakePlayer())
        gui = PitchSplitterGUI(root, prefill)
        gui.errors = []
        monkeypatch.setattr(gui.filedialog, "askopenfilenames", lambda **_kw: ())
        monkeypatch.setattr(gui.messagebox, "showerror",
                            lambda _title, message, **_kw: gui.errors.append(message))
        guis.append(gui)
        return gui

    yield make
    for gui in guis:
        gui.v_live.set(False)  # so that nothing new starts
        gui._stop_looking()
        gui.stopping.set()
        pump(gui, until=lambda: not gui.threads.busy)
    for timer in root.tk.splitlist(root.tk.call("after", "info")):
        root.tk.call("after", "cancel", timer)
    root.destroy()


class FakePlayer:
    """Instead of the speakers: remembers what was played."""
    sounding, broken, gapless, trouble, since = False, False, False, "", 0.0

    def __init__(self):
        self.played: list[np.ndarray] = []
        self.shifts: list[int | None] = []  # how each took the place of the one before

    def play(self, sound, _sr, soft=False, frames=None):
        if self.trouble:
            raise RuntimeError(self.trouble)
        self.since = time.monotonic()
        self.played.append(sound)
        self.shifts.append(None)

    def swap(self, sound, sr, shift, frames=None):
        self.since -= shift / sr
        self.played.append(sound)
        self.shifts.append(shift)

    def stop(self):
        self.sounding = False

    close = quit = stop

    @property
    def busy(self):
        return self.sounding

    def fault(self):
        return ""


FOUND = {  # what the detector finds in clip.wav: (pitch, start) -> (end, confidence)
    (60, 0.1): (0.5, 0.9), (64, 0.6): (1.0, 0.8), (60, 1.1): (1.5, 0.7), (67, 1.6): (2.0, 0.2),
    (72, 2.1): (2.2, 0.9),
}


@pytest.fixture
def live_gui(make_gui, monkeypatch, tmp_path: Path):
    """A GUI that shows clip.wav. With the default settings, its first two notes become
    slices, and the others are left out for different reasons."""
    audio = plucks([(0.1, hz(60)), (0.6, hz(64)), (1.1, hz(60), 0.1), (1.6, hz(67)),
                    (2.1, hz(72))])
    sf.write(str(tmp_path / "clip.wav"), audio, 44100, subtype="FLOAT")
    monkeypatch.setattr(detection, "detect_notes", lambda _path, s, _progress: [
        (start, end, pitch, confidence, []) for (pitch, start), (end, confidence) in FOUND.items()
        if confidence >= s.frame_threshold - 0.1])
    gui = make_gui()
    gui.sounds.player = gui.sounds.spare = FakePlayer()
    gui.panel.vars["pitch_correct"].set(False)
    gui.v_inputs.set(str(tmp_path / "clip.wav"))
    settle(gui)
    return gui
