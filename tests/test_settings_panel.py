import functools
import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest
import soundfile as sf

from helpers import CUSTOM, pump, settle, sine, slices_of
from pitch_splitter.gui import settings_panel
from pitch_splitter.gui.settings_panel import STARTING_POINTS
from pitch_splitter.gui.texts import TIPS
from pitch_splitter.gui.widgets import InfoBox
from pitch_splitter.settings import OPTIONS, Settings


def choose(monkeypatch, gui, path: Path):
    for name in ("askopenfilename", "asksaveasfilename"):
        monkeypatch.setattr(gui.filedialog, name, lambda **_kw: str(path))


@pytest.mark.parametrize("settings", [
    Settings(),
    CUSTOM,
    replace(CUSTOM, normalize_lufs=None, max_gain_db=12.0, compress=True, pitch_correct=True),
    replace(Settings(), min_duration_s=0.0, min_note=127, comp_makeup_db=0.0,
            skip_bend_cents=0.0, takes_per_pitch=0),
])
def test_gui_preset_round_trip(make_gui, monkeypatch, tmp_path: Path, settings):
    gui = make_gui()
    panel = gui.panel
    assert panel.settings() == Settings()
    preset = tmp_path / "preset.json"
    choose(monkeypatch, gui, preset)
    panel.fill(settings)
    assert panel.settings() == settings
    panel.save_preset()
    assert json.loads(preset.read_text("utf-8")) == asdict(settings)
    panel.start_from()
    assert panel.settings() == Settings()
    panel.load_preset()
    assert panel.settings() == settings
    assert not gui.errors


def test_gui_preset_with_missing_tools(make_gui, monkeypatch, tmp_path: Path):
    gui = make_gui("rubberband", "pyloudnorm", "scipy")
    panel = gui.panel
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"pitch_correct": True, "normalize_lufs": -20,
                                  "true_peak": True, "tail_ms": 9, "future": 1}))
    choose(monkeypatch, gui, preset)
    panel.load_preset()
    s = panel.settings()
    assert (s.pitch_correct, s.normalize_lufs, s.true_peak, s.tail_ms) == (False, None, False, 9)
    assert panel.controls["true_peak"][1].instate(["disabled"])
    for step in ("normalize_lufs", "pitch_correct"):
        assert all(w.instate(["disabled"]) for w in panel.parts[step])
    log = [item[1] for item in gui.threads.queue.queue]
    assert sum("skipped" in line for line in log) == 3

    # A bad preset reports an error and leaves the form alone.
    for text in ("{oops", "[]", '{"tail_ms": 1, "comp_ratio": 0}'):
        preset.write_text(text)
        panel.load_preset()
        assert "preset.json" in gui.errors.pop()
        assert panel.settings() == s


def test_presets(live_gui, tmp_path: Path, monkeypatch):
    gui = live_gui
    panel = gui.panel
    for name, changes in STARTING_POINTS.items():
        panel.start_from(name)
        settle(gui)
        assert panel.settings() == Settings(**changes)
        assert panel.v_preset.get() == f"Preset: {name}"
    panel.vars["takes_per_pitch"].set("7")
    settle(gui)
    assert panel.v_preset.get() == "Preset: Every take, untouched (changed)"
    choose(monkeypatch, gui, tmp_path / "seven.json")
    panel.save_preset()
    settle(gui)
    assert panel.v_preset.get() == "Preset: seven"
    panel.start_from()
    panel.load_preset()
    settle(gui)
    assert panel.v_preset.get() == "Preset: seven" and panel.vars["takes_per_pitch"].get() == "7"


def test_gui_toggles_disable_children(make_gui):
    gui = make_gui()
    count = {step: len(controls) for step, controls in gui.panel.parts.items()}
    assert (count["normalize_lufs"], count["compress"], count["pitch_correct"]) == (2, 5, 4)
    for step, controls in gui.panel.parts.items():
        for on in (False, True):
            gui.panel.switch(step).set(on)
            assert all(control.instate(["!disabled" if on else "disabled"])
                       for control in controls)


@pytest.mark.parametrize("name, text, message", [
    ("min_duration_s", "-1", "Min duration must be >= 0"),
    ("min_duration_s", "", "Min duration must be a number"),
    ("min_confidence", "1.1", "Min confidence must be between 0 and 1"),
    ("max_overlap", "2", "Max overlap must be between 0 and 1"),
    ("merge_gap_ms", "-1", "Merge gap must be >= 0"),
    ("fade_in_ms", "inf", "Fade in must be a finite number"),
    ("takes_per_pitch", "1.5", "Takes per pitch must be a whole number"),
    ("min_note", "H2", "Min note: invalid note"),
    ("min_note", "C5", "Min note must be <= Max note"),
    ("gate_threshold_db", "3", "Noise gate must be <= 0"),
    ("normalize_lufs", "1", "Target LUFS must be <= 0"),
    ("normalize_lufs", "", "Target LUFS must be a number"),
    ("max_gain_db", "-1", "Max gain must be >= 0"),
    ("comp_ratio", "0.5", "Compressor ratio must be >= 1"),
    ("comp_makeup_db", "x", "Compressor makeup gain must be a number"),
    ("skip_bend_cents", "-1", "Skip bends must be >= 0"),
    ("peak_ceiling_db", "0.1", "Peak ceiling must be <= 0"),
    ("ampeg_release_s", "-1", "Release time must be >= 0"),
])
def test_gui_validation(make_gui, tmp_path: Path, name, text, message):
    gui = make_gui()
    sf.write(str(tmp_path / "in.wav"), sine(261.63), 44100)
    gui.v_inputs.set(str(tmp_path))
    gui.panel.vars["max_note"].set("C4")
    gui.panel.vars[name].set(text)
    gui.run()
    assert not gui.running
    assert len(gui.errors) == 1 and gui.errors[0].startswith(message)


def test_note_limits_under_other_names(make_gui, monkeypatch):
    monkeypatch.setattr(settings_panel, "Settings", functools.partial(Settings, min_note=64))
    panel = make_gui().panel
    row, text, names = (panel.controls["min_note"][1], panel.vars["min_note"],
                        panel.vars["note_naming"])
    assert text.get() == row.default() == "E3"
    row.label.invoke()  # off
    names.set("standard")
    row.label.invoke()  # and on again
    assert text.get() == row.default() == "E4"
    assert panel.settings().min_note == 64

    # The arrows go on from any note, however it's written.
    names.set("ableton")
    for before, higher, lower in (("C0", "C#0", "B-1"), ("eb3", "E3", "D3"), ("60", "C#3", "B2"),
                                  ("G8", "G8", "F#8"), ("C-2", "C#-2", "C-2"),
                                  ("H1", "H1", "H1")):
        for change, after in (("<<Increment>>", higher), ("<<Decrement>>", lower)):
            text.set(before)
            row.field.event_generate(change)
            assert text.get() == after, before


def test_gui_error_in_switched_off_step_names_the_step(make_gui):
    gui = make_gui()
    gui.panel.vars["comp_ratio"].set("0")
    gui.panel.vars["compress"].set(False)
    with pytest.raises(ValueError, match="switch on Compression"):
        gui.panel.settings()


def test_problems_in_the_form(live_gui):
    gui = live_gui
    panel = gui.panel
    panel.vars["min_note"].set("H2")
    panel.vars["tail_ms"].set("-1")
    pump(gui, until=lambda: panel.problems)
    assert gui.info.title.get() == "Please check"
    assert gui.info.text.get().splitlines() == [
        "Min note: invalid note 'H2' (use MIDI 0-127 or e.g. C3, F#2, Bb4)",
        "Padding after must be >= 0"]
    fields = {name: panel.controls[name][1].field for name in ("min_note", "tail_ms", "fade_in_ms")}
    assert [field.instate(["invalid"]) for field in fields.values()] == [True, True, False]
    assert slices_of(gui) == [(60, 0.1), (64, 0.6)]  # the picture waits
    gui.run()  # leads to the first one
    assert panel.notebook.index("current") == 0 and len(gui.errors) == 1
    panel.vars["tail_ms"].set("5")
    panel.vars["min_note"].set("D3")
    settle(gui)
    assert not panel.problems and gui.info.text.get() == TIPS
    assert not any(field.instate(["invalid"]) for field in fields.values())
    assert slices_of(gui) == [(64, 0.6)]


def test_show_setting_goes_to_the_reason(live_gui):
    gui = live_gui
    gui.v_play.set(False)
    for source, tab, name in (((60, 1.1), "Slice", "takes_per_pitch"),
                              ((67, 1.6), "Detect", "min_confidence")):
        gui.select(gui.takes[source])
        gui.root.focus_force()
        gui.why_btn.invoke()
        gui.root.update()
        assert gui.panel.notebook.tab("current", "text") == tab
        assert gui.root.focus_get() is gui.panel.controls[name][1].field
        assert gui.info.text.get() == OPTIONS[name].info
    gui.select(gui.takes[60, 0.1])
    assert gui.why_btn.instate(["disabled"])


def test_every_setting_has_a_control_and_an_explanation(make_gui, monkeypatch):
    texts = []
    explain = InfoBox.explain
    monkeypatch.setattr(InfoBox, "explain", lambda self, widgets, title, text: (
        texts.append(text), explain(self, widgets, title, text)))
    gui = make_gui()
    names = {field.name for field in fields(Settings)} - {"dry_run"}
    assert set(OPTIONS) == names == set(gui.panel.controls)
    assert {option.info for option in OPTIONS.values()} < set(texts)
    # The window keeps its layout, whichever of them the Info box shows.
    gui.root.update()
    height = gui.panel.notebook.winfo_height()
    for text in texts:
        gui.info.show("Title", text)
        gui.root.update_idletasks()
        assert gui.panel.notebook.winfo_height() == height, text
