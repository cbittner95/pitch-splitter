import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest
import soundfile as sf

from helpers import CUSTOM, pump, settle, sine, slices_of
from pitch_splitter.gui.note_map import LEFT_OUT_AS
from pitch_splitter.gui.texts import HELP
from pitch_splitter.gui.window import SOUND_SETTINGS, STARTING_POINTS, PitchSplitterGUI
from pitch_splitter.settings import Settings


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
    assert gui.settings_from_form() == Settings()
    preset = tmp_path / "preset.json"
    choose(monkeypatch, gui, preset)
    gui._fill_form(settings)
    assert gui.settings_from_form() == settings
    gui.save_preset()
    assert json.loads(preset.read_text("utf-8")) == asdict(settings)
    gui.reset_defaults()
    assert gui.settings_from_form() == Settings()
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


def test_presets(live_gui, tmp_path: Path, monkeypatch):
    gui = live_gui
    for name, changes in STARTING_POINTS.items():
        gui._start_from(name)
        settle(gui)
        assert gui.settings_from_form() == Settings(**changes)
        assert gui.v_preset.get() == f"Preset: {name}"
    gui.v_takes.set("7")
    settle(gui)
    assert gui.v_preset.get() == "Preset: Every take, untouched (changed)"
    choose(monkeypatch, gui, tmp_path / "seven.json")
    gui.save_preset()
    settle(gui)
    assert gui.v_preset.get() == "Preset: seven"
    gui.reset_defaults()
    gui.load_preset()
    settle(gui)
    assert gui.v_preset.get() == "Preset: seven" and gui.v_takes.get() == "7"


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


def test_problems_in_the_form(live_gui):
    gui = live_gui
    gui.v_min_note.set("H2")
    gui.v_tail.set("-1")
    pump(gui, until=lambda: gui.problems)
    assert gui.v_info_title.get() == "Please check"
    assert gui.v_info.get().splitlines() == [
        "Min note: invalid note 'H2' (use MIDI 0-127 or e.g. C3, F#2, Bb4)",
        "Padding after must be >= 0"]
    fields = {name: gui.controls[name][1].field for name in ("min_note", "tail_ms", "fade_in_ms")}
    assert [field.instate(["invalid"]) for field in fields.values()] == [True, True, False]
    assert slices_of(gui) == [(60, 0.1), (64, 0.6)]  # the picture waits
    gui.run()  # leads to the first one
    assert gui.notebook.index("current") == 0 and len(gui.errors) == 1
    gui.v_tail.set("5")
    gui.v_min_note.set("D3")
    settle(gui)
    assert not gui.problems and gui.v_info.get() == gui.TIPS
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
        assert gui.notebook.tab("current", "text") == tab
        assert gui.root.focus_get() is gui.controls[name][1].field
        assert gui.v_info.get() == HELP[name]
    gui.select(gui.takes[60, 0.1])
    assert gui.why_btn.instate(["disabled"])


def test_every_setting_has_a_control_and_an_explanation(make_gui, monkeypatch):
    texts = []
    explain = PitchSplitterGUI._explain
    monkeypatch.setattr(PitchSplitterGUI, "_explain", lambda self, widgets, title, text: (
        texts.append(text), explain(self, widgets, title, text)))
    gui = make_gui()
    names = {field.name for field in fields(Settings)} - {"dry_run"}
    assert set(HELP) == names == set(gui.controls) and set(HELP.values()) < set(texts)
    assert SOUND_SETTINGS < names | {"dry_run"} and set(LEFT_OUT_AS) < names
    # The window keeps its layout, whichever of them the Info box shows.
    gui.root.update()
    height = gui.notebook.winfo_height()
    for text in texts:
        gui._info("Title", text)
        gui.root.update_idletasks()
        assert gui.notebook.winfo_height() == height, text
