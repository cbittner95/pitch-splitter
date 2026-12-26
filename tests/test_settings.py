import importlib.util
import json
import re
import shutil
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest

from helpers import CUSTOM, cli_settings
from pitch_splitter import config
from pitch_splitter.cli import build_parser
from pitch_splitter.settings import (
    OPTIONS,
    RAW_SETTINGS,
    TOOLS,
    Settings,
    ToolMissing,
    drop_unavailable_steps,
    flag_label,
    is_off,
    settings_from_dict,
)


def test_drop_unavailable_steps_checks_librosa_and_rubberband(monkeypatch):
    def fake_find_spec(name: str):
        return None if name in ("pyloudnorm", "librosa") else importlib.util.find_spec(name)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)

    s = Settings(normalize_lufs=-18.0, pitch_correct=True)
    warnings = drop_unavailable_steps(s)
    assert s.normalize_lufs is None
    assert s.pitch_correct is False
    assert len(warnings) == 2
    assert "pyloudnorm" in warnings[0]
    assert "librosa" in warnings[1]
    assert "rubberband" in warnings[1].lower() or "Rubber Band" in warnings[1]

    s_explicit = Settings(pitch_correct=True)
    with pytest.raises(ToolMissing, match="librosa"):
        drop_unavailable_steps(s_explicit, explicit={"pitch_correct"})


def test_settings_from_dict():
    d = Settings()
    for f in fields(Settings):
        if f.name != "dry_run":
            assert getattr(CUSTOM, f.name) != getattr(d, f.name), f"{f.name} in helpers.py"
    for s in (d, CUSTOM):
        assert settings_from_dict(json.loads(json.dumps(asdict(s)))) == s
    assert settings_from_dict({"nope": 1, "dry_run": True, "comp_ratio": 3}) == replace(
        d, comp_ratio=3.0)
    assert settings_from_dict({"min_note": "C4", "note_naming": "standard"}).min_note == 60
    assert settings_from_dict({"fill_low": "C4"}).fill_low == 72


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
    ({"fill_low": 61, "fill_high": 60}, "Fill from must be <= Fill to"),
])
def test_settings_from_dict_rejects_bad_values(data, message):
    with pytest.raises(ValueError, match=message):
        settings_from_dict(data)


def test_every_setting_has_a_complete_entry_and_a_flag():
    names = {f.name for f in fields(Settings)} - {"dry_run"}
    flags = {action.dest: action for action in build_parser()._actions}
    assert set(OPTIONS) == names < set(flags)
    readme = (Path(__file__).parents[1] / "README.md").read_text("utf-8")
    for name, option in OPTIONS.items():
        assert option.info and flags[name].help and "{" not in flags[name].help, name
        assert re.search(rf"^\| [^|]*`{flag_label(name)}[` ]", readme, flags=re.M), name
        # --raw switches off every step that has options
        assert not option.part_of or is_off(RAW_SETTINGS.get(option.part_of, 0)), name
        assert set(option.needs) <= set(TOOLS), name
        assert bool(option.choices) == (option.kind is str), name
        assert bool(option.slider) == (option.kind not in (bool, str)), name
        if option.slider and name != "normalize_lufs":  # which has a tick box to switch it off
            assert bool(option.slider.off) == isinstance(None, option.kind), name


def test_constants_reach_the_command_line(tmp_path: Path, monkeypatch):
    """The CLI used to ignore MIN_NOTE, MAX_OVERLAP, TRUE_PEAK, WRITE_SFZ and others."""
    copy = tmp_path / "edited_splitter"
    shutil.copytree(Path(config.__file__).parent, copy,
                    ignore=shutil.ignore_patterns("__pycache__"))
    constants = dict(re.findall(r"^    (\w+): .* = option\(\s+config\.([A-Z_]+),",
                                (copy / "settings.py").read_text("utf-8"), flags=re.M))
    assert set(constants) == {f.name for f in fields(Settings)} - {"dry_run"}
    values = {**asdict(CUSTOM), "min_note": "C-1", "max_note": "F#4"}  # CUSTOM's, as names
    source = (copy / "config.py").read_text("utf-8")
    for name, constant in constants.items():
        source, count = re.subn(rf"^{constant} = (\"[^\"]*\"|\S+)",
                                f"{constant} = {values[name]!r}", source, flags=re.M)
        assert count == 1, constant
    (copy / "config.py").write_text(source, "utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    edited = importlib.import_module("edited_splitter.cli")

    expected = asdict(CUSTOM)
    assert asdict(edited.Settings()) == expected
    s, warnings = cli_settings("--dry-run", module=edited)
    assert asdict(s) == {**expected, "dry_run": True} and warnings == []
