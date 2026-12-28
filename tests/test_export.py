import csv
import json
from pathlib import Path

import pytest

from helpers import make_take, sine
from pitch_splitter import SCHEMA_VERSION, __version__
from pitch_splitter.export import (
    CSV_COLUMNS,
    describe_instrument,
    key_zones,
    unique_output_dir,
    write_metadata_csv,
    write_sampler_map,
    write_sfz,
)


def test_unique_output_dir(tmp_path: Path):
    d1 = unique_output_dir(tmp_path, "song")
    assert d1 == tmp_path / "song_slices"
    d1.mkdir()
    d2 = unique_output_dir(tmp_path, "song")
    assert d2 == tmp_path / "song_slices_2"
    d2.mkdir()
    d3 = unique_output_dir(tmp_path, "song")
    assert d3 == tmp_path / "song_slices_3"


def test_key_zones_spread_and_root():
    assert key_zones([60, 61], "spread") == {60: (48, 60), 61: (61, 73)}
    assert key_zones([60, 64, 67], "root") == {60: (60, 60), 64: (64, 64), 67: (67, 67)}
    assert key_zones([2, 125], "spread") == {2: (0, 63), 125: (64, 127)}


def test_round_robin_lookup_at_zone_edges_and_outside_zones():
    first = make_take(60, 0, sine(261.63))
    first.take_rank = 1
    first.filename = "060_C3_001.wav"
    second = make_take(60, 22050, sine(261.63, amp=0.5))
    second.take_rank = 2
    second.filename = "060_C3_002.wav"
    other = make_take(64, 44100, sine(329.63))
    other.take_rank = 1
    other.filename = "064_E3_001.wav"

    instrument = describe_instrument([second, other, first], "spread", "round-robin")
    assert [take.filename for take in instrument.slices_for(48)] == [
        "060_C3_001.wav", "060_C3_002.wav"]
    assert [take.filename for take in instrument.slices_for(62, velocity=127)] == [
        "060_C3_001.wav", "060_C3_002.wav"]
    assert [take.filename for take in instrument.slices_for(63)] == ["064_E3_001.wav"]
    assert [take.filename for take in instrument.slices_for(76)] == ["064_E3_001.wav"]
    assert instrument.slices_for(47) == []
    assert instrument.slices_for(77) == []


def test_velocity_lookup_at_layer_edges_and_outside_zones():
    soft = make_take(60, 0, sine(261.63, amp=0.2))
    soft.take_rank = 1
    soft.filename = "060_C3_soft.wav"
    mid = make_take(60, 22050, sine(261.63, amp=0.5))
    mid.take_rank = 2
    mid.filename = "060_C3_mid.wav"
    loud = make_take(60, 44100, sine(261.63, amp=0.9))
    loud.take_rank = 3
    loud.filename = "060_C3_loud.wav"

    instrument = describe_instrument([loud, soft, mid], "root", "velocity")
    assert [take.filename for take in instrument.slices_for(60, 1)] == [
        "060_C3_soft.wav"]
    assert [take.filename for take in instrument.slices_for(60, 42)] == [
        "060_C3_soft.wav"]
    assert [take.filename for take in instrument.slices_for(60, 43)] == [
        "060_C3_mid.wav"]
    assert [take.filename for take in instrument.slices_for(60, 84)] == [
        "060_C3_mid.wav"]
    assert [take.filename for take in instrument.slices_for(60, 85)] == [
        "060_C3_loud.wav"]
    assert [take.filename for take in instrument.slices_for(60, 127)] == [
        "060_C3_loud.wav"]
    assert instrument.slices_for(59, 127) == []
    assert instrument.slices_for(61, 127) == []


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

    sfz_path, map_path = tmp_path / "demo.sfz", tmp_path / "sampler_map.json"
    write_sfz(sfz_path, [t2, t1], "spread")
    write_sampler_map(map_path, [t2, t1], sr, "spread", "demo.wav")
    # Plain form: one opcode per line, CRLF, no comments/<control>/default_path
    assert sfz_path.read_bytes().decode("ascii").split("\r\n") == [
        "<group>", "lokey=48", "hikey=72", "pitch_keycenter=60", "ampeg_release=0.05",
        "seq_length=2",
        "<region>", "sample=060_C3_001.wav", "seq_position=1",
        "<region>", "sample=060_C3_002.wav", "seq_position=2",
        "",
    ]

    data = json.loads(map_path.read_text(encoding="utf-8"))
    assert data["version"] == __version__
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["zones"][0]["round_robin"][0]["sample"] == "060_C3_001.wav"

    csv_path = tmp_path / "metadata.csv"
    write_metadata_csv(csv_path, [{
        "filename": t1.filename, "midi_note": 60, "note_name": "C3",
        "start_time_s": 0.0, "end_time_s": 0.5, "duration_s": 0.5,
        "confidence": 0.8, "take_rank": 1, "takes_at_pitch": 2,
        "score": 1.0, "rms_db": -9.03, "peak_db": -6.02,
    }])
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == CSV_COLUMNS
    assert rows[1][0] == "060_C3_001.wav"


def test_velocity_layer_export_and_ampeg_release(tmp_path: Path):
    sr = 44100
    soft = make_take(60, 0, sine(261.63, amp=0.2), confidence=0.9)
    soft.take_rank = 1
    soft.filename = "060_C3_001.wav"
    mid = make_take(60, 22050, sine(261.63, amp=0.5), confidence=0.8)
    mid.take_rank = 2
    mid.filename = "060_C3_002.wav"
    loud = make_take(60, 44100, sine(261.63, amp=0.9), confidence=0.7)
    loud.take_rank = 3
    loud.filename = "060_C3_003.wav"

    sfz_path, map_path = tmp_path / "vel.sfz", tmp_path / "sampler_map.json"
    takes = [loud, soft, mid]
    write_sfz(sfz_path, takes, "root", export_mode="velocity", ampeg_release_s=0.25)
    write_sampler_map(map_path, takes, sr, "root", "vel.wav",
                         export_mode="velocity", ampeg_release_s=0.25)
    sfz = sfz_path.read_text(encoding="utf-8")  # universal newlines: CRLF -> LF
    assert "ampeg_release=0.25" in sfz
    assert "seq_length=" not in sfz
    assert "sample=060_C3_001.wav\nlovel=1\nhivel=42" in sfz
    assert "sample=060_C3_002.wav\nlovel=43\nhivel=84" in sfz
    assert "sample=060_C3_003.wav\nlovel=85\nhivel=127" in sfz

    data = json.loads(map_path.read_text(encoding="utf-8"))
    assert data["export_mode"] == "velocity"
    assert data["ampeg_release_s"] == 0.25
    assert data["zones"][0]["velocity_layer_count"] == 3


@pytest.mark.parametrize("zone_mode", ["root", "spread"])
@pytest.mark.parametrize("export_mode", ["round-robin", "velocity"])
def test_instrument_exports_are_pinned(tmp_path: Path, zone_mode: str, export_mode: str):
    first = make_take(60, 0, sine(261.63, amp=0.2))
    first.take_rank = 1
    first.takes_at_pitch = 3
    first.score = 0.9
    first.confidence = 0.8
    first.overlap_ratio = 0.1
    first.filename = "060_C3_001.wav"
    second = make_take(60, 22050, sine(261.63, amp=0.5))
    second.take_rank = 2
    second.takes_at_pitch = 3
    second.score = 0.7
    second.confidence = 0.7
    second.overlap_ratio = 0.2
    second.filename = "060_C3_002.wav"
    third = make_take(60, 44100, sine(261.63, amp=0.9))
    third.take_rank = 3
    third.takes_at_pitch = 3
    third.score = 0.5
    third.confidence = 0.6
    third.overlap_ratio = 0.3
    third.filename = "060_C3_003.wav"
    filled = make_take(64, 66150, sine(329.63, amp=0.7))
    filled.take_rank = 1
    filled.takes_at_pitch = 1
    filled.score = 0.4
    filled.confidence = 0.5
    filled.overlap_ratio = 0.4
    filled.filename = "064_E3_001.wav"
    filled.shift = 2
    filled.filled_from = "062_D3"

    takes = [third, filled, first, second]
    sfz_path = tmp_path / "demo.sfz"
    map_path = tmp_path / "sampler_map.json"
    write_sfz(sfz_path, takes, zone_mode, export_mode=export_mode)
    write_sampler_map(map_path, takes, 44100, zone_mode, "demo.wav",
                      export_mode=export_mode, naming="ableton")

    if zone_mode == "root":
        sixty_lo, sixty_hi = 60, 60
        sixty_four_lo, sixty_four_hi = 64, 64
    else:
        sixty_lo, sixty_hi = 48, 62
        sixty_four_lo, sixty_four_hi = 63, 76

    if export_mode == "round-robin":
        sfz_lines = [
            "<group>", f"lokey={sixty_lo}", f"hikey={sixty_hi}",
            "pitch_keycenter=60", "ampeg_release=0.05", "seq_length=3",
            "<region>", "sample=060_C3_001.wav", "seq_position=1",
            "<region>", "sample=060_C3_002.wav", "seq_position=2",
            "<region>", "sample=060_C3_003.wav", "seq_position=3",
            "<group>", f"lokey={sixty_four_lo}", f"hikey={sixty_four_hi}",
            "pitch_keycenter=64", "ampeg_release=0.05",
            "<region>", "sample=064_E3_001.wav",
        ]
        sixty_entries = [
            {"sample": "060_C3_001.wav", "take_rank": 1, "score": 0.9,
             "confidence": 0.8, "overlap_ratio": 0.1, "seq_position": 1},
            {"sample": "060_C3_002.wav", "take_rank": 2, "score": 0.7,
             "confidence": 0.7, "overlap_ratio": 0.2, "seq_position": 2},
            {"sample": "060_C3_003.wav", "take_rank": 3, "score": 0.5,
             "confidence": 0.6, "overlap_ratio": 0.3, "seq_position": 3},
        ]
        sixty_four_entries = [
            {"sample": "064_E3_001.wav", "take_rank": 1, "score": 0.4,
             "confidence": 0.5, "overlap_ratio": 0.4,
             "filled_from": "062_D3", "fill_shift_semitones": 2, "seq_position": 1},
        ]
        prefix_count = "round_robin_count"
        prefix_entries = "round_robin"
    else:
        sfz_lines = [
            "<group>", f"lokey={sixty_lo}", f"hikey={sixty_hi}",
            "pitch_keycenter=60", "ampeg_release=0.05",
            "<region>", "sample=060_C3_001.wav", "lovel=1", "hivel=42",
            "<region>", "sample=060_C3_002.wav", "lovel=43", "hivel=84",
            "<region>", "sample=060_C3_003.wav", "lovel=85", "hivel=127",
            "<group>", f"lokey={sixty_four_lo}", f"hikey={sixty_four_hi}",
            "pitch_keycenter=64", "ampeg_release=0.05",
            "<region>", "sample=064_E3_001.wav", "lovel=1", "hivel=127",
        ]
        sixty_entries = [
            {"sample": "060_C3_001.wav", "take_rank": 1, "score": 0.9,
             "confidence": 0.8, "overlap_ratio": 0.1, "lovel": 1, "hivel": 42},
            {"sample": "060_C3_002.wav", "take_rank": 2, "score": 0.7,
             "confidence": 0.7, "overlap_ratio": 0.2, "lovel": 43, "hivel": 84},
            {"sample": "060_C3_003.wav", "take_rank": 3, "score": 0.5,
             "confidence": 0.6, "overlap_ratio": 0.3, "lovel": 85, "hivel": 127},
        ]
        sixty_four_entries = [
            {"sample": "064_E3_001.wav", "take_rank": 1, "score": 0.4,
             "confidence": 0.5, "overlap_ratio": 0.4,
             "filled_from": "062_D3", "fill_shift_semitones": 2,
             "lovel": 1, "hivel": 127},
        ]
        prefix_count = "velocity_layer_count"
        prefix_entries = "velocity_layers"

    sfz_expected = "".join(f"{line}\r\n" for line in sfz_lines).encode("ascii")
    assert sfz_path.read_bytes() == sfz_expected

    map_expected = {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "source": "demo.wav",
        "sample_rate": 44100,
        "zone_mode": zone_mode,
        "export_mode": export_mode,
        "ampeg_release_s": 0.05,
        "note_naming": "Ableton (MIDI 60 = C3)",
        "zones": [
            {
                "root_note": 60,
                "root_name": "C3",
                "lokey": sixty_lo,
                "hikey": sixty_hi,
                "export_mode": export_mode,
                prefix_count: 3,
                prefix_entries: sixty_entries,
            },
            {
                "root_note": 64,
                "root_name": "E3",
                "lokey": sixty_four_lo,
                "hikey": sixty_four_hi,
                "export_mode": export_mode,
                prefix_count: 1,
                prefix_entries: sixty_four_entries,
            },
        ],
    }
    map_expected_bytes = (json.dumps(map_expected, indent=2) + "\n").encode("utf-8")
    assert map_path.read_bytes() == map_expected_bytes
