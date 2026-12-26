import csv
import json
from pathlib import Path

from helpers import make_take, sine
from pitch_splitter import SCHEMA_VERSION, __version__
from pitch_splitter.export import (
    CSV_COLUMNS,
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
