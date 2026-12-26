import pytest

from helpers import notes_of
from pitch_splitter.notes import estimate_key, midi_to_ableton_name, parse_note_name


def test_midi_to_ableton_name():
    assert midi_to_ableton_name(60) == "C3"
    assert midi_to_ableton_name(61) == "C#3"
    assert midi_to_ableton_name(69) == "A3"
    assert midi_to_ableton_name(0) == "C-2"
    assert midi_to_ableton_name(127) == "G8"


def test_parse_note_name():
    assert parse_note_name("60") == 60
    assert parse_note_name("C3") == 60
    assert parse_note_name("c#3") == 61
    assert parse_note_name("Db3") == 61
    assert parse_note_name("Bb4") == 82
    assert parse_note_name("C-2") == 0
    assert parse_note_name("G8") == 127
    for bad in ("H3", "128", "-1", "C9", "nope"):
        with pytest.raises(ValueError):
            parse_note_name(bad)


def test_estimate_key():
    major_scale = [0, 2, 4, 5, 7, 9, 11, 12]
    for tonic, name in ((60, "C major"), (66, "F# major"), (58, "Bb major")):
        keys, clear = estimate_key(notes_of(*(tonic + step for step in major_scale)))
        assert keys[0] == name and clear
    # i iv V i in F# minor, with the raised seventh
    chords = (54, 57, 61), (59, 62, 66), (61, 65, 68), (54, 57, 61, 66)
    keys, clear = estimate_key(notes_of(*(p for chord in chords for p in chord)))
    assert keys[0] == "F# minor" and clear

    keys, clear = estimate_key(notes_of(60, 64, 67))  # one chord isn't a key
    assert keys[0] == "C major" and not clear
    assert not estimate_key(notes_of(60, 61, 62, 63, 66, 67, 68, 69))[1]
    for nothing_to_go_on in ([], notes_of(*range(60, 72)), [(1.0, 1.0, 60, 0.9, None)] * 9):
        assert estimate_key(nothing_to_go_on) == ([], False)
