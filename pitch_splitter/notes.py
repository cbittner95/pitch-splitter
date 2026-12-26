"""Names of notes and keys."""

import re

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NOTE_OFFSETS = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "FB": 4,
    "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9,
    "A#": 10, "BB": 10, "B": 11, "CB": 11, "B#": 0,
}


def midi_to_note_name(midi: int, naming: str = "ableton") -> str:
    """MIDI note number -> note name with sharps. ableton: MIDI 60 = C3;
    standard (scientific pitch notation): MIDI 60 = C4."""
    octave = midi // 12 - (2 if naming == "ableton" else 1)
    return f"{NOTE_NAMES[midi % 12]}{octave}"


def midi_to_ableton_name(midi: int) -> str:
    """MIDI note number -> Ableton-style name, where MIDI 60 = C3 (sharps only)."""
    return midi_to_note_name(midi, "ableton")


def parse_note_name(value: str, naming: str = "ableton") -> int:
    """Parse a MIDI note number ('60') or note name ('C3', 'F#2', 'Bb4').

    Octaves follow `naming`: MIDI 60 is C3 for ableton, C4 for standard."""
    text = value.strip()
    if re.fullmatch(r"-?\d+", text):
        midi = int(text)
    else:
        match = re.fullmatch(r"([A-Ga-g][#bB]?)(-?\d+)", text)
        if not match:
            raise ValueError(f"invalid note {value!r} (use MIDI 0-127 or e.g. C3, F#2, Bb4)")
        name = match.group(1).upper()
        if name not in _NOTE_OFFSETS:
            raise ValueError(f"invalid note name {value!r}")
        octave = int(match.group(2))
        midi = (octave + (2 if naming == "ableton" else 1)) * 12 + _NOTE_OFFSETS[name]
    if not 0 <= midi <= 127:
        raise ValueError(f"note {value!r} (MIDI {midi}) is outside 0-127")
    return midi


# Roughly how much of a piece in C major or C minor sounds on each pitch class, C to B
KEY_PROFILES = {
    "major": (.238, .006, .111, .006, .137, .094, .016, .214, .009, .080, .008, .081),
    "minor": (.220, .006, .104, .123, .019, .103, .012, .214, .062, .022, .061, .052),
}
KEY_TONICS = {
    "major": ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"),
    "minor": ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"),
}


def estimate_key(
    events: list[tuple[float, float, int, float, float | None]],
) -> tuple[list[str], bool]:
    """The two keys that fit the notes best (such as ["G minor", "Bb major"]) and
    whether the first is a clear winner. No keys if the notes favor none."""
    sounding = np.zeros(12)  # per pitch class: seconds, weighted by confidence
    for start, end, pitch, conf, *_rest in events:
        sounding[pitch % 12] += (end - start) * conf
    if np.ptp(sounding) == 0:
        return [], False
    fits = sorted(((float(np.corrcoef(np.roll(profile, tonic), sounding)[0, 1]),
                    f"{KEY_TONICS[mode][tonic]} {mode}")
                   for mode, profile in KEY_PROFILES.items() for tonic in range(12)), reverse=True)
    (best, key), (second, runner_up) = fits[:2]
    return [key, runner_up], len(events) >= 8 and best >= 0.7 and best - second >= 0.1
