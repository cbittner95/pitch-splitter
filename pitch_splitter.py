#!/usr/bin/env python3
"""
pitch_splitter.py - Detect polyphonic notes in an audio clip with basic-pitch
and slice the clip into one 24-bit WAV sample per note, named for Ableton.

Install (use Python 3.10 or 3.11; basic-pitch's TensorFlow pin does not
support 3.13):
    pip install basic-pitch soundfile "numpy<2" "setuptools<81"

Why the pins: basic-pitch installs TensorFlow 2.14, which crashes on import
with NumPy 2.x, and its `resampy` dependency still imports `pkg_resources`,
which setuptools 81+ no longer provides.

(tkinter ships with the python.org installers for macOS and Windows. On
Debian/Ubuntu Linux you may also need:  sudo apt install python3-tk)

Usage:
    python pitch_splitter.py
Pick an input file, then a parent output folder, in the dialogs that open.
"""

# ---------------------------------------------------------------------------
# Configuration: edit these to taste
# ---------------------------------------------------------------------------
MIN_NOTE_DURATION_S = 0.15  # drop notes shorter than this (seconds)
MIN_CONFIDENCE = 0.3        # drop notes whose basic-pitch amplitude is below this (0-1)
PAD_MS = 5.0                # pre-roll before the onset and tail after the offset (ms)
FADE_MS = 5.0               # linear fade-in / fade-out length (ms) to prevent clicks
OUTPUT_SUBTYPE = "PCM_24"   # uncompressed 24-bit PCM WAV
# ---------------------------------------------------------------------------

import csv
import sys
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import tkinter as tk
from tkinter import filedialog, messagebox

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
AUDIO_FILETYPES = [
    ("Audio files", "*.wav *.WAV *.aif *.aiff *.AIF *.AIFF *.flac *.FLAC"),
    ("WAV", "*.wav *.WAV"),
    ("AIFF", "*.aif *.aiff *.AIF *.AIFF"),
    ("FLAC", "*.flac *.FLAC"),
    ("All files", "*.*"),
]


def midi_to_ableton_name(midi: int) -> str:
    """MIDI note number -> Ableton-style name, where MIDI 60 = C3 (sharps only)."""
    octave = midi // 12 - 2
    return f"{NOTE_NAMES[midi % 12]}{octave}"


def unique_output_dir(parent: Path, stem: str) -> Path:
    """Return parent/<stem>_slices, or <stem>_slices_2, _3, ... if it already exists."""
    candidate = parent / f"{stem}_slices"
    n = 2
    while candidate.exists():
        candidate = parent / f"{stem}_slices_{n}"
        n += 1
    return candidate


def apply_fades(segment: np.ndarray, fade_len: int) -> np.ndarray:
    """Apply a linear fade-in and fade-out of fade_len samples (in place on a copy)."""
    segment = segment.copy()
    n = segment.shape[0]
    fade_len = min(fade_len, n // 2)
    if fade_len <= 0:
        return segment
    ramp = np.linspace(0.0, 1.0, fade_len, dtype=segment.dtype)
    if segment.ndim == 2:
        ramp = ramp[:, np.newaxis]  # broadcast across channels
    segment[:fade_len] *= ramp
    segment[n - fade_len:] *= ramp[::-1]
    return segment


def detect_notes(audio_path: Path):
    """Run basic-pitch and return its note events.

    Each event is (start_s, end_s, midi_pitch, amplitude, pitch_bends).
    Imported lazily because loading the model is slow.
    """
    from basic_pitch.inference import predict

    _model_output, _midi_data, note_events = predict(str(audio_path))
    return note_events


def process(input_path: Path, parent_dir: Path) -> tuple[Path, int, int]:
    print(f"Input file:    {input_path}")

    # always_2d keeps the shape (frames, channels) for both mono and stereo.
    audio, sr = sf.read(str(input_path), dtype="float32", always_2d=True)
    total_frames, channels = audio.shape
    print(f"Audio:         {sr} Hz, {channels} channel(s), {total_frames / sr:.2f} s")

    print("Running basic-pitch note detection (this can take a moment)...")
    note_events = detect_notes(input_path)
    print(f"Notes detected: {len(note_events)}")

    kept = [
        (float(start), float(end), int(pitch), float(amp))
        for start, end, pitch, amp, *_ in note_events
        if (end - start) >= MIN_NOTE_DURATION_S and amp >= MIN_CONFIDENCE
    ]
    # Sort by pitch, then by time, so slice indices follow the browser order.
    kept.sort(key=lambda n: (n[2], n[0]))
    print(
        f"Notes kept:    {len(kept)} "
        f"(min duration {MIN_NOTE_DURATION_S}s, min confidence {MIN_CONFIDENCE})"
    )

    out_dir = unique_output_dir(parent_dir, input_path.stem)
    out_dir.mkdir(parents=True)

    pad = int(round(PAD_MS / 1000.0 * sr))
    fade_len = int(round(FADE_MS / 1000.0 * sr))
    rows = []

    for idx, (start_s, end_s, pitch, conf) in enumerate(kept, start=1):
        # NOTE: this slices the ORIGINAL mixed waveform. basic-pitch tells us
        # *when* each note sounds, but it does not separate sources, so any
        # other notes overlapping this time window (chords, bass, drums, reverb
        # tails, ...) will still be audible in the slice.
        start_frame = max(0, int(round(start_s * sr)) - pad)
        end_frame = min(total_frames, int(round(end_s * sr)) + pad)
        if end_frame <= start_frame:
            continue

        segment = apply_fades(audio[start_frame:end_frame], fade_len)
        if channels == 1:
            segment = segment[:, 0]  # write mono files as mono

        name = midi_to_ableton_name(pitch)
        filename = f"{pitch:03d}_{name}_{idx:03d}.wav"
        sf.write(str(out_dir / filename), segment, sr, subtype=OUTPUT_SUBTYPE)

        slice_start = start_frame / sr
        slice_end = end_frame / sr
        rows.append([
            filename, pitch, name,
            f"{slice_start:.4f}", f"{slice_end:.4f}",
            f"{slice_end - slice_start:.4f}", f"{conf:.4f}",
        ])
        print(f"  [{idx:3d}/{len(kept)}] {filename}")

    with open(out_dir / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "midi_note", "note_name",
            "start_time_s", "end_time_s", "duration_s", "confidence",
        ])
        writer.writerows(rows)

    print(f"Output folder: {out_dir}")
    return out_dir, len(note_events), len(rows)


def main() -> int:
    root = tk.Tk()
    root.withdraw()  # hide the empty main window; only the dialogs show
    root.attributes("-topmost", True)  # bring the dialogs to the front
    root.update()

    try:
        input_file = filedialog.askopenfilename(
            parent=root, title="Choose an audio file to split",
            filetypes=AUDIO_FILETYPES,
        )
        if not input_file:
            print("No input file chosen. Exiting.")
            return 0

        output_parent = filedialog.askdirectory(
            parent=root, title="Choose a folder for the slices",
            mustexist=True,
        )
        if not output_parent:
            print("No output folder chosen. Exiting.")
            return 0

        try:
            out_dir, detected, written = process(Path(input_file), Path(output_parent))
        except Exception as exc:  # report any failure in a dialog too
            traceback.print_exc()
            messagebox.showerror(
                "Pitch Splitter: error", f"{type(exc).__name__}: {exc}", parent=root
            )
            return 1

        messagebox.showinfo(
            "Pitch Splitter: done",
            f"Detected {detected} notes, wrote {written} slices to:\n\n{out_dir}",
            parent=root,
        )
        return 0
    finally:
        root.destroy()


if __name__ == "__main__":
    sys.exit(main())
