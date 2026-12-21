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
Debian/Ubuntu Linux you may also need:  sudo apt install python3-tk.
tkinter is only needed for dialog mode.)

Usage:
    Dialog mode (needs a display):
        python pitch_splitter.py
    Pick an input file, then a parent output folder, in the dialogs that open.

    Command-line mode (no dialogs, no display, no tkinter needed):
        python pitch_splitter.py INPUT.wav [-o OUTPUT_PARENT_DIR] [options]
        python pitch_splitter.py INPUT.wav -o out --json   # machine-readable summary
    See `python pitch_splitter.py --help` for every option.
"""

# ---------------------------------------------------------------------------
# Configuration: edit these to taste (command-line flags override them)
# ---------------------------------------------------------------------------
MIN_NOTE_DURATION_S = 0.15  # drop notes shorter than this (seconds)
MIN_CONFIDENCE = 0.3        # drop notes whose basic-pitch amplitude is below this (0-1)
PRE_ROLL_MS = 5.0           # padding kept before each detected onset (ms)
TAIL_MS = 5.0               # padding kept after each detected offset (ms)
FADE_MS = 5.0               # linear fade-in / fade-out length (ms) to prevent clicks
OUTPUT_SUBTYPE = "PCM_24"   # uncompressed 24-bit PCM WAV
# ---------------------------------------------------------------------------

import argparse
import contextlib
import csv
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

# Quiet TensorFlow's startup chatter (set before basic-pitch imports it).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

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


def process(
    input_path: Path,
    parent_dir: Path,
    min_duration_s: float = MIN_NOTE_DURATION_S,
    min_confidence: float = MIN_CONFIDENCE,
    pre_roll_ms: float = PRE_ROLL_MS,
    tail_ms: float = TAIL_MS,
    fade_ms: float = FADE_MS,
) -> dict:
    """Detect notes in input_path and write slices to a new folder in parent_dir.

    Returns a summary dict (output folder, counts, settings, and one entry per slice).
    """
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
        if (end - start) >= min_duration_s and amp >= min_confidence
    ]
    # Sort by pitch, then by time, so slice indices follow the browser order.
    kept.sort(key=lambda n: (n[2], n[0]))
    print(
        f"Notes kept:    {len(kept)} "
        f"(min duration {min_duration_s}s, min confidence {min_confidence})"
    )

    parent_dir.mkdir(parents=True, exist_ok=True)
    out_dir = unique_output_dir(parent_dir, input_path.stem)
    out_dir.mkdir()

    pre = int(round(pre_roll_ms / 1000.0 * sr))
    tail = int(round(tail_ms / 1000.0 * sr))
    fade_len = int(round(fade_ms / 1000.0 * sr))
    slices = []

    for idx, (start_s, end_s, pitch, conf) in enumerate(kept, start=1):
        # NOTE: this slices the ORIGINAL mixed waveform. basic-pitch tells us
        # *when* each note sounds, but it does not separate sources, so any
        # other notes overlapping this time window (chords, bass, drums, reverb
        # tails, ...) will still be audible in the slice.
        start_frame = max(0, int(round(start_s * sr)) - pre)
        end_frame = min(total_frames, int(round(end_s * sr)) + tail)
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
        slices.append({
            "filename": filename,
            "midi_note": pitch,
            "note_name": name,
            "start_time_s": round(slice_start, 4),
            "end_time_s": round(slice_end, 4),
            "duration_s": round(slice_end - slice_start, 4),
            "confidence": round(conf, 4),
        })
        print(f"  [{idx:3d}/{len(kept)}] {filename}")

    with open(out_dir / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "midi_note", "note_name",
            "start_time_s", "end_time_s", "duration_s", "confidence",
        ])
        for s in slices:
            writer.writerow([
                s["filename"], s["midi_note"], s["note_name"],
                f"{s['start_time_s']:.4f}", f"{s['end_time_s']:.4f}",
                f"{s['duration_s']:.4f}", f"{s['confidence']:.4f}",
            ])

    print(f"Output folder: {out_dir}")
    return {
        "input_file": str(input_path),
        "output_dir": str(out_dir),
        "metadata_csv": str(out_dir / "metadata.csv"),
        "sample_rate": sr,
        "channels": channels,
        "notes_detected": len(note_events),
        "notes_kept": len(slices),
        "settings": {
            "min_duration_s": min_duration_s,
            "min_confidence": min_confidence,
            "pre_roll_ms": pre_roll_ms,
            "tail_ms": tail_ms,
            "fade_ms": fade_ms,
        },
        "slices": slices,
    }


# ---------------------------------------------------------------------------
# Command-line mode
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Detect notes with basic-pitch and slice an audio file into one "
            "24-bit WAV per note, named for Ableton (060_C3_001.wav), plus "
            "metadata.csv. With no INPUT, opens file/folder dialogs instead."
        ),
        epilog=(
            "examples:\n"
            "  python pitch_splitter.py song.wav -o ./out\n"
            "  python pitch_splitter.py song.wav -o ./out --min-confidence 0.2 --tail-ms 30\n"
            "  python pitch_splitter.py song.wav -o ./out --json > result.json\n"
            "\n"
            "exit codes: 0 success, 1 processing error, 2 bad arguments.\n"
            "With --json, progress goes to stderr and stdout holds only one JSON\n"
            "object: output_dir, notes_detected, notes_kept, settings, slices[]."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input", nargs="?", type=Path,
        help="audio file to split (WAV, AIFF, FLAC). Omit to use the dialogs.",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="parent folder for the new <input_stem>_slices folder "
             "(created if missing; default: current directory)",
    )
    parser.add_argument("--min-duration", type=float, default=MIN_NOTE_DURATION_S,
                        metavar="SECONDS",
                        help=f"drop notes shorter than this (default: {MIN_NOTE_DURATION_S})")
    parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE,
                        metavar="0-1",
                        help=f"drop notes below this amplitude/confidence (default: {MIN_CONFIDENCE})")
    parser.add_argument("--pre-roll-ms", type=float, default=PRE_ROLL_MS, metavar="MS",
                        help=f"padding before each onset (default: {PRE_ROLL_MS})")
    parser.add_argument("--tail-ms", type=float, default=TAIL_MS, metavar="MS",
                        help=f"padding after each note end (default: {TAIL_MS})")
    parser.add_argument("--fade-ms", type=float, default=FADE_MS, metavar="MS",
                        help=f"fade-in/out length to prevent clicks (default: {FADE_MS})")
    parser.add_argument("--json", action="store_true",
                        help="print a JSON summary to stdout; progress goes to stderr")
    return parser


def run_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")
    for name in ("min_duration", "pre_roll_ms", "tail_ms", "fade_ms"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")

    output_parent = args.output_dir if args.output_dir is not None else Path.cwd()
    kwargs = dict(
        min_duration_s=args.min_duration,
        min_confidence=args.min_confidence,
        pre_roll_ms=args.pre_roll_ms,
        tail_ms=args.tail_ms,
        fade_ms=args.fade_ms,
    )

    try:
        if args.json:
            # Keep stdout clean for the JSON (basic-pitch prints to stdout too).
            with contextlib.redirect_stdout(sys.stderr):
                summary = process(args.input, output_parent, **kwargs)
            print(json.dumps(summary, indent=2))
        else:
            process(args.input, output_parent, **kwargs)
    except Exception as exc:
        traceback.print_exc()
        if args.json:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    return 0


# ---------------------------------------------------------------------------
# Dialog mode
# ---------------------------------------------------------------------------
def run_dialogs() -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
        root = tk.Tk()
    except Exception as exc:  # no tkinter installed, or no display available
        print(
            f"Cannot open dialogs ({type(exc).__name__}: {exc}).\n"
            "Run in command-line mode instead, e.g.:\n"
            "    python pitch_splitter.py INPUT.wav -o OUTPUT_DIR\n"
            "See --help for all options.",
            file=sys.stderr,
        )
        return 2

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
            summary = process(Path(input_file), Path(output_parent))
        except Exception as exc:  # report any failure in a dialog too
            traceback.print_exc()
            messagebox.showerror(
                "Pitch Splitter: error", f"{type(exc).__name__}: {exc}", parent=root
            )
            return 1

        messagebox.showinfo(
            "Pitch Splitter: done",
            f"Detected {summary['notes_detected']} notes, wrote "
            f"{summary['notes_kept']} slices to:\n\n{summary['output_dir']}",
            parent=root,
        )
        return 0
    finally:
        root.destroy()


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.input is None:
        return run_dialogs()
    return run_cli(args, parser)


if __name__ == "__main__":
    sys.exit(main())
