#!/usr/bin/env python3
"""
pitch_splitter.py - Detect polyphonic notes in an audio clip with basic-pitch
and slice the clip into one 24-bit WAV sample per note, named for Ableton.
By default it leaves out overtones that a listener wouldn't hear as notes, keeps
the best take of each pitch and applies conservative loudness normalization,
compression and formant-preserving pitch correction (--raw turns all of that
off), and writes SFZ/JSON sampler mappings.

This file only starts the program. The code is in the pitch_splitter/ folder next
to it. To change the defaults for good, edit config.py there.

Install (use Python 3.10 or 3.11; on 3.12+ pip fails trying to compile
NumPy, because basic-pitch's dependencies have no builds for it):
    python3.11 -m venv ~/pitch-splitter-env
    source ~/pitch-splitter-env/bin/activate
    pip install basic-pitch soundfile librosa "numpy<2" "setuptools<81" pyloudnorm

Why the pins: basic-pitch installs TensorFlow 2.15 (or TensorFlow Lite, with
Python 3.10 on Linux), which fails with NumPy 2.x, and its `resampy` dependency
still imports `pkg_resources`, which setuptools 81+ no longer provides.

Optional system tools (if pyloudnorm, librosa, or Rubber Band is missing, the
default normalization or pitch correction is skipped with a warning):
  - ffmpeg: reads formats soundfile can't (M4A/AAC, Opus, WMA, video files...).
      macOS: brew install ffmpeg   Debian/Ubuntu: sudo apt install ffmpeg
  - Rubber Band CLI: needed for --pitch-correct (alongside librosa).
      macOS: brew install rubberband   Debian/Ubuntu: sudo apt install rubberband-cli
  - tkinter: needed only for the GUI (Debian/Ubuntu: sudo apt install python3-tk).
      To drop files on its window, also: pip install tkinterdnd2

Usage:
    GUI (needs a display):
        python pitch_splitter.py            (or: python pitch_splitter.py --gui)
    Choose audio files or a folder. The window shows every note found in them,
    and which of them become slices with the current settings. Click one to hear
    it, and press Export when you like what you see.

    Command-line mode (no dialogs, no display, no tkinter needed):
        python pitch_splitter.py INPUT... [-o OUTPUT_PARENT_DIR] [options]
        python pitch_splitter.py INPUT -o out --json   # machine-readable summary
    See `python pitch_splitter.py --help` for every option.
"""

import sys

from pitch_splitter import main  # the folder next to this file, which Python prefers to it

if __name__ == "__main__":
    sys.exit(main())
