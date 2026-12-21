# pitch-splitter

Detects polyphonic notes in an audio clip with [basic-pitch](https://github.com/spotify/basic-pitch)
and slices the clip into one 24-bit WAV per note, named for Ableton's browser
(`060_C3_001.wav`, MIDI 60 = C3), plus a `metadata.csv`.

```bash
# Python 3.10 or 3.11
pip install basic-pitch soundfile "numpy<2" "setuptools<81"
```

## Dialog mode

```bash
python pitch_splitter.py
```

Pick an input file (WAV/AIFF/FLAC), then a parent output folder. Needs a
display and tkinter.

## Command-line mode (no display needed; for scripts and AI agents)

```bash
python pitch_splitter.py INPUT.wav -o OUTPUT_PARENT_DIR [options]
python pitch_splitter.py song.wav -o ./out --min-confidence 0.2 --tail-ms 30
python pitch_splitter.py song.wav -o ./out --json > result.json
```

| Option | Default | Meaning |
| --- | --- | --- |
| `-o`, `--output-dir` | current directory | Parent folder for the new slices folder (created if missing) |
| `--min-duration` | 0.15 | Drop notes shorter than this many seconds |
| `--min-confidence` | 0.3 | Drop notes below this amplitude/confidence (0–1) |
| `--pre-roll-ms` | 5 | Padding before each note onset |
| `--tail-ms` | 5 | Padding after each note end |
| `--fade-ms` | 5 | Fade-in/out length to prevent clicks |
| `--json` | off | Print one JSON object to stdout (progress goes to stderr) |

The JSON has `output_dir`, `metadata_csv`, `notes_detected`, `notes_kept`,
`settings` and a `slices` list (filename, MIDI note, note name, start/end
time, duration, confidence). On failure it is `{"error": "..."}`.

Exit codes: `0` success, `1` processing error, `2` bad arguments (or dialog
mode requested with no display/tkinter).

## Output

Slices go in `<input_stem>_slices` (or `_slices_2`, `_slices_3`, ... if that
exists); nothing is overwritten. Defaults are constants at the top of the
script; command-line flags override them for one run.

Slices come from the original mixed waveform, so notes that overlap a slice's
time window (other chord tones, etc.) remain audible in it.
