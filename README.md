# pitch-splitter

Detects polyphonic notes in an audio clip with [basic-pitch](https://github.com/spotify/basic-pitch)
and slices the clip into one 24-bit WAV per note, named for Ableton's browser
(`060_C3_001.wav`, MIDI 60 = C3). By default it keeps the best take of each
pitch and applies conservative loudness normalization, compression and
formant-preserving pitch correction (`--raw` turns all of that off). It also
writes `metadata.csv`, an SFZ instrument and a JSON sampler map.

## Install

Use **Python 3.10 or 3.11**. Python 3.12 and newer won't work: basic-pitch's
dependencies (an older NumPy and TensorFlow) have no builds for them, so pip
tries to compile NumPy and fails, e.g. with "Compiler cc cannot compile
programs". Install into a virtual environment so the pins don't affect other
projects:

```bash
python3.11 -m venv ~/pitch-splitter-env
source ~/pitch-splitter-env/bin/activate     # Windows: %USERPROFILE%\pitch-splitter-env\Scripts\activate
pip install basic-pitch soundfile "numpy<2" "setuptools<81" pyloudnorm
python pitch_splitter.py --help
```

Run `source ~/pitch-splitter-env/bin/activate` again in each new terminal
before using the script.

Getting Python 3.11:
- **macOS:** the python.org 3.11.9 installer (includes tkinter for the
  GUI), or `brew install python@3.11 python-tk@3.11`.
- **Windows:** the python.org 3.11.9 installer.
- **Linux:** your distribution's `python3.11` and `python3.11-venv` packages.

`numpy<2` and `setuptools<81` keep basic-pitch's TensorFlow 2.14 and its
`resampy` dependency working. On macOS with Python 3.11, basic-pitch runs its
model with Apple's CoreML instead of TensorFlow. `pyloudnorm` is used for
loudness normalization.

Optional system tools:

| Tool | Needed for | macOS | Debian/Ubuntu |
| --- | --- | --- | --- |
| ffmpeg | M4A/AAC, Opus, WMA, video files, and anything else soundfile can't read | `brew install ffmpeg` | `sudo apt install ffmpeg` |
| Rubber Band CLI | `--pitch-correct` | `brew install rubberband` | `sudo apt install rubberband-cli` |
| tkinter | the GUI only | included with python.org Python | `sudo apt install python3-tk` |

If pyloudnorm or Rubber Band is missing, the default normalization or pitch
correction is skipped with a warning and the rest of the run goes ahead.
Asking for that step with a flag (`--normalize-lufs`, `--pitch-correct`)
exits with an error instead.

## GUI

```bash
python pitch_splitter.py          # or: python pitch_splitter.py --gui [INPUT]
```

Opens a window (needs a display and tkinter):

- **Files:** choose one or more audio files, or a folder (its audio files are
  processed, not subfolders). Leave **Output** blank to save next to each
  input, or choose a folder. Each input gets its own `<name>_slices` folder.
- **Slicing:** Best take only, minimum duration (ms), minimum confidence,
  padding before/after (ms), Ableton note names (C3 = MIDI 60).
- **Processing:** loudness normalization with a LUFS target, gentle
  compression, and Rubber Band pitch correction after slicing (each slice) or
  before slicing (whole recording). A step whose tool isn't installed is
  greyed out.
- **Export:** `metadata.csv`, `sampler_map.json`, `.sfz` instrument.
- **Run** processes in the background, so the window stays responsive. The log
  shows progress, detected pitches and any ffmpeg or Rubber Band warnings.
  **Open output folder** opens the result when it's done.

The GUI starts from the defaults at the top of the script. Settings it doesn't
show (compressor details, zone mode, ranking metric) use those defaults.

## Command-line mode (no display needed; for scripts and AI agents)

```bash
python pitch_splitter.py INPUT -o OUTPUT_PARENT_DIR [options]
python pitch_splitter.py song.mp3 -o ./out --min-confidence 0.2 --tail-ms 30
python pitch_splitter.py keys.m4a -o ./out --takes-per-pitch 3 --no-pitch-correct
python pitch_splitter.py song.wav -o ./out --raw   # every take, no processing
python pitch_splitter.py song.wav -o ./out --json > result.json
```

### Detection and slicing

| Option | Default | Meaning |
| --- | --- | --- |
| `-o`, `--output-dir` | current directory | Parent folder for the new slices folder (created if missing) |
| `--min-duration` | 0.15 | Drop notes shorter than this many seconds |
| `--min-confidence` | 0.3 | Drop notes below this amplitude/confidence (0–1) |
| `--pre-roll-ms` | 5 | Padding before each note onset |
| `--tail-ms` | 5 | Padding after each note end |
| `--fade-ms` | 5 | Fade-in/out length to prevent clicks (applied last) |

### Take selection (per pitch, before any processing)

| Option | Default | Meaning |
| --- | --- | --- |
| `--takes-per-pitch N` | 1 (0 with `--raw`) | Keep only the N best takes of each pitch; 0 keeps all. Extra kept takes become round robins. |
| `--best-only` | | Export only the single best take of each pitch (same as `--takes-per-pitch 1`). Also applies with `--raw`. |
| `--rank-by` | `score` | `score`, `rms`, `peak`, `confidence` or `duration` |

Every take is ranked within its pitch even when all are kept (`take_rank` in
the metadata). `score` is a weighted mix of confidence (0.4), RMS (0.3),
duration (0.2) and peak (0.1), each divided by the best value among takes of
the same pitch. The weights are `SCORE_WEIGHTS` at the top of the script.

### Processing (on by default, conservative settings)

Order: loudness normalization → compression → pitch correction → peak
ceiling → fades.

| Option | Default | Meaning |
| --- | --- | --- |
| `--raw` | off | Keep every take and skip normalization, compression and pitch correction: the original unprocessed output. Flags given alongside it still apply (e.g. `--raw --compress`). |
| `--normalize-lufs LUFS` | -18 | Normalize each slice to this integrated loudness. Slices shorter than 400 ms are measured with a shortened gating block. |
| `--no-normalize` | | Skip loudness normalization |
| `--compress` / `--no-compress` | on | Compress each slice (peak detector, channels linked) |
| `--comp-threshold-db` | -12 | Threshold |
| `--comp-ratio` | 2 | Ratio (≥ 1) |
| `--comp-attack-ms` | 10 | Attack (slow enough to let each note's attack through) |
| `--comp-release-ms` | 100 | Release |
| `--comp-makeup-db` | auto | Gain after compression. Auto restores each slice's loudness from before compression, so a normalization target still holds. |
| `--pitch-correct` / `--no-pitch-correct` | on | Snap each slice to the nearest semitone with Rubber Band, preserving formants |
| `--pitch-correct-stage` | `after` | `after`: correct each slice separately. `before`: measure the whole recording's overall tuning (median of all detected notes) and correct it once, then slice. |
| `--pitch-tolerance-cents` | 5 | Leave slices (or, with `before`, the recording) this close to the semitone untouched |
| `--peak-ceiling-db` | -1 | When any processing is on, lower slices whose peak exceeds this |

Pitch correction measures each slice's detuning with librosa's pYIN, using
only readings within ±50 cents of the detected note, then shifts by the
opposite amount. Slices with no stable reading are left unchanged (empty
`pitch_offset_cents`). Because slices come from a mix, overlapping notes can
make the reading less precise.

### Naming, export and JSON output

| Option | Default | Meaning |
| --- | --- | --- |
| `--note-naming` | `ableton` | `ableton`: MIDI 60 = C3. `standard`: MIDI 60 = C4. Affects file names and metadata. |
| `--no-metadata` | | Don't write `metadata.csv` |
| `--no-sampler-map` | | Don't write `sampler_map.json` |
| `--no-sfz` | | Don't write the `.sfz` instrument |
| `--zone-mode` | `spread` | `spread`: zones fill the keys between root notes and reach 12 semitones beyond the lowest and highest. `root`: each zone is only its root key. |
| `--json` | off | Print one JSON object to stdout (progress goes to stderr) |

The JSON has `output_dir`, `decoder`, `metadata_csv`, `sfz`, `sampler_map`,
`notes_detected`, `notes_passed_filters`, `notes_kept`,
`global_pitch_offset_cents`/`global_pitch_shift_cents` (with
`--pitch-correct-stage before`), `settings`,
`warnings` (steps skipped for a missing tool) and a `slices` list. On failure it is `{"error": "..."}`.

Exit codes: `0` success, `1` processing error, `2` bad arguments, a missing
tool for a requested feature, or the GUI with no display/tkinter.

## Output

A new `<input_stem>_slices` folder (or `_slices_2`, `_slices_3`, ...; nothing
is overwritten) containing:

- **`NNN_Note_III.wav`**: 24-bit PCM WAVs at the input's sample rate and
  channel count, sorted by pitch, then time.
- **`metadata.csv`**: the original seven columns (`filename`, `midi_note`,
  `note_name`, `start_time_s`, `end_time_s`, `duration_s`, `confidence`)
  followed by `take_rank`, `takes_at_pitch`, `score`, `rms_db`, `peak_db`
  and, when that processing step ran, `lufs_before`, `gain_db`,
  `comp_max_gr_db`, `comp_makeup_db`, `pitch_offset_cents`,
  `pitch_shift_cents` and `peak_limit_db`.
- **`<input_stem>.sfz`**: one `<group>` per root note with `lokey`/`hikey`/
  `pitch_keycenter`. Several takes of a note become round robins
  (`seq_length`/`seq_position`, best take first); with Best take only there
  is one region per note. Sample paths are bare filenames, so they resolve
  from the `.sfz` file's own folder: keep the `.sfz` and WAVs together. The
  file is written in the plainest SFZ form for wide compatibility (sforzando,
  sfizz, mobile players like SFZ Studio): one setting per line, CRLF line
  endings, no comments, `<control>` or `default_path`.
- **`sampler_map.json`**: the same zones and round-robin groups as plain
  JSON, for other samplers or scripts.

With `--raw`, the WAVs are identical to the script's original output.

Input formats: WAV, AIFF and FLAC (plus MP3/OGG where libsndfile supports them)
are read directly. Anything else is decoded once by ffmpeg to a temporary
32-bit float WAV at its original sample rate and channel count.

Slices come from the original mixed waveform, so notes that overlap a slice's
time window (other chord tones, etc.) remain audible in it.

Not implemented yet: batch processing of multiple files, a noise gate, and
key/scale detection.
