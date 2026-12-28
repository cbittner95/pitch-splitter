# pitch-splitter

Detects polyphonic notes in an audio clip with [basic-pitch](https://github.com/spotify/basic-pitch)
and slices the clip into one 24-bit WAV per note, named for Ableton's browser
(`060_C3_001.wav`, MIDI 60 = C3). By default it leaves out overtones that a
listener wouldn't hear as notes, keeps the best take of each pitch and applies
conservative loudness normalization, compression and pitch
correction (`--raw` turns all of that off). It also writes `metadata.csv`, an SFZ
instrument and a JSON sampler map.

## Install

Use **Python 3.10 or 3.11**. Python 3.12 and newer won't work: basic-pitch's
dependencies (an older NumPy and TensorFlow) have no builds for them, so pip
tries to compile NumPy and fails, e.g. with "Compiler cc cannot compile
programs". Install into a virtual environment so the pins don't affect other
projects:

```bash
python3.11 -m venv ~/pitch-splitter-env
source ~/pitch-splitter-env/bin/activate     # Windows: %USERPROFILE%\pitch-splitter-env\Scripts\activate
pip install basic-pitch soundfile "numpy<2" "setuptools<81" pyloudnorm soxr
# Or install this repo in editable mode (also adds the `pitch-splitter` CLI):
pip install -e ".[gui,dev]"
```

Run `source ~/pitch-splitter-env/bin/activate` again in each new terminal
before using the script.

Getting Python 3.11:
- **macOS:** the python.org 3.11.9 installer (includes tkinter for the
  GUI), or `brew install python@3.11 python-tk@3.11`.
- **Windows:** the python.org 3.11.9 installer.
- **Linux:** your distribution's `python3.11` and `python3.11-venv` packages.

`numpy<2` and `setuptools<81` keep basic-pitch's TensorFlow 2.15 and its
`resampy` dependency working. On macOS, basic-pitch runs its model with Apple's
CoreML instead of TensorFlow, and with Python 3.10 it uses TensorFlow Lite
(Linux) or ONNX Runtime (Windows). `pyloudnorm` is used for loudness
normalization, and `soxr` for pitch correction.

Optional system tools:

| Tool | Needed for | macOS | Debian/Ubuntu |
| --- | --- | --- | --- |
| ffmpeg | M4A/AAC, Opus, WMA, video files, and anything else soundfile can't read | `brew install ffmpeg` | `sudo apt install ffmpeg` |
| Rubber Band CLI | `--fill-missing` | `brew install rubberband` | `sudo apt install rubberband-cli` |
| tkinter | the GUI only | included with python.org Python | `sudo apt install python3-tk` |
| PortAudio | quicker playback in the GUI, with `sounddevice` | included with `sounddevice` | `sudo apt install libportaudio2` |

If `pyloudnorm` or `soxr` is missing, the default normalization
or pitch correction is skipped with a warning and the rest of the run goes ahead.
Asking for that step with a flag (`--normalize-lufs`, `--pitch-correct`)
exits with an error instead.

## GUI

```bash
python pitch_splitter.py          # or: python pitch_splitter.py --gui [INPUT]
```

Opens a window (needs a display and tkinter) with a picture of the recording and
every note found in it. The picture shows which notes become slices, and follows
each change of the settings at once, so you can see and hear what you'll get
before writing anything.

1. **Choose files.** Click the empty picture, use the buttons, or drop files or
   a folder on the window. (Dropping needs `pip install tkinterdnd2`.) A
   folder's audio files are processed, not its subfolders. With several files,
   the list above the picture chooses which one to look at.
2. **Adjust the settings**, or start from one of the presets. The first look at
   a long recording takes a while. After that, changes show right away.
3. **Listen, and correct what's wrong.** Click a note to hear it, and
   double-click it to leave it out or to add it, whatever the settings say.
4. **Export.** Each input file gets its own `<name>_slices` folder, next to it
   or in the **Output** folder.

### The picture and the lists

Below the waveform, notes are drawn by time and pitch. Those that become slices
are blue, and the others gray. Hollow ones were left out by you. Ignored sections are pale.

- **Point at a note** to see its confidence, how much other notes overlap it,
  how it ranks among the takes of its pitch, or why it's no slice.
- **Click a note** to select and hear it. **With processing** plays it the way a
  run would write it, with loudness, compression and pitch correction. Without,
  you hear the recording itself. Switch it to compare: the selected note plays again
  the other way, and slices that are lined up go on from the same moment. Changing a
  setting while a slice plays does that too.
- **Click the waveform** to play from there. With no note selected, **Play** starts
  at the left edge of the picture.
- **Drag over the waveform** to mark a part of the recording, for example to
  [ignore it](#ignoring-parts-of-a-recording).
- **The list next to Live preview** chooses what the picture shows, and what plays:
  - **Whole recording**.
  - **Mute all but slices**: the recording itself, but silent wherever there's no
    slice. Those parts of the waveform are pale.
  - **Slices, low to high** and **Slices, high to low**: nothing but the slices, one
    after another by pitch, with a short pause between them. Takes of the same pitch
    are in order of time. **With processing** applies to them too, so the first time
    takes a moment for each slice. Notes that are left out are hidden, but still in
    the **Left out** list, where you can add them.

  Notes that are [filled in](#filling-in-missing-notes-off-by-default) are only in the
  last two, in a paler blue, as they have no time of their own in the recording. The
  **Slices** list has them too. They follow the settings and the other slices, so they
  can't be left out one by one.

  This doesn't change what a run writes. While a sound plays, changes of the
  settings count from the next time on.
- **The mouse wheel** zooms, and with Shift it moves sideways. So does dragging below
  the waveform.
- **Slices** and **Left out** list the same notes. Click a heading to sort them,
  and a tick box to add a note or leave it out. **Show setting** goes to the
  setting, or the ignored section, that leaves the selected note out.
- **Undo changes** forgets which notes of this file you added or left out, and its
  ignored sections. Ctrl+Z only takes back the latest change. They are remembered for
  each file until you close the window, and aren't part of presets.

| Key | What it does |
| --- | --- |
| Space | Play the selected note or the marked part, or else what the picture shows. Stop with Space or Esc. |
| Arrow keys | Go to the next note, or to a higher or lower one (after a click in the picture) |
| Return, Delete | Leave the selected note out, or add it. Ignore the marked part. In an ignored section, Return switches it off or on, and Delete removes it. |
| Ctrl+Z, Ctrl+Shift+Z | Undo or redo what you did to notes and sections (on a Mac: Command) |
| Ctrl+O, Ctrl+S, Ctrl+Return | Choose files, save a preset, export (on a Mac: Command) |

Sounds play through `sounddevice`, which `pip install -e ".[gui]"` includes. If it's missing
or fails, the window uses a player that the system has: `afplay`, `pw-play`, `paplay`,
`aplay`, `ffplay` or SoX, and nothing extra on Windows. After connecting other headphones,
pause for ten seconds, or the sound may still go to the old output.

### Ignoring parts of a recording

No slices come from an ignored section, such as the talking before a song or a loud drum
fill. The recording itself is never changed, and nothing about this is final.

1. **Drag over the waveform** to mark a part. **Play** plays just that, and its edges can
   be dragged. Zoom in to be more exact.
2. Choose **Ignore**. Or choose **Keep only this** to trim the recording, which ignores
   everything before and after the part.
3. To change your mind, click the section in the waveform. Then drag its edges, **Switch
   off** to use its notes again without forgetting it, or **Remove** it.

- A note that starts in an ignored section is left out, even if you added it by hand. The
  next best take of its pitch takes its place, if there is one.
- A note that starts before a section and reaches into it ends there. If that makes it
  shorter than **Min duration**, it's left out.
- A note that starts in a section but still sounds after it can be heard in the slices
  there, and counts as overlapping them.
- **Whole recording** still plays ignored sections, so that you can check them. **Mute all
  but slices** doesn't.
- Sections can overlap. The command line has `--ignore` and `--keep-only`.

### The settings

- They are the same as on the [command
  line](#command-line-mode-no-display-needed-for-scripts-and-ai-agents), in five
  tabs: **Detect**, **Slice**, **Level**, **Pitch** and **Export**. The Info box
  explains the one that you point at.
- Drag a slider or type an exact value. A double click on the slider brings back
  the default. Settings with a tick box in front can be off.
- A step's options are greyed out while it's off, and a step whose tool isn't
  installed can't be switched on.
- **Preset** has a few starting points, and saves and loads your own as JSON
  files with every setting (not the input and output paths). When one is loaded,
  unknown keys are ignored, missing ones use the defaults, and steps whose tool
  isn't installed are switched off with a warning in the log. The command line
  reads the same files with `--preset`.

### Exporting

- **Export** runs in the background. The bar and the **Log** tab show how far it
  is, and any warnings. **Stop** ends it after the current step: files that are
  done keep their slices, and the unfinished one leaves nothing behind. **Open
  output folder** shows the result.
- **Preview all files** lists the slices of every input file in the log, without
  writing anything.
- **Live preview** can be turned off, for example to export many long recordings
  without looking at any.

## Command-line mode (no display needed; for scripts and AI agents)

```bash
python pitch_splitter.py INPUT... -o OUTPUT_PARENT_DIR [options]
python pitch_splitter.py song.mp3 -o ./out --min-confidence 0.2 --tail-ms 30
python pitch_splitter.py keys.m4a -o ./out --takes-per-pitch 3 --no-pitch-correct
python pitch_splitter.py guitar.wav -o ./out --one-per-chord
python pitch_splitter.py song.wav -o ./out --keep-only 0:12-3:05   # trim it
python pitch_splitter.py song.wav -o ./out --raw   # every take, no processing
python pitch_splitter.py ./recordings -o ./out --preset my-preset.json
python pitch_splitter.py song.wav -o ./out --json > result.json
```

`INPUT` can be several files and folders (a folder's audio files are processed,
not its subfolders). They all use the same options, and one that fails doesn't
stop the others.

`--preset FILE` starts from the settings in a preset saved by the GUI, or in a
saved `--json` result. The defaults (the constants in `pitch_splitter/config.py`)
are overridden by the preset, then by `--raw`, then by any other flag. With
`--gui`, or without an `INPUT`, the preset is loaded into the window instead.

### Parts of the recording

| Option | Default | Meaning |
| --- | --- | --- |
| `--ignore START-END` | none | Make no slices from this part, such as `0:00-0:12.5` or `75-80` (seconds). `3:05-` means all from there on. Can be repeated. |
| `--keep-only START-END` | all | Ignore everything but this part. Repeat it to keep several. |

These work as [in the window](#ignoring-parts-of-a-recording), and are about a single
input file. They aren't part of presets.

### Detection and slicing

| Option | Default | Meaning |
| --- | --- | --- |
| `-o`, `--output-dir` | current directory | Parent folder for the new slices folder (created if missing) |
| `--preset` | none | Preset or saved `--json` result to take the settings from |
| `--onset-threshold` | 0.5 | How sure basic-pitch must be that a note starts (0.05–0.95). Lower splits notes more (try it when repeated notes come out as one), higher merges them. |
| `--frame-threshold` | 0.3 | How sure basic-pitch must be that a note is sounding (0.05–0.95). Lower finds more and longer notes, but well below 0.2 it finds mostly noise. |
| `--min-duration` | 0.15 | Drop notes shorter than this many seconds. Notes under about 0.035 s are never found. |
| `--min-confidence` | 0.3 | Drop notes below this amplitude/confidence (0–1). To get notes below 0.3, also lower `--frame-threshold`. |
| `--audible-only` / `--no-audible-only` | on (off with `--raw`) | Keep only what a listener would hear as notes: leave out overtones and rejoin split notes (see below) |
| `--one-per-chord` / `--no-one-per-chord` | off | Make one slice of each chord, for the note that is heard most strongly, instead of one for each of its notes (see below) |
| `--min-note` / `--max-note` | none | Drop notes outside this MIDI number or note name (e.g. `C1`, `96`). Octaves follow `--note-naming`. |
| `--max-overlap` | none | Drop notes overlapped by other detected notes more than this fraction (0–1) |
| `--merge-gap-ms` | none | Merge overlapping or closely spaced detections of the same pitch (ms) |
| `--snap-edges` / `--no-snap-edges` | on (off with `--raw`) | Start each slice where its attack becomes audible, and end it before the next note's attack (see below) |
| `--pre-roll-ms` | 5 | Padding before each note onset |
| `--tail-ms` | 5 | Padding after each note end |
| `--fade-in-ms` | 2 (5 with `--raw`) | Fade-in length to prevent clicks while preserving transients |
| `--fade-out-ms` | 10 (5 with `--raw`) | Fade-out length to smooth note endings |
| `--fade-ms` | | Set both fade-in and fade-out to the same length |
| `--fade-curve` | `cosine` (`linear` with `--raw`) | `cosine` or `linear` fade shape |

A note normally needs a clear start. One without, such as a slow swell, needs a
confidence of at least 0.5, whatever `--min-confidence` says, because most of the
less sure ones aren't real notes.

basic-pitch reports every pitch that it finds traces of, so one low note can come
out as several: itself and its overtones, an octave or more above. It also splits
held notes, often when another note joins in. `--audible-only` checks each
detection against the audio:

- The more of a note's sound could just as well be overtones of surer notes that
  sound at the same time, and the less it swells where the note is supposed to
  start, the surer basic-pitch has to be of it. That takes at least 0.05 more than
  `--min-confidence`, and up to 0.3 more.
- Detections of the same pitch that follow on from each other become one slice,
  unless the note is played again where they meet: then basic-pitch is surer that
  a note starts there, or the note gets clearly louder.

It can't tell everything. A soft note that doubles another an octave above may be
left out, and an octave that isn't played may stay, most often in dense mixes and
with organs. If notes are missing, lower `--min-confidence` or try
`--no-audible-only`. If there are too many, raise `--min-confidence`.

Without `--one-per-chord`, every note of a chord gets a slice, and each of them
holds the whole chord (see [Output](#output)). With it, a chord gets one slice,
named after its strongest note. That is the note with the most sound of its own,
weighted by how well the ear hears its frequencies, in the chord's first 0.35 s.

- A chord is notes that start together, each at most 80 ms after the one before,
  so most strums count as one. A note played while a chord still sounds is not
  part of it, and gets its own slice.
- The slice starts where the chord starts, and ends with its strongest note.
- If the strongest note is outside `--min-note` and `--max-note`, the chord gets
  no slice.
- It's an estimate. In tests with sampled instruments, it picked the loudest note
  in about 7 of 10 chords that had one clearly loudest note, and about one chord in
  ten still got more than one slice.

basic-pitch's note times are rough: a start is often 10–30 ms late, and an end can
come after the next note has begun. Slices then miss their attack, or end with a
click of the next note. `--snap-edges` corrects the times from the audio itself:

- A slice starts where its attack begins, which is searched for from 60 ms
  before to 35 ms after the detected start. If nothing stands out, as in slow
  swells, the start moves 15 ms earlier.
- A slice ends before the attack of a note that starts in its last 0.25 s (and
  in its second half).
- Split notes are rejoined, even with `--no-audible-only`.

In fast strums, the strings are too close together to tell apart, so slices
often start at the strum's first string. `--no-snap-edges` keeps basic-pitch's times.

### Take selection (per pitch, before any processing)

| Option | Default | Meaning |
| --- | --- | --- |
| `--takes-per-pitch N` | 1 (0 with `--raw`) | Keep only the N best takes of each pitch; 0 keeps all. Extra kept takes become round robins or velocity layers. |
| `--best-only` | | Export only the single best take of each pitch (same as `--takes-per-pitch 1`). Also applies with `--raw`. |
| `--rank-by` | `score` | `score`, `isolation`, `rms`, `peak`, `confidence` or `duration` |

Every take is ranked within its pitch even when all are kept (`take_rank` in
the metadata). `score` is a weighted mix of confidence (0.30), isolation
`1 - overlap_ratio` (0.30), RMS (0.20), duration (0.15, capped at 4 s) and peak
(0.05). The weights are `SCORE_WEIGHTS` in `pitch_splitter/config.py`.

### Filling in missing notes (off by default)

`--fill-missing` gives every note of the chromatic scale a WAV: notes without a slice
get a copy of the nearest one, moved to their pitch with Rubber Band.

| Option | Default | Meaning |
| --- | --- | --- |
| `--fill-missing` / `--no-fill-missing` | off | Fill in notes that have no slice. Needs the Rubber Band CLI. |
| `--fill-range` | `gaps` | `gaps`: between the lowest and highest slice. `octaves`: also on to the nearest C below and above them. |
| `--fill-low` / `--fill-high` | from `--fill-range` | Start or stop at this MIDI number or note name instead. Slices outside of that stay. |
| `--fill-max-shift` | 12 | Leave a note missing, with a warning, if every slice is more than this many semitones away |

- The copy is made of the best take of the nearest note. If two are equally near, it's
  the one that other notes overlap less, because whatever else sounds in a slice is
  moved along with it.
- Copies get the same processing as other slices. Pitch correction and the move are
  done in one go.
- A note that you leave out by hand, or that a setting leaves out, counts as missing.
- The `.sfz` instrument plays all keys in its range anyway (with `--zone-mode spread`), by
  speeding slices up or slowing them down. Filling in keeps their length and timbre,
  and is for everything that uses the WAVs themselves.

### Processing (on by default, conservative settings)

Order: noise gate → loudness normalization → compression → pitch correction (and
moving notes that are [filled in](#filling-in-missing-notes-off-by-default)) →
peak ceiling → fades.

| Option | Default | Meaning |
| --- | --- | --- |
| `--raw` | off | Keep every detected note and take, cut at basic-pitch's own times, use 5 ms linear fades, and skip normalization, compression and pitch correction: slices just as they were cut. Flags given alongside it still apply (e.g. `--raw --compress`). |
| `--gate-threshold-db DB` | off | Noise gate: silence whatever stays below this level (dBFS), and drop notes that never reach it. |
| `--normalize-lufs LUFS` | -18 | Normalize each slice to this integrated loudness. Slices shorter than 400 ms are measured with a shortened gating block. |
| `--max-gain-db DB` | 24 | Cap positive normalization boost so very quiet bleed doesn't amplify noise |
| `--no-normalize` | | Skip loudness normalization |
| `--compress` / `--no-compress` | on | Compress each slice (peak detector, channels linked) |
| `--comp-threshold-db` | -12 | Threshold |
| `--comp-ratio` | 2 | Ratio (≥ 1) |
| `--comp-attack-ms` | 10 | Attack (slow enough to let each note's attack through) |
| `--comp-release-ms` | 100 | Release |
| `--comp-makeup-db` | auto | Gain after compression. Auto restores each slice's loudness from before compression, so a normalization target still holds. |
| `--pitch-correct` / `--no-pitch-correct` | on | Snap each slice to the nearest semitone, by playing it slightly faster or slower |
| `--pitch-tolerance-cents` | 5 | Leave slices this close to the semitone untouched |
| `--skip-bend-cents` | off | Skip pitch correction when basic-pitch's pitch-bend range reaches this many cents (1/3-semitone bin resolution) |
| `--peak-ceiling-db` | -1 | When any processing is on, lower slices whose peak exceeds this |
| `--true-peak` / `--no-true-peak` | off | Use 4×-oversampled inter-sample peak measurement for `--peak-ceiling-db` (needs `scipy`) |

The noise gate cleans up the noise before a note and after it has died away, not
the noise under it. It should sit between the noise and the quietest notes: with
a gate on, the log says how loud the recording's quietest parts are, and about
10 dB above that is a good start. Try it with `--dry-run`, or in the GUI, which starts there.

Pitch correction measures how far the overtones of a slice's own note are off
pitch, up to ±50 cents, then plays the slice faster or slower to make up for it.
The WAV gets up to 3% shorter than `duration_s` says, or loses as much of its end.
Notes that are filled in are moved much further, so Rubber Band does both in one go
for them. Other notes
in the slice can mislead it, so it takes two different readings. If they differ
by more than 10 cents, as with strong vibrato, or there's no clear reading, it
leaves the slice alone (empty `pitch_offset_cents`).

### Naming, export and JSON output

| Option | Default | Meaning |
| --- | --- | --- |
| `--note-naming` | `ableton` | `ableton`: MIDI 60 = C3. `standard`: MIDI 60 = C4. Affects file names and metadata. |
| `--metadata` / `--no-metadata` | on | Write `metadata.csv` |
| `--sampler-map` / `--no-sampler-map` | on | Write `sampler_map.json` |
| `--sfz` / `--no-sfz` | on | Write the `.sfz` instrument |
| `--zone-mode` | `spread` | `spread`: zones fill the keys between root notes and reach 12 semitones beyond the lowest and highest. `root`: each zone is only its root key. |
| `--export-mode` | `round-robin` | `round-robin`: multiple takes cycle (`seq_length`/`seq_position`). `velocity`: map takes softest-to-loudest across `lovel`/`hivel`. |
| `--ampeg-release` | 0.05 | SFZ `ampeg_release` time in seconds |
| `--dry-run` | off | Detect, filter and rank notes, and list the slices, without processing or writing any files |
| `--json` | off | Print one JSON object to stdout (progress goes to stderr) |

The JSON has `version`, `schema_version`, `dry_run`, `output_dir`, `decoder`,
`metadata_csv`, `sfz`, `sampler_map`, `notes_detected`, `notes_passed_filters`,
`notes_kept`, `notes_filled` (how many were filled in, which `notes_kept` leaves
out), `estimated_key` (such as `"F# minor"`, or null when it isn't
clear), `ignored_sections` (a list of `[start, end]` in seconds), `settings`, `warnings` (skipped steps, ignored
flags, or empty-result notices) and a `slices` list. Its entries have the
columns of `metadata.csv`, plus `gated_ms` (how much the noise gate silenced)
when that's on. On failure (including exit code 2 argument/tool errors) it is
`{"error": "..."}`.

For a folder or several inputs, the JSON has `version`, `schema_version`,
`succeeded`, `failed`, `settings`, `warnings` and `results`: a list with the
object described above for each file, or `{"input_file": "...", "error": "..."}`
for one that failed. If the run was interrupted, it also has an `error`.

Exit codes: `0` success, `1` processing error (with several inputs: at least one
failed), `2` bad arguments, a missing tool for a requested feature, or the GUI
with no display/tkinter, `130` interrupted.

## Output

A new `<input_stem>_slices` folder (or `_slices_2`, `_slices_3`, ...; nothing
is overwritten) containing:

- **`NNN_Note_III.wav`**: 24-bit PCM WAVs at the input's sample rate and
  channel count, sorted by pitch, then time.
- **`metadata.csv`**: the original seven columns (`filename`, `midi_note`,
  `note_name`, `start_time_s`, `end_time_s`, `duration_s`, `confidence`)
  followed by `take_rank`, `takes_at_pitch`, `score`, `rms_db`, `peak_db`,
  the processing columns (`lufs_before`, `gain_db`, `comp_max_gr_db`,
  `comp_makeup_db`, `pitch_offset_cents`, `pitch_shift_cents`, `peak_limit_db`,
  `lufs_after`), plus `overlap_ratio` and `bend_range_cents`. For notes that were
  filled in, `filled_from` and `fill_shift_semitones` say which note they are a copy of
  and how far it was moved. All but their name, pitch and processing is about that note.
- **`<input_stem>.sfz`**: one `<group>` per root note with `lokey`/`hikey`/
  `pitch_keycenter`. Several takes of a note become round robins
  (`seq_length`/`seq_position`, best take first) or velocity layers
  (`lovel`/`hivel`, softest to loudest, with `--export-mode velocity`). Sample
  paths are bare filenames, so they resolve from the `.sfz` file's own folder:
  keep the `.sfz` and WAVs together. The file is written in the plainest SFZ
  form for wide compatibility (sforzando, sfizz, mobile players like SFZ
  Studio): one setting per line, CRLF line endings, no comments, `<control>`
  or `default_path`.
- **`sampler_map.json`**: the same zones and round-robin or velocity-layer
  groups as plain JSON, for other samplers or scripts.

The `.sfz` and `sampler_map.json` use at most 100 round robins (SFZ's limit) or
127 velocity layers per note, taking the best ones. Any further takes are still
written as WAVs. A run that fails or is interrupted removes its partial folder.

With `--raw`, the WAVs are cut from the recording without any processing but short fades.

Input formats: WAV, AIFF and FLAC (plus MP3/OGG where libsndfile supports them)
are read directly. Anything else is decoded once by ffmpeg to a temporary
32-bit float WAV at its original sample rate and channel count.

Slices come from the original mixed waveform, so notes that overlap a slice's
time window (other chord tones, etc.) remain audible in it. `--one-per-chord`
avoids getting the same chord several times under different names, and
`--max-overlap` drops notes that others overlap.

The key in the log is an estimate from the pitches found and how long they
sound. When two keys fit about equally well, the log names both. It assumes
music in one major or minor key.

## Changing the code

`pitch_splitter.py` only starts the program. The code is in the
`pitch_splitter/` folder:

| File | What's in it |
| --- | --- |
| `config.py` | The values to edit, such as the default of every setting |
| `settings.py` | All else about every setting: what it's called, what it does, its limits. Also presets. |
| `cli.py` | The command line |
| `pipeline.py` | A run from start to end: `process()` uses all of the files below |
| `audio.py` | Finding and reading recordings |
| `detection.py` | Finding notes with basic-pitch |
| `listening.py` | What a listener would hear: overtones, split notes, chords |
| `takes.py` | Rating the takes of each note, and filling in notes that have none |
| `processing.py` | Noise gate, loudness, compression, pitch correction and fades |
| `tuning.py` | Measuring how far a slice is out of tune |
| `export.py` | One description of the instrument; writing `metadata.csv`, `sampler_map.json` and the `.sfz` instrument |
| `notes.py` | Names of notes and keys |
| `sections.py` | Parts of a recording that are ignored |
| `gui/player.py` | Playing sounds, with sounddevice or a player that the system has |
| `gui/speaker.py` | The program that `gui/player.py` runs to mix sounds and hand them to the sound card |
| `gui/window.py` | The window. Its parts, such as the settings and the picture, are in the other files in `gui/`. |

To add **a setting**:

1. Add its default to `config.py`, and an entry to `Settings` in `settings.py`.
   Its flag, its control in the window and the checks of its value are made from
   that entry. `Option`, in the same file, explains what an entry can say.
2. Add its name where you want it to appear: to `build_parser()` in `cli.py`, and
   to `TABS` in `gui/settings_panel.py`.
3. Use it. Most functions get all settings as `s`.
4. Add a value other than its default to `CUSTOM` in `tests/helpers.py`, and a row
   to the tables above.

If you forget any of these except step 3, a test fails.

**A processing step** is a setting that's on or off, with `raw=False` so that
`--raw` switches it off. `process_take()` in `processing.py` does the work. If the
step has options, make them settings with `part_of`, and add the step to the
warnings in `settings_from_args()` in `cli.py`. If something must be installed for
it, say so with `needs`. Also add it to `any_processing` in `settings.py`.

**An export format** is a setting that's on or off too, and a function in
`export.py`. Describe the instrument once with `describe_instrument()` in
`export.py`, then let every writer use that result. Add the format's writer to
the `instrument_writers` list in `pipeline.py`; `metadata.csv` stays separate.

What to build next is in [docs/roadmap.md](docs/roadmap.md), and experiments for it are
in [prototypes/](prototypes/README.md).

To check a change, run `pip install -e ".[dev]"` once, then `ruff check .` and
`pytest`.

### Did it get better?

`python -m quality` scores the slices, which takes about a minute. It makes 12 short
pieces of music whose notes are all known (solo, piano, band and strings), runs
pitch-splitter on them, and compares the scores with those in `quality/baseline.json`.
Behind a change, `+` means better and `!` worse.

| Score | What it says |
| --- | --- |
| missed, false | Real notes that weren't found, and found notes that aren't real |
| slices, ghosts | How many slices there are, and how many hold no real note of their pitch |
| late % | How many slices start more than 30 ms late, so without some of the attack |
| cents off | How far the slices are out of tune, on average |
| clean dB | How much louder the slice's own note is than everything else in it |
| length s | How long a typical slice is |
| replay | How much the second half of a piece, played with slices of the first half, sounds like the original (1 is a perfect match) |

```bash
python -m quality piano                       # only the piano pieces
python -m quality --no-pitch-correct          # with other settings
python -m quality song.mp3 --baseline my.json --update   # save the scores of a recording
python -m quality --update                    # save the new scores, along with a change
```

Your own recordings only get the scores that need no right answers: slices, length and
replay. The pieces use a small, simple soundfont, so also listen to real music before you
trust a gain. Small differences in the scores between computers are normal.
