# pitch-splitter

Detects polyphonic notes in an audio clip with [basic-pitch](https://github.com/spotify/basic-pitch)
and slices the clip into one 24-bit WAV per note, named for Ableton's browser
(`060_C3_001.wav`, MIDI 60 = C3), plus a `metadata.csv`.

```bash
# Python 3.10 or 3.11
pip install basic-pitch soundfile "numpy<2" "setuptools<81"
python pitch_splitter.py
```

Pick an input file (WAV/AIFF/FLAC), then a parent output folder. Slices go in
`<input_stem>_slices` (or `_slices_2`, `_slices_3`, ... if that exists).
Thresholds, padding and fade lengths are constants at the top of the script.

Slices come from the original mixed waveform, so notes that overlap a slice's
time window (other chord tones, etc.) remain audible in it.
