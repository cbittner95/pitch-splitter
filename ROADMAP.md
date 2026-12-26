# Ideas for later

Possible future development. Nothing here is built or scheduled.

## Speech as a playable, glitchy instrument

Turn podcasts, interviews and other recordings that aren't music into an instrument.
This already works to a degree. In a trial with two public speech recordings of under a
minute, the default settings gave 21 and 10 slices, and 24 of the 30 with a measurable
pitch were within half a semitone of their note. (Measured, not judged by ear.)

What works better than the defaults for this, as they keep only one take of each pitch:

```bash
python pitch_splitter.py podcast.mp3 -o ./out --takes-per-pitch 4 \
  --min-duration 0.08 --min-confidence 0.2 --frame-threshold 0.2
```

On the 55 s recording, that gave 110 slices of 35 pitches instead of 21 of 21. Much looser
settings mostly add junk.

To do first:

- **Sustain loops.** Speech slices last about 0.2 s, so a key can't be held. Looping them
  would make drones of speech, and real pads of sung notes.
- **A "Speech / glitch" preset** with the settings above.

Maybe after that:

- **Random fragments:** each key press plays any of a note's takes, instead of the next one.
- **Flatten pitch:** speech drifts by a bit under a semitone within a slice, and pitch
  correction moves the slice as a whole. Removing the drift would sound more robotic and
  more clearly like a melody.

## Changing the length of slices, but not their pitch

Slices come out as long as the notes were, so some are very short and others long.
Time-stretching would even that out, or change it on purpose:

- **All the same length:** stretch or shorten every slice to one length, such as 1 s.
- **All longer or shorter** by the same factor, so they keep their differences.
- **One by one:** set the length of a single slice by hand in the window, and hear it there
  before exporting.

To keep in mind:

- Rubber Band, which already does the pitch correction, can do this too. Both should happen
  in one go, as every pass costs some quality. `rubberband_shift()` now cuts or pads its
  result to the length of the original, which would have to change.
- The further a slice is stretched, the more it smears. From 0.2 s to 1 s is five times as
  long, so there should be a limit or a warning, as `--fill-max-shift` is for pitch. For
  glitchy sounds, the smearing may be welcome.
- Shortening could also mean cutting the end off, which keeps the attack as it was. Both
  are worth offering.
- This overlaps with sustain loops (above): stretching gives a slice a longer, fixed length,
  and a loop lets it sound for as long as a key is held. Slices of equal length may also be
  easier to loop.

## A separate tool: slicing by words

Find the words that are spoken in a recording and write one WAV per word, named after it
(such as `hello_001.wav`), instead of one per note.

Better as a tool of its own than as a mode of this one:

- Nearly everything here is about pitch: a slice *is* a note, takes are ranked per pitch, the
  picture shows time and pitch, and the instrument puts slices on the keys they sound like.
  Words need other settings, other lists and another picture.
- What isn't about pitch can be shared or copied: reading files (`audio.py`), and the noise
  gate, loudness, compression and fades (`processing.py`).

To keep in mind:

- A speech recognizer that gives the time of each word does the detection, for example
  faster-whisper. Its dependencies can be resolved together with the ones here (checked with
  Python 3.11 on Linux, but not installed or tried), so sharing one environment, or merging
  the tools later, isn't ruled out.
- Word times are estimates, and in fluent speech words run into each other. Cuts would have
  to be moved to the quietest point nearby, and be adjustable by hand.
- Useful extras: choose words from the transcript, keep the best take of a repeated word, or
  cut by phrase instead of by word.
- As an instrument, words could simply go on neighboring keys, like a drum kit. Tuning each
  word to its key would be where the two tools meet.
