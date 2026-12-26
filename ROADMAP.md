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
