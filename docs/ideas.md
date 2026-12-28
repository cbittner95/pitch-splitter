# Ideas for later

Possible future development, in detail. Nothing here is built. The [roadmap](roadmap.md) says
where each idea fits in.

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

## Trimming a recording, and ignoring sections

Often only part of a recording is worth sampling: not the talking before a song, the applause
after it, or a loud drum fill in the middle.

- **Ignore a section:** drag over the waveform and choose **Ignore**. It turns pale and gives
  no slices.
- **Trim:** choose **Keep only this** instead, which ignores everything before and after.
- **Nothing is permanent.** The file is never changed. The window only remembers the sections,
  as it does notes added or left out by hand. Each can be moved, switched off or removed, and
  there's undo.

To keep in mind:

- Ignoring and trimming are the same thing inside: a list of times to skip. Times stay those of
  the recording, so gaps aren't closed up. That would only matter for exporting an edited
  recording, which isn't the goal.
- A note that starts in an ignored section is left out, and says so in the **Left out** list.
  One that starts before it ends at its edge. Notes in ignored sections also shouldn't count as
  covering others, or towards the key.
- What basic-pitch says about the whole recording can be kept, so that changing a section shows
  right away. For long recordings, it should be possible to trim first and only listen to the
  rest. Those two pull in different directions, so try both on an hour of audio.
- Dragging in the picture already moves it sideways. Marking could be for the waveform only,
  where a click plays from there.
- Sections belong to one recording, so they don't go into presets. The command line needs its
  own way to give them, such as `--ignore 0:00-0:12`.
- They are lost when the window closes, until edits can be saved to a file (step 5).

## Playing the slices in the window

Play the instrument before exporting it, to hear if it's any good.

- **With the computer keyboard**, laid out as in Ableton Live: A to K are the white keys, and W,
  E, T, Y and U the black ones. Z and X change the octave, C and V how hard a key is hit.
- **With a keyboard on the screen**, below the picture, by mouse. Keys that sound light up. Keys
  with a slice of their own look different from those that borrow a neighbor's, and filled-in
  ones do too. Pointing at a key could light up its note in the picture, and the other way round.

It should sound like the exported `.sfz`, or it would mislead: the same slice for each key, the
same turns between takes or layers by loudness, and the same fade after letting go.

To keep in mind:

- Letters are also typed into fields, and Space, Return, Delete and the arrow keys already do
  something. So playing needs a switch that shows clearly when it's on.
- While a key is held down, the system sends it again and again. That has to count as one press,
  and may work differently on a Mac. Keyboards also differ in how many keys they notice at once.
- Slices are processed when they're first played, which takes a moment. The keyboard needs them
  ready beforehand, prepared in the background whenever the settings change.
- The delay between key and sound is what makes it feel playable. It has to be measured on a
  Mac.
- `sounddevice` brings all it needs on macOS and Windows, but on Linux PortAudio has to be
  installed. Without it, the window should still work, with today's playback and no keyboard.
- The on-screen keyboard takes up height that the notes need too, so it should be possible to
  hide it.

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

## A separate tool: slicing by words, and tuning them to keys

Find the words that are spoken in a recording and write one WAV per word, named after it
(such as `hello_001.wav`), instead of one per note. Then tune each word to a key, so that a
sentence can be played as a melody.

Slicing speech by pitch often cuts words off, so it mostly sounds like vocalizing. Cutting
at the edges of words keeps them whole, with their consonants. Pitch then only decides which
key a word goes on.

The steps:

1. Detect the words and when each is said.
2. Cut one slice per word.
3. Find the pitch that stands for the word as a whole, even if it goes up and down a lot:
   - Track the pitch through the slice, over the whole range of a voice.
   - Skip what has no pitch, such as "s" and "t".
   - Take the median, not the average, in semitones, and count louder and surer moments
     more. A glide at the end of a question then hardly changes it.
4. Move the whole word to the nearest note, or to a chosen key, keeping its formants.

These should be options, not fixed one way or the other. As in this tool, each would be a
setting with a default, on the command line, in the window and in presets. The defaults are
only suggestions:

| Option | Choices | Default |
| --- | --- | --- |
| What to cut by | word, phrase | word |
| Tuning | off, nearest note, a chosen key for each word | nearest note |
| How to find a word's pitch | weighted median, plain average, its longest steady part | weighted median |
| Melody within a word | keep (sounds spoken), flatten (sounds sung), or anything between | keep |
| Formants | keep, or let them move with the pitch | keep |
| Several words on one note | take turns, move to free keys nearby, keep only the best | take turns |
| Words without a clear pitch | put on spare keys untuned, tune anyway, leave out | spare keys |
| Order of the keys | by pitch, or in the order spoken | by pitch |

What a setting decides for all words should also be possible to change for a single one, as
notes can be added or left out by hand here.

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
- `estimate_offset_cents()` can't do step 3 as it is: it only looks close to a note that is
  already known. `rubberband_shift()` can do step 4.
- Many words will land on the same few notes, as a voice mostly stays within a small range,
  so the option for several words on one note matters more than it seems.

### Another mode of it: a phrase as a sample

Sometimes a word or a few words make a little melody of their own. Then the phrase itself is
the sample, as a vocal hook or loop in electronic music, rather than material for an
instrument. This mode keeps it whole, with its natural melody, and writes a clip that's ready
to use.

- **Find candidates:** cut by phrase, and list first those that sound most like a melody:
  clearly pitched, with steady notes and a range that's wider than flat speech. The user
  listens and chooses, or marks a phrase by hand.
- **Find its key and tempo**, as far as it has any, and put them in the file name.

As above, these should be options with a default:

| Option | Choices | Default |
| --- | --- | --- |
| Melody | as spoken, move the phrase as a whole to fit a key, pull each note to a scale | as spoken |
| How strongly to pull notes to the scale | 0-100% | to be found by ear |
| Length | as spoken, or stretched to a number of beats at a chosen tempo | as spoken |
| Loop | off, or on with a short crossfade | off |
| Output | one clip, the clip cut at its syllables or words, or both | one clip |

To keep in mind:

- Stretching is the same work as under "Changing the length of slices", and would be shared.
- Pulling each note to a scale needs a pitch shift that changes within the clip. The Rubber
  Band command line has `--pitchmap` for that, and `--timemap` for moving syllables onto the
  beat. Neither has been tried here.
- Speech has no steady tempo, so an estimate will often be wrong. It has to be easy to
  correct by hand.
