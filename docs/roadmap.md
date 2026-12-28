# Roadmap

What to build next, and why. It comes from a [study of four similar tools](similar-tools/README.md) in December 2026, and step 2 from Calvin's own goals. More detail on the ideas marked *(ideas)* is in [ideas.md](ideas.md). Working experiments for many steps are in [prototypes/](../prototypes/README.md).

Do one item at a time, and check each with `python -m quality` and by ear.

Sizes: **S** is a small change in one or two files, **M** a new module with tests, **L** touches most of the app. Two terms:

- **Covered:** how much of a slice has other notes sounding over it.
- **Replay score:** how close an instrument, cut from the first half of a recording, comes to playing the second half. 1 is a perfect match.

## 1. Stop harming the sound

- [x] **Test pieces and scores** that ship with the project: `python -m quality`.
- [x] **New pitch reader** (`tuning.py`). It takes two readings, and leaves a slice alone if they differ by more than 10 cents. Known limit: notes with strong vibrato, about ±25 cents or more, are left alone.
- [x] **Retune by plain resampling instead of Rubber Band** (`retune()` in `processing.py`). Shifting a slice and back changed its spectrum by 2.3 dB with Rubber Band, and by nothing measurable this way. Slices get up to 3% shorter. As that shifts their timing a little, the replay score fell by 0.002. Filled-in notes are moved much further, so they keep Rubber Band.
- [x] **Add a little silence before looking for notes** (`_with_silence()` in `detection.py`). basic-pitch 0.4.0 skips the end of a recording, about 0.4 s per minute. With silence after it, notes in the last two seconds of six test clips were found 41 of 44 times instead of 31, and earlier notes stayed the same.
- [x] **Limit basic-pitch's "melodia trick"** (`_to_notes()` in `detection.py`), which makes notes of sound that has no clear start. Turning it off, as planned, lost slow swells: with a fade-in of 1.5 s, only 24 of 64 notes were still found. So its notes now need a confidence of 0.5, which keeps all 64. On the test pieces, 195 false notes became 181 and 12 slices without a real note became 5, with no more notes missed. A fix keeps the strongest note of a recording from being overlooked. Not tried on real recordings yet.
- [x] **Turn on `snap_edges`.** In a blind test of 20 pairs, it won 19 and tied one. These were chosen because they clearly differ: 5 that started late, 5 with a click of the next note at the end, 5 that now start early and 5 of real singing. There was one listener. On 40 test pieces, slices that catch another attack at their end went from 47% to 8%, and those starting over 30 ms late from 17% to 14%. The cost: 9% start over 30 ms early instead of 4%, mostly on the first note of a strummed chord, and those won all 5 of their pairs. As slices are shorter, the replay score fell by about 0.01.
- [ ] **A "one note at a time" setting** for bass, voice and solo lines (S). StemDeck reports bass accuracy going from 0.54 to 0.77 with its bass preset, mostly thanks to this rule.
- [ ] **A speech recording in the tests** (S). Gliding speech may often make the two pitch readings differ. If so, speech needs a reader that follows a moving pitch: `moving_pitch.py`.
- [ ] **A "Speech / glitch" preset** *(ideas)* (S), in `STARTING_POINTS` in `gui/settings_panel.py`. Choose its settings after the changes above, as those alter which notes are found, and start from the ones in ideas.md. First judge the 110-slice version by ear.

## 2. Choose what to sample, and play it

This comes before cleaning because it makes the later steps easier to judge: on parts of real songs, and by playing.

- [x] **Trim a recording, and ignore sections of it** (M). Drag over the waveform to mark a section that gives no slices, or to keep only that part. The recording itself never changes, and every section can be changed, switched off or removed at any time.
- [ ] **Listen only to the part that's kept, in long recordings** *(ideas)* (S). The whole recording is still searched for notes, which takes 6 s for 6 minutes but 81 s for 20.
- [x] **Playback through `sounddevice`** (M). It can mix several sounds, stops with a 5 ms fade instead of a click, and switching **With processing** lets you compare at once. Without `sounddevice`, the outside program still plays one sound at a time. Settings that change while slices play are heard from the same moment on. The sound comes from a small program of its own: inside the window's program, it was held up by as much as 113 ms on a Mac (M1). Now it never waits longer than usual there, and a sound starts 26 to 122 ms after the call, plus 30 ms for the built-in speakers. The very first one once took 3.5 s. Bluetooth earbuds add much more: about 190 ms in all.
- [x] **One description of the instrument, shared by all writers** (S). `write_sfz` and `write_sampler_map` now use one plain-Python description of zones, velocity ranges and round-robin positions. It also answers which slices play for a key and velocity. `pipeline.py` keeps the instrument writers in one list. The keyboard and later export formats can use the same description.
- [ ] **Play the slices with the computer keyboard** *(ideas)* (S), laid out as in Ableton Live. It should sound like the exported instrument. Needs the two items above.
- [ ] **A keyboard on the screen** *(ideas)* (M), to play with the mouse. It lights up what sounds, and shows which keys have a slice of their own.

## 3. Clean heavily covered slices, then pick longer ones

- [ ] **Clean slices that are at least 60% covered** (M). Keep only what sits on the note's own overtones. In a blind test, the cleaned version won for 7 of 8 of these. Leave cleaner slices alone: there was nothing to gain. Prototype: `isolate.py`, 0.05 to 0.2 s per slice.
  - Use full strength, without a slider. The gentle version was never picked.
  - Follow a moving pitch only when it's certain (`isolate_moving.py` isn't careful enough yet).
  - Use the same filter on both stereo channels.
  - Find out why low notes do worse.
  - Don't call it "isolation" in the code: `takes.py` uses that word for a score.
  - Before it becomes the default, it should pass a second blind test: 16 new heavily covered slices, "as now" against "cleaned", with at least 12 wins.
- [ ] **Two ways to listen** (S): a switch on each note, "In the song" / "On its own", and a button that plays the song with its own samples, "Hear it play itself". The button can use the player from step 2.
- [ ] **Rebuild what cleaning damages** (M). Cleaned notes were in tune, but glitchy, flat and muffled. Copying an overtone straight from the recording whenever no other note shares it cut the flicker by about a third on three piano pieces. Overall, those slices came only slightly closer to the true notes. Try it on real recordings first. Prototype: `rebuild_overtones.py`.
- [ ] **Let length count more in picking the best take** (S). Today's score prefers uncovered takes, and those are short. On three dense recordings, typical slices went from 0.21–0.45 s to about 0.5 s, and the replay score rose by about 0.1 together with cleaning. The weights tried: confidence 0.30, isolation 0, loudness 0.20, length 0.45, peak 0.05. The replay score favours length, so ears should decide.

After that, let people change the length of slices *(ideas)*:

- [ ] **Make all slices the same length** (M): cut the end off longer ones, stretch shorter ones. Needs a limit or a warning, since 0.2 s to 1 s is five times as long.
- [ ] **All longer or shorter by the same factor** (S).
- [ ] **Flatten the pitch within a slice** (M), so speech sounds more like a melody. Rubber Band has `--pitchmap`. Not tried yet.

Do stretching and large pitch shifts in one pass. `rubberband_shift()` cuts or pads its result to the original length, which has to change.

## 4. The last step into a sampler

Cleaning has to come first. In the test below, every key played the right slice at the right pitch, but it sounded wrong, because in 11 of 17 slices the note itself was only 5 to 37% of the sound.

- [ ] **One Ableton Simpler file (`.adv`) that plays every slice** (S). Live's own Grand Piano works this way, in what its documentation calls [multisample mode](https://docs.cycling74.com/apiref/lom/simplerdevice/). Tested in Live 12 Lite on 37 keys. Prototype: `live_simpler.py`.
- [ ] **Fade slices out over 30 to 80 ms instead of 10** (S). On real recordings, a typical slice stops while it's only 1 to 6 dB below its loudest moment.
- [ ] **Velocity ranges from measured loudness**, and an envelope that suits plucks (S).
- [ ] **Random takes:** each key press plays any of a note's takes *(ideas)* (S). SFZ can play at random, and Simpler files have round-robin and random settings. Neither is tested.
- [ ] **A check of the finished export** (S). Do all files exist, and do roots and zones agree?

## 5. Editing

- [ ] **Write the notes to a MIDI file, and read one back** (S). Notes could be corrected in any piano roll before an editor exists here.
- [ ] **Project and edits in plain Python modules, saved to a file** (M). Picks and ignored sections are lost when the window closes. Keeping this out of the window also makes a later switch to Qt easier.
- [ ] **Drag note edges, click to split, undo** (M). PitchNet shows a simple way: a 6-pixel grab zone and a cut line on hover.
- [ ] **Set the length of a single slice by hand** *(ideas)* (S). Needs the stretching from step 3.

## 6. Picture and guidance

The [mock-up](window-design/note-map.png) shows the first three. The sketches and texts next to it are suggestions by Muse, another AI model.

- [ ] **Give the notes more room** (S). In the default window a box was 3 pixels high. Let the map take two thirds of the space it shares with the tables, and fit it to the pitches in view.
- [ ] **Hollow boxes for rejected notes** (S). Pointing at a reason in the legend lights up its notes.
- [ ] **A clearer keyboard beside the notes, and orange along the covered part of a slice** (S). Show the orange only once zoomed in: across a whole song it made slices harder to find.
- [ ] **A note's overtones on hover** (S).
- [ ] **Preview while dragging a slider** (M). Only the colours change until you let go.
- [ ] **Spectrogram behind the notes** (M). In Tkinter: 0.4 s for three minutes of audio, then 10 ms per zoom step.
- [ ] **Guide mode:** click anything and it explains itself (S).
- [ ] **Error messages with a next step** (S). A failed file only says "failed (see log)" today.
- [ ] **"Export 23 slices" instead of "Export"** (S), with "Hear it play itself" as the biggest button after a run.

## Later

- **Sustain loops** *(ideas)*. Try stretching first: at most 18% of the slices from three music recordings looped smoothly, even after cleaning. Speech is untested.
- **A newer note detector**, or stem separation. Try either by hand first. Never bundle Demucs's weights: [their licence is unclear](https://github.com/adefossez/demucs#license).
- **Playing with a MIDI keyboard.** A small step once the computer keyboard works, but it needs another library.
- **An app bundle**, if other people are to use it, and **Qt**.
- **Root notes in the WAVs, and a DecentSampler file**, only if someone asks. DecentSampler can import SFZ itself.
- **Slicing by words** *(ideas)*, as a separate tool. Smallest version first: one WAV per word, without tuning.

## Not worth doing

- **A web interface.** StemDeck's has about 132,000 lines of JavaScript. All of pitch-splitter had 5,200 lines.
- **Rewriting the window now.** Tkinter is fast enough.
- **Files for Ableton's Sampler.** It needs Live Suite, and Simpler does the job in Lite.
- **Smarter take ranking or blending detector windows.** The first is close to its limit, and the second gained nothing.

## Loose ends

- **There is no licence file**, so nobody else may legally reuse the code. MIT would fit.
- **The automatic tests only run on Linux**, while the project is developed on a Mac.
