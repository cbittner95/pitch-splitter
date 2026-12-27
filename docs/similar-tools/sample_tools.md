# sample_tools: what pitch-splitter can learn

SampleTools (MIT, text in README only, no licence file) is most useful to pitch-splitter for export. Best takeaways: put the root note and loop into each WAV with a small smpl chunk (their writer miscounts the file size, so rewrite it), write a tiny DecentSampler preset, and store tuning as metadata instead of always resampling. Its loop finder is a sound simple method, but it never rejects a bad loop and its crossfade wraps the file's tail into early loops. Its re-synthesis can sustain short slices, but only after isolation. Its waveform view is a static matplotlib picture with no zoom or dragging, so pitch-splitter's Tkinter map is already ahead. Nothing was run; findings and bugs come from reading the code.

## 1. Write root note, fine tuning and loop into every WAV (smpl chunk)
*export · impact 5/5 · effort S · reimplement from the method (copying would bring the size bug; if copied, keep the MIT notice)*

**What they do.** After writing the WAV they append a 68-byte smpl chunk (root note, pitch fraction, optional forward loop) plus a loop label, then patch the RIFF size. The docstring says Kontakt and other software recognise it. Bug by byte count: they add 68 to the RIFF size but append 100 bytes (68 smpl + 32 LIST), and the LIST chunk declares 20 bytes while holding 24.

**What pitch-splitter could do.** Add wav_metadata.py with write_smpl(path, midi, cents=0, loop=None), about 30 lines using struct. Call it right after sf.write in pipeline.py:424. Skip the LIST label, write a loop record only when there is a loop, and set the RIFF size from the final file length. Check that an odd-sized 24-bit mono data chunk has its pad byte before appending. Test by walking the chunks and reopening with soundfile, then check by hand whether Ableton uses the values; I found no evidence here that it does.

Evidence:
- `ReposToStudy/sample_tools-master/tools/utils.py:20 - append_metadata(), docstring claims Kontakt recognises the result`
- `ReposToStudy/sample_tools-master/tools/utils.py:47 - riff_size += 68, although the LIST chunk is appended too`
- `ReposToStudy/sample_tools-master/tools/utils.py:86-119 - field order of smpl, then LIST/adtl/labl with declared size 20`
- `ReposToStudy/sample_tools-master/tools/utils.py:92-98 - negative cents become note-1 and cents+100`
- `pitch_splitter/pipeline.py:424 - sf.write() is the last thing done to each WAV`

## 2. Write a minimal DecentSampler preset next to the .sfz
*export · impact 4/5 · effort S · reimplement from the method*

**What they do.** Builds XML with ElementTree: DecentSampler > groups > group > sample. Each sample gets a relative path, rootNote, loNote, hiNote and, when needed, loVel/hiVel, seqPosition/seqLength, tuning and loop attributes. Most of the 1,355-line file is backgrounds, knobs, MIDI CCs and effects.

**What pitch-splitter could do.** Add write_dspreset() to export.py, about 35 lines, reusing group_by_pitch(), key_zones() and velocity_ranges(). Write one <group> per pitch with seqMode, a release value and its samples. Add a write_dspreset option in settings.py and list it in pipeline.py's `written` files so cleanup still works. Leave out the ui element at first and confirm in the real player that it loads without one.

Evidence:
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:336 - root element with minVersion`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:771-776 - seqMode is round_robin/random or always`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1048-1094 - all essential sample attributes`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1230-1233 - XML writer`
- `pitch_splitter/export.py:74-102 - write_sfz() already computes the same zones and groups`

## 3. Offer tuning as metadata instead of a rubberband pass
*sound · impact 4/5 · effort S · idea only*

**What they do.** They keep the measured pitch fraction with the sample and write its negative as a per-sample tuning value in the preset, so the audio is not processed. An instrument-wide mode can also shrink each sample's deviation from the average to a chosen number of cents, which keeps some natural variation.

**What pitch-splitter could do.** Add a setting such as pitch_correct_by = audio | instrument. In instrument mode, processing.py only stores pitch_offset_cents, and export.py writes tune= in the SFZ, tuning= in the dspreset and the fraction in the smpl chunk. Keep audio mode as the default, because dragging a bare WAV into Ableton may ignore the metadata. Filled-in notes still need rendered audio if they must work as separate WAVs.

Evidence:
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1056-1062 - tuning = -pitch_fraction/100`
- `ReposToStudy/sample_tools-master/tools/instrument_utils.py:236-288 - pitch_fraction() modes, including mean_scale`
- `ReposToStudy/sample_tools-master/tools/instrument_utils.py:571-610 - mean_pf()`
- `pitch_splitter/processing.py:240-254 - pitch_correct() always renders the shift through rubberband`

## 4. Optional loops: zero-crossing pair search with a real quality limit
*sound · impact 3/5 · effort M · reimplement from the method*

**What they do.** Collects upward zero crossings, tries up to about n_cues start/end pairs, and keeps the pair whose 10 ms windows differ least (mean absolute difference divided by the end window's standard deviation). There is no pass mark. If no pair can be tested, it quietly returns nearly the whole file as the loop.

**What pitch-splitter could do.** Add looping.py with find_loop(x, sr, midi) returning (start, end, error) or None, run only on isolated slices. Improve on the method: window of at least 2 to 3 periods of the known note, loop length near a whole number of periods, search inside the steady part, add a level-difference penalty, and refuse when the error is too high or the slice too short. Vectorise the start search with numpy. Default off, since earlier tests showed loops rarely work on real-song slices.

Evidence:
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:338 - upward zero crossings`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:365-373 - candidate thinning to n_cues combinations`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:426-430 - score and best pair`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:382 - whole-file defaults, returned at line 444 if nothing was compared`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:391 - worker.is_stopped() fails with the default worker=None`

## 5. Bake the loop crossfade into the audio, with a safe lead-in check
*sound · impact 3/5 · effort S · copy with notice (apply_crossfade, about 60 lines) after fixing the limit, or reimplement*

**What they do.** Shifts the audio by one loop length and fades it in before the loop end, so the end of the loop becomes the audio just before the loop start. It then fades back after the loop end so a released tail continues smoothly. Bug: the fade is limited by loop_end, not by the audio available before loop_start, so np.roll can wrap the file's tail into the loop.

**What pitch-splitter could do.** In looping.py write crossfade_loop(x, start, end, fade) with fade = min(wanted, start - attack_end, end - start), and refuse if that is under one period of the note. Run it after pitch correction and before the final fades in process_take(). Baking the fade makes the loop work in players without a crossfade feature. Then write loop_mode, loop_start and loop_end in the SFZ, plus the smpl chunk.

Evidence:
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:490-513 - fade built, np.roll shift, mix`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:490 - limit uses loop_end instead of loop_start`
- `ReposToStudy/sample_tools-master/tools/dspreset_to_sfz.py:527-529 - loop crossfade removed because Sforzando does not support it`
- `ReposToStudy/sample_tools-master/README.md:14 - sfizz recommended for the crossfade loop feature`

## 6. Experimental sustain: rebuild the loop from the note's own spectrum
*sound · impact 3/5 · effort M · reimplement from the method*

**What they do.** Takes one FFT of a sample region, stretches the magnitudes to a chosen duration, gives random phases to everything except bins at the known note's harmonics, and inverts it. The result loops without a seam because an inverse FFT is periodic. It is crossfaded in after the original attack.

**What pitch-splitter could do.** Prototype only, after the isolation step ships. Use the note's measured partials to build a 1 to 2 s periodic tail, with atonal_mix near 0 so bleed is not frozen into a drone. Match level at the join and crossfade from the real attack. Expect a static sound with no vibrato or decay. At 2 s, bins are 0.5 Hz apart, so truncation can make a 100 Hz partial up to about 9 cents flat; round, or choose a duration that fits the note.

Evidence:
- `ReposToStudy/sample_tools-master/tools/fft_resynth.py:95-123 - magnitude stretch, random phases, harmonic bins kept, inverse FFT`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:203-214 - original attack crossfaded into the looped synthetic tail`
- `ReposToStudy/sample_tools-master/tools/fft_resynth.py:115 - harmonic frequency truncated, not rounded, to a bin`
- `ReposToStudy/sample_tools-master/tools/fft_resynth.py:86 - the window is applied in place, which changes the caller's array`

## 7. Free round robins by borrowing neighbouring notes in the preset
*export · impact 3/5 · effort S · reimplement from the method*

**What they do.** For notes with one sample, offsets such as -1, 0, +1 add the neighbouring samples to the same key zone, each keeping its own root note so the player transposes it. At the ends of the keyboard they pick another neighbour, so a sample is not repeated. No audio is rendered.

**What pitch-splitter could do.** Add an optional borrow_round_robins setting. In export.py, for a pitch with one real take, add regions that use the nearest real takes within 2 semitones with pitch_keycenter set to their own pitch and lokey/hikey of this zone. Skip filled-in copies as sources. Move pitch_keycenter from <group> to <region> in write_sfz() for this. Off by default, since neighbours from a mix may carry different bleed.

Evidence:
- `ReposToStudy/sample_tools-master/tools/instrument_utils.py:501-511 - rr_ofs_from_count()`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1021-1054 - neighbour lookup and edge handling`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1072-1073 - seqPosition per offset`

## 8. Set velocity limits from the takes, and allow layers plus round robins
*export · impact 3/5 · effort S · idea only*

**What they do.** Each layer runs from just above the previous layer's velocity up to its own, using velocities read from file names or tags. Round robins can exist inside a velocity layer, and key zones are computed separately for each layer.

**What pitch-splitter could do.** In group_by_pitch(), cluster takes by rms_db (for example within 2 dB) into layers and make the takes inside a layer round robins. Replace the even split with limits based on the loudness steps, keeping an even split as fallback. This stops two nearly equal takes from becoming a soft layer and a loud layer.

Evidence:
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1064-1069 - extend_note_range() reused in 'down' mode for velocity`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1077-1080 - sequence length per group, velocity and note`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1017-1018 - zones use only that layer's notes`
- `pitch_splitter/export.py:47-56 - velocity_ranges() splits 1-127 evenly whatever the loudness`

## 9. Small loop-join picture
*visual · impact 2/5 · effort S · idea only*

**What they do.** Overlays about 200 samples around the loop start and the loop end in two colours with a line at the join, so a mismatch is visible at once. It is a static matplotlib dialog.

**What pitch-splitter could do.** Only if loops are added: draw the same overlay on a small Tk canvas beside the selected note in the window, using two canvas lines and no matplotlib. Show about four periods of the note instead of a fixed 200 samples.

Evidence:
- `ReposToStudy/sample_tools-master/tools/waveform_widgets.py:211-241 - the two slices, padding and overlay`
- `ReposToStudy/sample_tools-master/tools/base_tool_UI.py:255-265 - opened for the selected file with disp_len=200`

# Questions and answers

## 1. How exactly is a loop found, scored, crossfaded and written? What breaks for slices of 0.2 to 1 s?

FOUND: audio is averaged to mono, upward zero crossings are listed, and the list is thinned so start x end pairs stay near n_cues (90,000 by default). Defaults: 100 ms minimum loop, 10 ms window centred on the crossing. SCORED: mean absolute difference of the two windows divided by the end window's standard deviation; lowest wins. No threshold, no preference for longer loops or whole periods, and no pitch check. Loop end is saved as end-1 because it is inclusive. OPTIONAL: the loop region is flattened first by dividing by its envelope (at the defaults -6 to -30 dB, up to 24 dB of boost), blended so the attack keeps its original shape; an exact-repeat search by hashing can run first. CROSSFADED: audio delayed by one loop length is faded in before loop end and out after it. WRITTEN: soundfile writes the WAV, then an smpl chunk is appended; FLAC uses tags.

SHORT SLICES: (a) if the slice is too short for min_len, nothing is compared and nearly the whole file is returned as a loop; (b) a 10 ms window is shorter than one period below 100 Hz; (c) the fade can wrap the file's tail into the loop when the lead-in is shorter than the fade (the function default is half the loop, the window default 5%); (d) decaying notes need the flattening, which also lifts bleed; (e) the attack may fall inside the loop or fade unless the optional range limits are set. Trim modes 'start' and 'all' also zero loopStart before subtracting it, leaving a wrong loop end.

Evidence:
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:302-444 - search_loop()`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:28-33 - default settings`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:117-126 - envelope flattening`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:382 - whole-file fallback values`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:447-469 - hashing search`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:473-534 - apply_crossfade()`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:240-249 - loopStart zeroed before loopEnd is adjusted`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:276-292 - writing`
- `ReposToStudy/sample_tools-master/tools/loop_tool_UI.py:58-62 - window defaults: 100 ms, 10 ms, 5% fades`

## 2. How do mutate.py and fft_resynth.py work, and would they help short slices or filled-in notes?

MUTATE: finds energy peaks at least 0.1 s apart, splits the sound into noise and tone by repeated median filtering across 65 frequency bins of an 8192-point STFT, then for each variant randomises timing, pitch and level at those points, separately for noise and tone, using rubberband time and pitch maps. It mixes them, matches the original RMS, trims and fades. Defaults: timing +/-50% for both; pitch +/-2 semitones for noise and +/-0.05 for tone.

Verdict: weak fit. An 8192-sample frame is about 186 ms at 44.1 kHz, most of a 0.2 s slice, so the split smears the attack. In a mix the 'tone' part includes other notes. It costs two rubberband runs per variant. If wanted at all, use a far gentler version (level and a few cents) on isolated slices; borrowed neighbours are cheaper.

FFT_RESYNTH: replaces the loop or everything after the attack with a seamless synthetic texture built from one averaged spectrum. It could extend isolated short slices, but it removes vibrato and decay, and on a raw mix it freezes the bleed into a drone. For filled-in notes it does not fix pitch-shift artefacts; it could only lengthen them. No measured quality results were found in the README or in the modules I read.

Evidence:
- `ReposToStudy/sample_tools-master/tools/mutate.py:126-139 - cues and noise/tonal split`
- `ReposToStudy/sample_tools-master/tools/mutate.py:151-213 - per-variant time map, pitch map, level and RMS match`
- `ReposToStudy/sample_tools-master/tools/mutate.py:32-37 - default sizes and random amounts`
- `ReposToStudy/sample_tools-master/tools/mutate.py:427 - median filter size (65, 1)`
- `ReposToStudy/sample_tools-master/tools/fft_resynth.py:71-127 - whole resynthesis`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:203-236 - loop_tail, loop and all mix modes`
- `ReposToStudy/sample_tools-master/README.md:346-355 - stated uses of the Mutate Tool`

## 3. What do its DecentSampler files contain, and what is the least pitch-splitter would have to write?

CONTENTS: a DecentSampler root with minVersion 1.13.1; tags, effects (gain, low-pass, reverb or convolution), midi (CC 11, 1 and 91 bound to controls), and ui (background image, tab, keyboard colours, knobs for expression, cutoff, reverb, ADSR, velocity tracking and group volume); then groups. Each group carries name, seqMode, trigger, tags and optional envelope; each sample carries path, rootNote, loNote, hiNote, tuning, loVel/hiVel, seqPosition/seqLength, loopEnabled/loopStart/loopEnd and loop crossfade.

LEAST (my judgement, to be checked in the player, not stated by this repo): DecentSampler > groups > group > sample with path, rootNote, loNote, hiNote. Add seqMode="round_robin" with seqPosition and seqLength only for several takes, loVel/hiVel for layers, loop attributes only for loops, and release. Paths are relative to the preset with forward slashes, so bare file names work with pitch-splitter's folder. Knobs are optional; a release and a low-pass knob would be a sensible second step. A .dslibrary is made here by zipping the preset folder and renaming it.

Evidence:
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:30 - version 1.13.1`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:336-348 - root, tags, effects, midi, ui, keyboard`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:410-415 - expression binding and CC 11`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:474-479 - low-pass and CC 1`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:767-820 - group attributes`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1048-1120 - sample attributes`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1332-1338 - zip renamed to .dslibrary`

## 4. How does it fill key ranges and pick velocity layers, compared with key_zones() and velocity_ranges()?

KEYS: extend_note_range() has modes mid, up, down and none. Its mid mode meets halfway like key_zones(), with one difference: when a key is equally far from two roots, theirs gives it to the upper root (played lower), pitch-splitter to the lower root (played higher). At the outer ends they can go twice the average gap past the samples ('autox2'), use offsets, fixed limits or an instrument range file; pitch-splitter always uses 12 semitones. The range file holds MIDI ranges for named instruments and has an error: Tubular Bells is [81,79].

VELOCITY: they map each layer up to its own known velocity, allow round robins inside layers, and compute key zones per layer. pitch-splitter sorts takes by loudness but splits 1-127 evenly and offers round robins or layers, never both. pad_vel() fills notes missing from the softer layers with samples from the next louder one.

pitch-splitter's key_zones() is fine as it is. The velocity part is worth improving.

Evidence:
- `ReposToStudy/sample_tools-master/tools/instrument_utils.py:430-473 - extend_note_range()`
- `ReposToStudy/sample_tools-master/tools/instrument_utils.py:514-556 - limit_from_notes()`
- `ReposToStudy/sample_tools-master/tools/instrument_utils.py:191-234 - pad_vel()`
- `ReposToStudy/sample_tools-master/tools/smp_to_dspreset.py:1064-1069 - velocity ranges`
- `ReposToStudy/sample_tools-master/instr_range_cfg.json:44 - reversed Tubular Bells range`
- `pitch_splitter/export.py:34-56 - key_zones() and velocity_ranges()`
- `pitch_splitter/export.py:68-70 - layers sorted by rms_db`

## 5. How much code is a zoomable waveform with draggable markers here, and what does PySide6 give that Tkinter lacks?

There is none. waveform_widgets.py is 288 lines: two static matplotlib dialogs and a test window. Loop and cue markers are fixed lines, any key closes the dialog, and a search of tools/ found no mouse-press, mouse-move, wheel, graphics-view or matplotlib-event code. pitch-splitter's 420-line note_map.py already has click, pan, wheel zoom and keyboard movement, so it is ahead.

In this repo PySide6 provides thread-pool workers with signals (a 70-line file), file drag and drop, context menus, tooltips and a dark theme. Matplotlib supplies the drawing, not Qt. Nothing here justifies a port. Draggable note edges can be added to the existing Tk press/drag/release handlers.

If the worker idea is borrowed, fix two things: errors are only printed, so the window shows no failure, and 'running' is set only once the thread starts, so a quick second click could start a second job.

Evidence:
- `ReposToStudy/sample_tools-master/tools/waveform_widgets.py:100-133 - min/max preview and fixed marker lines`
- `ReposToStudy/sample_tools-master/tools/waveform_widgets.py:135-137 - any key closes the dialog`
- `ReposToStudy/sample_tools-master/tools/worker.py:46-59 - run(), errors only printed`
- `ReposToStudy/sample_tools-master/tools/base_tool_UI.py:193-208 - as_worker() and its running check`
- `pitch_splitter/gui/note_map.py:351-392 - press, drag, release and wheel handlers`

## 6. Functions worth copying: lines, dependencies, bugs or weak spots

LICENCE: the README says "MIT License" and "Copyright (c) 2024 Michel 'Mitch' Pecqueur", followed by the permission text. There is no separate licence file in the repo. Copies need that notice.

- metadata_to_bin + append_metadata, utils.py:20-121, needs soundfile, as_chunk, pitch_fraction_to_bin. Use the layout, not the code: RIFF size 32 bytes short, LIST size 4 short, loop record written even with 0 loops, safe to run only once per file.
- apply_crossfade, loop_sample.py:473-534, numpy + lerp, smoothstep, q_exp, q_log. Good idea; fix the lead-in limit.
- search_loop, loop_sample.py:302-444, numpy + helpers at 538-583. Python double loop, no quality limit, crashes with worker=None.
- fft_resynth + get_harmonic_series, fft_resynth.py:21-170, numpy, scipy, soxr, soundfile. Truncated bins, changes its input, resets numpy's global random seed.
- extend_note_range, instrument_utils.py:430-473, no imports. Works, but key_zones() is simpler.
- rr_ofs_from_count, instrument_utils.py:501-511, no imports. Trivial.
- read_chunk, sample_utils.py:595-628, struct only. Good for a test of the smpl writer; it reads whole chunks into memory.
- crossfade_clips, crossfade_utils.py:15-63, numpy + 3 helpers. Works, but equal-power fades can bump the level when both sounds are in phase.
- fine_tune, pitch_detect.py:193-284, tests +/-50 cents by self-similarity around a known note. Not worth it: it analyses one short spot, any other note in the slice affects it, it opens graphs by default, and reading partials already tested better.
- mutate, mutate.py:29-285, needs pyrubberband, soxr, scipy. Not worth copying; also 'smp.LoopEnd' is a typo at line 256.

Evidence:
- `ReposToStudy/sample_tools-master/README.md:368-384 - licence text`
- `ReposToStudy/sample_tools-master/tools/utils.py:20-121 - smpl writer`
- `ReposToStudy/sample_tools-master/tools/loop_sample.py:473-583 - crossfade and helpers`
- `ReposToStudy/sample_tools-master/tools/fft_resynth.py:91-170 - seeds, bins, harmonic series`
- `ReposToStudy/sample_tools-master/tools/instrument_utils.py:430-511 - zones and offsets`
- `ReposToStudy/sample_tools-master/tools/sample_utils.py:595-628 - chunk reader`
- `ReposToStudy/sample_tools-master/tools/crossfade_utils.py:15-63 - clip crossfade`
- `ReposToStudy/sample_tools-master/tools/pitch_detect.py:193-284 - fine_tune()`
- `ReposToStudy/sample_tools-master/tools/mutate.py:256 - LoopEnd typo`

# Avoid

- Porting the window to PySide6 because of this repo: its waveform view is static matplotlib (tools/waveform_widgets.py:100-133) and does less than gui/note_map.py.
- Copying append_metadata() unchanged: the RIFF and LIST sizes are wrong (tools/utils.py:47 and 115-119).
- Accepting any loop the search returns: it has no quality limit and falls back to nearly the whole file (tools/loop_sample.py:382).
- Running mutate.py's default +/-50% timing changes and 8192-point split on slices of 0.2 to 1 s, or on slices that still contain other notes (tools/mutate.py:32-37).
- Using fft_resynth on un-isolated mix slices: other notes would be frozen into a steady drone.
- Using pandas for the instrument model (tools/instrument_utils.py:12); pitch-splitter's Take lists are enough.
- Copying create_dspreset() whole: it is tied to background images, fonts and GUI callbacks (message_callback is used unguarded at tools/smp_to_dspreset.py:1217), and it puts the computer user name in the preset tooltip when INFO.txt is missing or empty (line 1191).
- Copying create_dslibrary()'s fixed temp folder name: it writes into and then deletes a folder in the system temp directory named after the instrument, without checking whether it already exists (tools/smp_to_dspreset.py:1297-1339).
- Scaling a single sample down on its own when it clips after looping (tools/loop_sample.py:253-255): it changes that note's level relative to the others.
