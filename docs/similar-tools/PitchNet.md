# PitchNet: what pitch-splitter can learn

PitchNet's separation core is the same family as your prototype: harmonic NMF on known notes. What lifts it is around the core: per-frame partial frequencies snapped to real peaks, stretched partials, half-second templates, a fixed noise floor, and above all sharing out what no note owns (attack noise, room, tail). By the authors' numbers, that last step raises one kept note from 5.8 to 9.6 dB. Most detector experiments failed or gained about 0.01 F1. Octave doublings stay unsolved, near 0 dB. The cheap wins for pitch-splitter are a reproducible test corpus with one-to-one note scoring, harmonic guides on hover, and a live note threshold. The command-line tool can be called like rubberband, but it cannot take pitch-splitter's own note list. All code is AGPL, so reimplement from the published methods.

## 1. Give each isolated note its share of the attack, room and tail
*sound · impact 5/5 · effort M · reimplement from the method*

**What they do.** After NMF, the part of each bin that no note explains is divided among the notes sounding. A note's claim is its level times its partials widened to half their spacing, with a 0.05 floor. In the first 80 ms, whatever grew compared with just before the note goes to the notes starting there. The claim fades in over 50 ms before the note and lasts 2 s after it, decaying with a 0.3 s constant. Authors' numbers: one note kept and the rest muted goes from 5.8 to 9.6 dB SDR. In chords struck together it can take part of a neighbour's attack; the worst cases lost up to 12.7 dB.

**What pitch-splitter could do.** When the NMF prototype becomes a module (say isolation.py, called from pipeline.cut_takes before the Take is built), compute rest = 1 - sum of all note masks and add this shared part to the wanted note's mask. Keep it switchable in settings.py and compare it with plain masks on the test corpus, reporting chords struck together separately.

Evidence:
- `Source/Audio/Polyphonic/PolyRenderer.cpp:365 - 0.05 s lead-in and 2 s tail for the claim`
- `Source/Audio/Polyphonic/PolyRenderer.cpp:597 - tail decay 0.3 s, floor 0.05, widths 0.5 and 0.05 of partial spacing, onset floor 0.1`
- `Source/Audio/Polyphonic/PolyRenderer.cpp:732 - 'grown' = 1 - before/current, clamped to 0..1, drives the attack share`
- `docs/polyphonic-editing.md:166 - 5.8 to 9.6 dB for one note kept (259 held-out notes)`
- `docs/polyphonic-editing.md:173 - warning on notes that start together, up to 12.7 dB worse`

## 2. Follow each partial frame by frame, with stretch, to cure the vibrato weakness
*sound · impact 5/5 · effort M · reimplement from the method*

**What they do.** Each note carries one f0 per frame. Harmonic h is expected at h*f0*sqrt(1+B*h^2), then moved to the nearest measured spectral peak if that is close enough. The f0 comes from partials 1 to 6: discard those over 1% from their median, take an amplitude-weighted mean, then a 3-frame median. B is one weighted fit per note, limited to 0 to 0.002. Templates are per 0.5 s segment and smoothed between segments, while the gain is free per frame.

**What pitch-splitter could do.** In the isolation module, replace fixed harmonic bands with these moving kernels, starting from basic-pitch's pitch and time and the partial reader you already tested. Use a 4096 Hann window with hop 512, 40 KL updates, and a 41-bin running median as a fixed noise component. The per-frame f0 and B can also replace pYIN in processing.py.

Evidence:
- `Source/Audio/Polyphonic/PolySoundModel.cpp:68 - stretched partial position`
- `Source/Audio/Polyphonic/PolySoundModel.cpp:75 - snap tolerance: max(1 bin, 1%), capped at 0.35 of f0`
- `Source/Audio/Polyphonic/PolySoundModel.cpp:180 - template smoothing 0.25/0.5/0.25 across segments`
- `Source/Audio/Polyphonic/PolyExtraction.cpp:642 - f0 from the median and weighted mean of partials`
- `Source/Audio/Polyphonic/PolyExtraction.cpp:672 - fit of B, clamped to 0..0.002`
- `Source/Audio/Polyphonic/PolyEngine.h:103 - 40 iterations, 40 harmonics, half width 3 bins, 0.5 s segments, 12 kHz limit`

## 3. A small reproducible corpus with one-to-one note scoring
*testing · impact 4/5 · effort S · reimplement from the method*

**What they do.** Mixtures are built from real single-note recordings (Salamander piano, VSCO 2 CE), so true notes and stems are known. A match needs pitch within 0.5 semitone and overlap above 30% of the shorter note, each note used once. Separation is SDR against the stem. Separate seeds are kept for training, validation and test, plus a repeated-note set. Changes are judged with paired bootstrap intervals over mixtures.

**What pitch-splitter could do.** Add a tools/ folder outside the package with make_corpus.py (30 chords, 12 repeated notes, 8 fixed pieces, fixed seeds) and score.py. score.py should call detection.detect_notes, pipeline.choose_notes and pipeline.cut_takes, then report note F1, onset F1 at 50 ms and SDR per kept slice, before and after a change. scipy's linear_sum_assignment can replace their hand-written matcher.

Evidence:
- `tools/polyphonic/research/make_corpora.py:28 - nearest sample, resampled to the pitch, levelled by RMS`
- `tools/polyphonic/research/make_corpora.py:92 - 24 chord shapes, including octaves`
- `tools/polyphonic/research/make_corpora.py:133 - repeated-note mixtures`
- `tools/polyphonic/research/evaluate.py:64 - match rule`
- `tools/polyphonic/research/evaluate.py:40 - SDR formula`
- `docs/testing/polyphonic-quality-iteration.md:94 - 2,000 paired bootstrap resamples`
- `tools/polyphonic/research/fetch_samples.sh:3 - about 95 MB of samples, CC BY 3.0 and CC0`

## 4. Show a note's harmonics on hover and light up its possible ghosts
*visual · impact 4/5 · effort S · idea only*

**What they do.** Hovering a note draws dotted lines at partials 2 to 8 above it and at /2 and /3 below it. Rejected notes that overlap at least half of the shorter note and lie within 50 cents of one of the first 8 harmonics or subharmonics are drawn brighter. Rejected notes are dashed outlines, at 45% white, or 85% when related.

**What pitch-splitter could do.** In gui/note_map.py, _point_at already draws a ring and label tagged 'pointed'. Add thin dotted create_line items under the same tag, and a ring round related left-out takes. In draw(), show takes whose left_out is 'audible_only' or 'min_confidence' as dashed outlines (create_rectangle with dash) instead of filled 'rest' boxes. No new data is needed.

Evidence:
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:454 - guides for harmonics 2 to 8 and two below`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:192 - relatedness test`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:24 - outline strengths`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:56 - dash pattern 4 on, 3 off`

## 5. One slider for what counts as a note, with preview while dragging
*interaction · impact 4/5 · effort M · idea only*

**What they do.** A two-handle slider runs along the stored note probability. The first handle sets what becomes a note, the second which rejected ones are shown at all (default 0.05). While dragging, only the drawing changes; on release the notes are recomputed as one undo step. Duplicates of the same sound are hidden, since the engine keeps 4 to 10 times more candidates than notes.

**What pitch-splitter could do.** Have listening.leave_out_overtones return each note's confidence minus its doubt, and keep that score on the Take. The doubt is currently computed only for confidences near the limit, so compute it for all notes. Put the slider above the note map; while dragging, only recolour boxes by score, and on release run choose_notes and cut_takes as now. A second handle is optional. Expect a small approximation, because the order of keeping notes affects doubt.

Evidence:
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:93 - preview only stores a threshold`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:105 - commit applies it as one change`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:114 - hides duplicates and weak candidates`
- `docs/polyphonic-editing.md:605 - slider behaviour`
- `docs/polyphonic-editing.md:631 - 4 to 10 times as many candidates, mostly near 0`

## 6. Stricter test for a note struck again
*detection · impact 3/5 · effort S · reimplement from the method*

**What they do.** A held note is cut only when several signs agree, read from its own first 8 partials: the level doubles, stays 1.5 times higher for 140 ms, follows a dip below 70% of the earlier peak, rises 2.5 times more than the note's usual wobble, and at least 60% of its partials rise together. This protects vibrato and bowing. Authors' result: 19 of 36 second strikes found; soft re-tongued or re-bowed notes stay joined.

**What pitch-splitter could do.** In listening.Listener.starts, which now uses only onset strength and one loudness rise, add the share of partials that rise together. Another note entering on a shared partial lifts only some of them, which is a likely cause of wrong splits. Check it first with the repeated-note set.

Evidence:
- `Source/Audio/Polyphonic/PolyExtraction.cpp:848 - rise, dip and stay-up test`
- `Source/Audio/Polyphonic/PolyExtraction.cpp:758 - share of partials rising together`
- `Source/Audio/Polyphonic/PolyInternal.h:180 - 0.6 share, 0.7 dip, 2.5 stand-out`
- `docs/polyphonic-editing.md:291 - 19 of 36, and which instruments fail`

## 7. Judge an overtone by whether it moves with the lower note
*detection · impact 3/5 · effort M · reimplement from the method*

**What they do.** The ghost filter is 150 small decision trees on 21 measurements. The most portable ones are: how much of the note's partial energy nobody else claims, how close its start is to the lower note's, whether its pitch and level wobble together with the lower note, and basic-pitch's mean and maximum confidence over the note. The authors say basic-pitch's confidence separates real octaves from overtones far better than spectral cues.

**What pitch-splitter could do.** In listening.leave_out_overtones, add two terms to the doubt: correlation of level changes with the lower kept note, and start-time difference. Keep hand-set weights and tune on the corpus. Do not train a tree model until the simple terms show a gain.

Evidence:
- `Source/Audio/Polyphonic/PolyPurifier.cpp:299 - start offset, pitch and level co-movement features`
- `Source/Audio/Polyphonic/PolyPurifier.cpp:320 - basic-pitch mean and maximum`
- `docs/polyphonic-editing.md:111 - authors on posteriors versus spectral cues`
- `docs/testing/polyphonic-real-audio.md:112 - real notes still rejected at 0.01, 0.21 and 0.37 while a ghost scores 0.997`

## 8. Split and merge a note by clicking, not free dragging
*interaction · impact 4/5 · effort M · idea only*

**What they do.** With a Split tool, hovering shows a cut line and a click divides the note there, never leaving a part under 70 ms. Neighbouring parts show a line that a click removes. Vertical drags do not move freely: the note snaps to an overlapping rejected note within 0.6 semitone, or to x2, x3, x4, /2, /3 or /4 of its pitch, and otherwise springs back. For single-voice material, note edges are dragged with a 6 pixel grab zone.

**What pitch-splitter could do.** Extend the picks dictionary in pipeline.choose_notes into a small list of edits keyed by source (pitch, start): keep, leave out, new start, new end, split at, new pitch. Apply it before the filters. In note_map.py start with edge dragging, using a 6 pixel zone and re-cutting on release, then add split. A plain list also makes real undo and saved projects simple.

Evidence:
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:366 - split guide line`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:379 - snap targets for a dragged note`
- `docs/polyphonic-editing.md:663 - split and merge rules`
- `docs/polyphonic-editing.md:661 - springs back when dropped elsewhere`
- `Source/UI/PianoRoll/States/TimingHandler.cpp:101 - 6 pixel edge grab`

# Questions and answers

## 1. What do they do beyond basic harmonic NMF?

Setup: Hann 4096, hop 512, 40 harmonics, 3 bins each side, 40 KL iterations, up to 12 kHz, in 4 s blocks with 0.5 s margins. Each kernel is the Hann main lobe at the real fractional frequency.
- Vibrato: f0 per frame, and each partial snaps to a measured peak.
- Stretched partials: one B per note, 0 to 0.002.
- Timbre change: a template per 0.5 s, smoothed between segments and normalised, with a free gain per frame.
- Noise: a 41-bin running median is a fixed extra component, so masks never add up to more than 1.
- Attack: masks start 3 frames early and end 3 late. The better step is the background sharing in finding 1.
- Struck together: they share the new sound by their own partials plus a floor of 0.1 of their level. This is imperfect.
- Tails: the last frame's shape decays with a 0.3 s constant and fades out by 2 s.
- Octaves: not solved. The authors report near 0 dB for a doubled octave, and the upper note is usually missed.

Evidence:
- `Source/Audio/Polyphonic/PolyEngine.h:102 - NMF settings`
- `Source/Audio/Polyphonic/PolySoundModel.cpp:14 - Hann lobe kernel`
- `Source/Audio/Polyphonic/PolySoundModel.cpp:147 - noise floor starts each model cell`
- `Source/Audio/Polyphonic/PolySoundModel.cpp:271 - 4 s blocks, 0.5 s margins`
- `Source/Audio/Polyphonic/PolyEngine.h:108 - 3 frames before and after`
- `Source/Audio/Polyphonic/PolyRenderer.cpp:727 - onset floor for notes starting together`
- `docs/polyphonic-editing.md:376 - octave doublings near 0 dB`

## 2. What did they try and drop, and what helped most?

All numbers are the authors' own.
Helped most:
- Harmonic NMF over a fixed harmonic model, same true notes: 4.3 to 8.9 dB.
- Background sharing: 5.8 to 9.6 dB for one kept note.
- basic-pitch evidence in the ghost filter: F1 0.80 to 0.90 (older, looser scoring).
- basic-pitch steering the candidate search, with its own retrained filter: held-out chords F1 0.835 to 0.861, but repeated notes 0.891 to 0.874, so it is not the default.
Small: doubling the training data gave +0.003 and +0.010 F1.
Dropped, on validation F1 (baseline 0.865):
- Rescoring notes against only the accepted set: 0.780 and 0.631.
- Fitting all candidates jointly and scoring by energy owned: 0.860.
- Splitting on basic-pitch onsets: 0.816.
- A learned onset boundary model: 0.837.
- A median-filter transient layer: no measurable gain.
Threshold tuning only trades precision for recall. They conclude that detection, not separation, is the main gap.

Evidence:
- `docs/polyphonic-editing.md:341 - 4.3 versus 8.9 dB, and detection is the main gap`
- `docs/polyphonic-editing.md:166 - background sharing`
- `docs/polyphonic-editing.md:266 - F1 0.90 with evidence, 0.80 without`
- `docs/testing/polyphonic-detector-research.md:45 - joint variants`
- `docs/testing/polyphonic-detector-research.md:249 - guided search, held-out`
- `docs/testing/polyphonic-detector-research.md:362 - learned boundaries`
- `docs/testing/polyphonic-quality-iteration.md:66 - onset splitting`
- `docs/testing/polyphonic-quality-iteration.md:101 - gain from more training data`
- `docs/polyphonic-editing.md:194 - transient layer gave no gain`
- `docs/testing/polyphonic-detector-research.md:422 - threshold only moves along the curve`

## 3. How do they build and score the corpus, and what would a small Python version look like?

Build: pick the nearest real sample, resample to pitch, trim, fade, set level. Place 2 to 5 notes in a 3 s clip from 24 chord shapes; 40% are staggered and 35% change some voices midway. Save the mix, stems and note list. Also 8 hand-made pieces and 36 repeated-note clips.
Score: one-to-one matches (0.5 semitone, over 30% overlap), again with onsets within 50 and 100 ms, SDR per stem, and second strikes found.
Small version: about 200 to 300 lines with numpy, scipy and soundfile. Generate 30 chords, 12 repeats and 8 fixed pieces from fixed seeds, run detect_notes, choose_notes and cut_takes, and print F1, onset F1 and SDR per slice. Compare two runs by resampling clips. Hold back some source recordings, because their main sets share recordings and they admit this limits the claim. The clips also have no drums, vocals or reverb, so keep a few real songs for listening.

Evidence:
- `tools/polyphonic/research/make_corpora.py:97 - random chord generator`
- `tools/polyphonic/research/make_corpora.py:108 - 40% staggered`
- `tools/polyphonic/research/make_corpora.py:118 - 35% change chord`
- `tools/polyphonic/research/evaluate.py:134 - one-to-one matching`
- `tools/polyphonic/research/evaluate.py:187 - SDR against each stem`
- `docs/testing/polyphonic-quality-iteration.md:29 - shared source recordings`
- `docs/testing/polyphonic-quality-iteration.md:186 - no claim for dense mixes, drums, vocals or reverb`

## 4. Which editor behaviours suit a small Tkinter canvas?

- Rejected notes as dashed outlines: yes, easy. Theirs follow the note's level; a plain dashed box is enough in Tkinter. Hide duplicates and very weak ones.
- One slider with live preview: yes. Dragging only redraws; the real work happens on release.
- Harmonics on hover: yes, the cheapest and most useful. Dotted lines at x2 to x8 and at /2 and /3.
- Splitting and merging: yes, by click with a guide line.
- Dragging: edges yes; pitch only with snapping to likely corrections, not freely. In the polyphonic assignment mode I found pitch drags only; edge dragging is in the separate TimingHandler, for the ordinary note tools.
- Spectrogram behind notes: not found. The word appears in the UI folder only in non-drawing code. In Tkinter it would be one image to rescale on zoom, so leave it until later.

Evidence:
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:471 - drawing candidates`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:99 - preview by comparing a stored probability`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:436 - harmonic guides`
- `Source/UI/PianoRoll/PolyphonicNoteLayerAssignment.cpp:634 - assignment drag takes only the vertical position`
- `Source/UI/PianoRoll/States/TimingHandler.cpp:98 - finding a draggable edge`
- `Source/UI/Main/MainComponent_ProjectIO.cpp:150 - mel spectrogram computed when loading audio, not drawn`

## 5. Could pitch-splitter call their command-line engine the way it calls rubberband?

Technically yes, but I advise against depending on it. It takes a WAV (16, 24 or 32 bit) and optionally the basic-pitch ONNX model. It gives a JSON of notes (start and end frame, active, probability, B, f0 per frame) and, with --solo-all, one full-length 32-bit float WAV per note.
Problems:
- It finds its own notes. No option accepts pitch-splitter's list; --evidence only takes a table of basic-pitch confidences. Results would have to be matched back by pitch and time.
- Solo files use plain masks, without the background sharing. To get that, mute every other note with --take-background and --out, one run per note, repeating the analysis each time.
- Files are as long as the song, one per note, which is heavy for long recordings.
- It must be compiled with CMake, and with ONNX Runtime for basic-pitch evidence. I did not look for a ready-made binary.
- It is AGPL-3.0. Running a separately installed program is a different case from copying code, but shipping it brings duties; check before bundling.
Best use: an optional developer benchmark against your own isolation.

Evidence:
- `tools/polyphonic/polyphonic_cli.cpp:3 - options`
- `tools/polyphonic/polyphonic_cli.cpp:183 - always runs its own analysis`
- `tools/polyphonic/polyphonic_cli.cpp:206 - JSON output`
- `tools/polyphonic/polyphonic_cli.cpp:238 - one WAV per active note`
- `Source/Audio/Polyphonic/PolyRenderer.cpp:1659 - solo without background`
- `tools/polyphonic/WavIO.h:59 - accepted sample formats`
- `tools/polyphonic/CMakeLists.txt:7 - ONNX Runtime needed for --model`

# Avoid

- Copying any code or the trained tree tables: the repo is AGPL-3.0. Reimplement from Klapuri 2003/2006 and Ewert and Mueller 2012, which their docs cite.
- Rebuilding their detector (salience search plus trained ghost filter). It is thousands of lines, and their retraining gained only 0.003 to 0.010 F1.
- Splitting notes on basic-pitch's onset output alone: their validation F1 fell from 0.861 to 0.816 because natural wobble was taken for new strikes.
- Promising clean octave doublings. They report near 0 dB there, so warn the user or prefer another take.
- Judging a change by separation SDR alone: in their boundary test, repeated-note SDR rose from 12.4 to 14.8 dB while note F1 got worse.
- Always turning on background sharing for chords struck together: a note can take part of its neighbours' attacks, up to 12.7 dB worse in single cases.
- A median-filter transient layer for attacks: they measured no gain.
- Repeating their claim that basic-pitch splits notes at its 2-second window edges (docs/polyphonic-editing.md:110). Your own tests found otherwise.
- Making their command-line tool a required dependency: it cannot take your note list and has to be compiled.
