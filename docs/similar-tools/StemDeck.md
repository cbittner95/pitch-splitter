# StemDeck: what pitch-splitter can learn

StemDeck's most useful parts for pitch-splitter are its benchmark discipline and a basic-pitch fix. It tunes on fixed tracks, scores on held-out ones, and records each result beside the setting. It turns the melodia trick off, but only after fixing a peak-picking flaw that can lose a file's strongest onset. Its one-note-at-a-time rule raised bass scores a lot. For optional separation, htdemucs_6s is the only sensible model for an 8 GB Mac: 55 MB, MIT per the docs. No Mac memory or speed figures are documented. Worker processes, cause-based error messages and click-swallowing Guide mode are small patterns worth reimplementing. The web interface costs far more code than pitch-splitter has in total. AGPL: ideas only. Their raw benchmark results are not in the repo.

## 1. If the melodia trick goes off, fix basic-pitch's lost strongest onset first
*detection · impact 4/5 · effort S · reimplement from the method*

**What they do.** They decode notes from onsets only. basic-pitch finds onset peaks with argrelmax, which needs a frame strictly above both neighbours. When inferred onsets are added, the file's strongest onset can become a two-frame plateau that argrelmax skips. They report that the only real note of a lone A440 was lost this way; the melodia trick used to recover it. Their version counts the first frame of a plateau as the peak, and a test covers it.

**What pitch-splitter could do.** In detection.py, do not simply pass melodia_trick=False. Add a small decoder of our own that works on the model_output already returned by predict(), with the plateau rule. Add a test with one synthetic note and one with a few isolated notes, because single-note recordings are a core use here. Compare against the present decoder on the existing test music before changing the default.

Evidence:
- `ReposToStudy/stemdeck-main/app/pipeline/midi_notes.py:7 - explains the plateau defect and the lone A440 case`
- `ReposToStudy/stemdeck-main/app/pipeline/midi_notes.py:37 - peak rule: above the frame before, not below the frame after`
- `ReposToStudy/stemdeck-main/app/_vendor/transcribe/basic_pitch/note_creation.py:386 - upstream argrelmax call`
- `ReposToStudy/stemdeck-main/app/_vendor/transcribe/basic_pitch/note_creation.py:356 - melodia_trick defaults to True`
- `ReposToStudy/stemdeck-main/tests/test_midi_notes.py:72 - test for a two-frame plateau`
- `pitch_splitter/detection.py:98 - predict() is called without melodia_trick, so the default applies`

## 2. A repeatable detection benchmark with held-out music
*testing · impact 4/5 · effort M · reimplement from the method*

**What they do.** One script prepares references, caches the model's activations, scores notes with mir_eval and sweeps settings. Sweeps refuse to run outside the tuning split: BabySlakh tracks 1-10 tune, tracks 11-20 and MAESTRO are held out. It reports onset F1 at 50 ms, F1 with offsets, octave errors, and what each extra or missed note was. A worker mode checks that the shortcut matches the real app. Results and rejected ideas are written beside the constants.

**What pitch-splitter could do.** Turn the existing known-answer experiments into one scripts/bench.py that calls detection.detect_notes and pipeline.choose_notes. Keep audio in a git-ignored folder, cache activations, and fix the tune and held-out lists in the file. Print F1, octave extras and split notes, before and after the listening.py step. Write the date, data and result beside each default in config.py. Keep it out of CI.

Evidence:
- `ReposToStudy/stemdeck-main/scripts/midi_bench.py:59 - cached scoring, real-worker check, sweep and compare`
- `ReposToStudy/stemdeck-main/scripts/midi_bench.py:67 - tuning and held-out splits`
- `ReposToStudy/stemdeck-main/scripts/midi_bench.py:80 - definitions of the scores`
- `ReposToStudy/stemdeck-main/scripts/midi_bench.py:1135 - sweep exits if an item is not in the tuning split`
- `ReposToStudy/stemdeck-main/app/core/config.py:1323 - before and after figures beside the presets`
- `ReposToStudy/stemdeck-main/app/core/config.py:1341 - ideas tried and left out`

## 3. Offer a 'one note at a time' setting for bass, voice and lead lines
*detection · impact 4/5 · effort S · reimplement from the method*

**What they do.** For bass and vocals, overlapping notes are resolved strongest first (amplitude times length). A note that overlaps a kept one by more than 50 ms, or half its own length, is dropped, and each note ends where the next starts. Authors' figures: separated held-out bass F1 rose from 0.544 to 0.772 with the whole new preset, and most of the gain came from this rule. On vocals the gain was tiny: 0.567 against 0.558.

**What pitch-splitter could do.** Add a one_voice option in settings.py, off by default, and apply it in pipeline.choose_notes after listening.py. Its label should say 'One note at a time (bass, voice, solo lines)'. First compare it with the present one_per_chord plus overtone removal on bass recordings, since listening.py may already remove many of these octave ghosts. Shortening overlaps also gives cleaner slices of a legato line.

Evidence:
- `ReposToStudy/stemdeck-main/app/pipeline/midi_notes.py:127 - one_voice and its reasoning`
- `ReposToStudy/stemdeck-main/app/core/config.py:1327 - bass figures and the octave-partial explanation`
- `ReposToStudy/stemdeck-main/app/core/config.py:1392 - vocal figures`
- `pitch_splitter/settings.py:109 - the present one_per_chord option keeps the strongest note of a chord`

## 4. Guide mode: clicks explain instead of acting
*interaction · impact 3/5 · effort S · idea only*

**What they do.** A Guide button puts the window in a mode where pointing at or clicking a control outlines it and shows its text. Presses are swallowed, except on a short list of buttons that only open menus. All explainable controls glow once for 1.6 s when the mode starts, a pill says it is on, and Esc ends it. The texts sit in one ordered table of selector and text key.

**What pitch-splitter could do.** Keep InfoBox as the only text area. Have InfoBox.explain() remember its widgets, titles and texts, and add a Guide toggle in window.py. While it is on, put a custom Tk bind tag first on each remembered widget; its press, release and key handlers show the text and return 'break'. Highlight the current control with one ring or style change, and end on Esc. Let explain() accept note_map regions too, so the picture's note colours and handles are covered.

Evidence:
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:41 - the table of controls and text keys`
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:1008 - the one-time glow`
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:1052 - swallowing presses`
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:1087 - switching the mode on and off`
- `pitch_splitter/gui/widgets.py:140 - InfoBox already explains on hover and focus`

## 5. Map failures to a cause and a next step
*interaction · impact 3/5 · effort S · reimplement from the method*

**What they do.** Failure text is matched against a short ordered list of patterns, giving a cause such as out-of-memory, disk-full or bad-input, with 'unknown' as the honest default. The interface turns each cause into one sentence with a next step and keeps the raw last line as detail.

**What pitch-splitter could do.** Add a small errors.py with explain_failure(exc) that prefers exception types (MemoryError, OSError with errno, ToolMissing) and falls back to text patterns for ffmpeg and rubberband output. Return one sentence with a next step plus the raw detail. Use it in window.py _look and _work and in cli.py, and show the sentence in the status line when a single file fails.

Evidence:
- `ReposToStudy/stemdeck-main/app/pipeline/errors.py:34 - ordered patterns, first match wins`
- `ReposToStudy/stemdeck-main/app/pipeline/runner.py:496 - cause plus the last error line, cut to 200 characters`
- `ReposToStudy/stemdeck-main/static/js/errorReason.js:104 - cause to sentence table`
- `ReposToStudy/stemdeck-main/static/js/i18n.js:2089 - the English sentences, such as freeing disk space`
- `pitch_splitter/gui/window.py:747 - a failed file is logged as exception type and text only`
- `pitch_splitter/gui/window.py:767 - the status only says 'failed (see log)'`

## 6. Run heavy models in a worker process that can be killed
*architecture · impact 3/5 · effort M · reimplement from the method*

**What they do.** Note detection runs in a new process per request, reporting progress as JSON lines on stdout, with library chatter moved to stderr. Separation keeps one worker alive between jobs. Cancel ends the process, a watchdog stops it after a silent spell, and the worker exits if its parent disappears. Idle models are unloaded after 10 minutes by default. Authors' figure: an idle CPU separation worker held 1.46 GB of RAM.

**What pitch-splitter could do.** Leave basic-pitch in-process for now: detection.py's cached answers make live preview quick, and progress already allows cancelling per window. Use the worker pattern only for a new heavy step such as separation: one process per file, JSON lines for progress, terminate on Cancelled, exit when done so its memory returns. No idle timer is then needed. Separately, make processing.rubberband_shift use Popen, so Stop can end it at once.

Evidence:
- `ReposToStudy/stemdeck-main/app/pipeline/midi_worker.py:1 - fresh process per request`
- `ReposToStudy/stemdeck-main/app/pipeline/midi_worker.py:9 - the JSON-lines protocol`
- `ReposToStudy/stemdeck-main/app/pipeline/cancel.py:23 - subprocesses registered so cancel can reach them`
- `ReposToStudy/stemdeck-main/app/pipeline/separate.py:247 - parent id passed to the worker`
- `ReposToStudy/stemdeck-main/app/pipeline/idle_unload.py:3 - memory held by idle models`
- `ReposToStudy/stemdeck-main/app/core/config.py:501 - 10 minute default`
- `pitch_splitter/detection.py:29 - the model is loaded once and kept in the window's process`
- `pitch_splitter/gui/window.py:717 - Stop waits for the current step to finish`

## 7. Optional separation: htdemucs_6s only, as an experiment
*sound · impact 3/5 · effort L · idea only*

**What they do.** The base model makes vocals, drums, bass, guitar, piano and other. It is a 55 MB download, listed as MIT, and is the recommendation on CPU and Apple MPS. The fine-tuned model is about 336 MB and about 4 times slower; the RoFormer vocal model is 913 MB and is not recommended on MPS. Downloads are pinned by size and SHA-256.

**What pitch-splitter could do.** Before writing any interface, test by hand: separate a few songs elsewhere, then run pitch-splitter on the stems and compare detection and slice quality with the full mix plus NMF isolation. Measure peak memory and time on the M1. If it wins clearly, add an optional 'stems' extra and a separate.py step before detection.py, run in its own process and environment, because torch would sit beside the TensorFlow and numpy<2 pins. Cut slices from the chosen stem and cache stems by file hash.

Evidence:
- `ReposToStudy/stemdeck-main/app/core/stem_models.py:196 - htdemucs_6s file, hash and 54,996,327 bytes`
- `ReposToStudy/stemdeck-main/app/core/stem_models.py:323 - CPU factor 0.50, GPU 0.068, 619 MB of video memory, MIT`
- `ReposToStudy/stemdeck-main/docs/models.md:72 - fine-tuned model size`
- `ReposToStudy/stemdeck-main/docs/models.md:109 - RoFormer slow on CPU, not recommended on MPS`
- `ReposToStudy/stemdeck-main/docs/models.md:194 - CPU and MPS recommendation`
- `ReposToStudy/stemdeck-main/app/core/config.py:1327 - bass from separated stems scores below clean stems`
- `ReposToStudy/stemdeck-main/pyproject.toml:16 - why demucs and torch are pinned`

## 8. Notes beside every pin and default; version from the git tag
*packaging · impact 2/5 · effort S · idea only*

**What they do.** Almost every dependency limit has a comment saying what broke and when it can go. A models page records author, licence, size and hash for each model. The version comes from the git tag, so it is never edited by hand. CI ignores a known vulnerability only with a written reason and a condition for removing it.

**What pitch-splitter could do.** pitch-splitter already explains its numpy and setuptools pins; keep that rule for every new pin. Add a short licence table to the README for basic-pitch, librosa, rubberband and ffmpeg. Add a lock file for the Mac setup, plus a CI job on macOS with the full install, since the current jobs all use Linux. Keep the hand-written version until there are real releases.

Evidence:
- `ReposToStudy/stemdeck-main/pyproject.toml:16 - reason for demucs<4.1`
- `ReposToStudy/stemdeck-main/pyproject.toml:37 - reason for librosa<1`
- `ReposToStudy/stemdeck-main/pyproject.toml:114 - version from git tags`
- `ReposToStudy/stemdeck-main/docs/models.md:19 - table of models, authors and licences`
- `ReposToStudy/stemdeck-main/.github/workflows/ci.yml:201 - explained vulnerability exceptions`
- `pitch_splitter/version.py:3 - hand-written version`

## 9. Keep view logic free of the toolkit so it is cheap to test
*architecture · impact 3/5 · effort M · idea only*

**What they do.** What a MIDI lane shows, offers and says in each state is computed in modules without DOM or sound, tested by plain Node scripts. Separate modules draw. The piano roll's rectangles are computed the same way.

**What pitch-splitter could do.** When edge dragging, undo or saved projects are added, put their state in a Tk-free module such as gui/edits.py: chosen notes, changed edges, an undo list and save/load. note_map.py should only draw it and report pointer actions. This also keeps a later move to another interface possible.

Evidence:
- `ReposToStudy/stemdeck-main/static/js/laneMidiView.js:1 - pure part, no DOM, tested in Node`
- `ReposToStudy/stemdeck-main/static/js/midiNotesView.js:1 - pure piano-roll geometry and choices`
- `ReposToStudy/stemdeck-main/tests/js/lane-midi-view.test.mjs:1 - tests that run without a browser`
- `pitch_splitter/gui/window.py:67 - one class brings all parts together in an 878-line file`

# Questions and answers

## 1. What did they measure about basic-pitch and other note engines, on what data, and which settings did they change as a result?

All figures are the authors' own, onset F1 at 50 ms. The result files they cite (data/midi-bench) are not in this copy, so I could not check them.

basic-pitch was tuned on BabySlakh tracks 1-10 and checked on tracks 11-20 plus MAESTRO piano. Old settings: onset 0.5, frame 0.3, 80 ms minimum, melodia on. New bass: 0.7 / 0.5 / 58 ms, melodia off, one note at a time; held-out separated bass rose 0.544 to 0.772, clean 0.639 to 0.936. New piano: 0.6 / 0.3 / 58 ms, melodia off; held-out separated 0.326 to 0.394, clean 0.792 to 0.868, MAESTRO clean 0.755 to 0.813. Guitar, vocals and other reuse the piano thresholds untuned. Dropping weak harmonics on piano, and switching inferred onsets off, gained nothing.

Other engines, on separated stems: YourMT3+ beat basic-pitch on 'other' (0.439 against 0.144), piano (0.502 against 0.425) and slightly on bass (0.551 against 0.521). basic-pitch won on real miked guitar (0.683 against 0.544) and stayed the vocal engine. So YourMT3+ became the default for drums, bass, piano and other. It is a 562 MB download and took 53 to 114 s per audio minute on a 24-thread CPU, so it looks too heavy as a default on an 8 GB M1 (my judgement; no Mac figure found).

Evidence:
- `ReposToStudy/stemdeck-main/app/core/config.py:1323 - tuning data, old settings, before and after`
- `ReposToStudy/stemdeck-main/app/core/config.py:1341 - ideas without gain`
- `ReposToStudy/stemdeck-main/app/core/config.py:1348 - the presets`
- `ReposToStudy/stemdeck-main/app/core/config.py:1390 - untuned stems`
- `ReposToStudy/stemdeck-main/app/core/config.py:1508 - engine comparison per stem`
- `ReposToStudy/stemdeck-main/app/core/config.py:1537 - default engines`
- `ReposToStudy/stemdeck-main/docs/configuration.md:48 - YourMT3+ CPU time`
- `ReposToStudy/stemdeck-main/scripts/midi_bench.py:67 - data splits`

## 2. If pitch-splitter offered optional stem separation before detection on an 8 GB Mac: which models, download sizes, memory, speed, and licence of the weights do they document? How do they keep it out of the main process?

Figures are the authors' own, from their machines. The factors are processing time divided by audio length.
- htdemucs_6s: 55 MB, MIT, CPU 0.50, GPU 0.068, 619 MB video memory. Recommended on CPU and Apple MPS.
- htdemucs_ft: about 336 MB, MIT, CPU 1.84, 555 MB video memory. Never picked automatically; about 0.6 dB better drums and bass on a vendor test they did not reproduce.
- Kim Mel-Band RoFormer: 913 MB, vocals only, CPU 3.40, 2017 MB video memory. MIT by its model card only, whose licence field changed over time. Not recommended on MPS.
- DeFormer: CC BY-NC weights the user brings; never runs on MPS or on a Mac's CPU.

Their docs list the Demucs weights as MIT from the package licence and say no audit was needed. I found no memory or speed figure for Apple Silicon. The nearest are an idle CPU worker at 1.46 GB of RAM and a comment that ignoring the Mac GPU is 3 to 5 times slower.

Separation runs in its own Python process. Jobs go in as JSON on stdin; progress and markers such as DONE or ERROR come back on stderr. It is reused after success and replaced after any failure, killed on cancel, retried once on the CPU, and exits if the parent disappears.

Evidence:
- `ReposToStudy/stemdeck-main/app/core/stem_models.py:196 - 6-stem file size`
- `ReposToStudy/stemdeck-main/app/core/stem_models.py:323 - speed, memory and licence of each model`
- `ReposToStudy/stemdeck-main/docs/models.md:60 - Demucs licence note`
- `ReposToStudy/stemdeck-main/docs/models.md:78 - fine-tuned speed and gain`
- `ReposToStudy/stemdeck-main/docs/models.md:90 - RoFormer licence history`
- `ReposToStudy/stemdeck-main/docs/models.md:150 - DeFormer memory limits and MPS 'never'`
- `ReposToStudy/stemdeck-main/docs/models.md:166 - no DeFormer on a Mac's CPU`
- `ReposToStudy/stemdeck-main/app/pipeline/idle_unload.py:5 - idle memory`
- `ReposToStudy/stemdeck-main/app/core/config.py:93 - Mac GPU comment`
- `ReposToStudy/stemdeck-main/app/pipeline/demucs_worker.py:28 - worker protocol`
- `ReposToStudy/stemdeck-main/app/pipeline/demucs_worker.py:89 - exit after any failure`

## 3. Which small patterns for long jobs are worth copying: error messages users can act on, cancelling, unloading models, progress?

Worth reimplementing, best first:
1. Errors: a short ordered pattern list gives a cause; each cause has one sentence with a next step, with the raw line kept underneath.
2. Cancelling: start external programs with Popen and register them, so Stop can end them. pitch-splitter's Stop waits for the current slice or Rubber Band run.
3. Progress: weight several passes onto one bar, and treat long silence, rather than total time, as a hang.
4. Unloading: for a rarely used step, a process that exits when done is simpler than their idle timer. The timer pays off for a server that stays open; they measured a 5.8 s reload on their machine.

Not needed: the visible job queue and the handling of leftover GPU workers. pitch-splitter already has progress per detection window, clean cancelling between steps and one job thread.

Evidence:
- `ReposToStudy/stemdeck-main/app/pipeline/errors.py:34 - patterns`
- `ReposToStudy/stemdeck-main/static/js/errorReason.js:145 - sentence plus detail`
- `ReposToStudy/stemdeck-main/app/pipeline/cancel.py:26 - why subprocess.run cannot be cancelled`
- `ReposToStudy/stemdeck-main/app/pipeline/demucs_worker.py:50 - phases and sweeps for progress`
- `ReposToStudy/stemdeck-main/app/pipeline/idle_unload.py:9 - idle timer and reload cost`
- `ReposToStudy/stemdeck-main/app/pipeline/jobqueue.py:9 - why one job at a time`
- `pitch_splitter/gui/window.py:717 - present Stop behaviour`
- `pitch_splitter/processing.py:209 - rubberband through subprocess.run`

## 4. How does their Guide/help mode work, and what would the smallest version be on top of pitch-splitter's existing InfoBox?

Guide is a toggle. While on, pointing at, focusing or clicking a listed control draws a ring around it and shows a box with the control's own label and a plain sentence. Presses are caught before the control sees them, apart from a few buttons that only open menus. At the start every explainable control glows once. A pill says the mode is on, and Esc or the button ends it. The file is 1,143 lines, much of it the table of controls.

pitch-splitter already has the hard part: InfoBox shows a title and text on hover and focus, and settings.py supplies the text. The smallest version is a Guide toggle, a list of explained widgets kept by InfoBox.explain(), a bind tag placed first that shows the text and returns 'break', a highlight on the current control, and Esc. Skip the glow, floating box and pill; the Info frame can say 'Guide is on'. The real gain is being able to click Export or a preset safely, and covering the note picture.

Evidence:
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:1 - summary of the mode`
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:860 - finding the entry under the pointer`
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:1050 - buttons that still work`
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:1074 - Esc ends it`
- `pitch_splitter/gui/widgets.py:140 - InfoBox`
- `pitch_splitter/gui/settings_panel.py:147 - texts come from the settings table`

## 5. What does the local web interface cost them in practice (code, packaging, tests), and what does it make easy that Tkinter makes hard?

My line counts, comments included: about 132,000 lines of JavaScript (38,992 of them translations), 17,000 of CSS, 1,600 of HTML and 30,000 of Rust for the desktop shell. Tests add about 45,000 lines of browser tests in 191 spec files and 27,000 of JavaScript unit tests. Their product is far larger than pitch-splitter, so this shows the kinds of cost, not the price of a small version. There is no build step or bundler, but the Mac app needs Rust, Node and Python, plus runtime-pack, app and DMG scripts. CI comments mention about 68 minutes when the browser suite ran twice, so roughly 34 per run.

What it makes easy: rings and layers over any control, rounded and animated drawing, scalable note pictures that follow the timeline, precise audio playback, automated browser tests, and use from another device.

For pitch-splitter's 5,167 lines I would not switch now. Edge dragging, undo, saved projects and even a spectrogram image are possible on the Tk canvas. Keeping state out of the Tk code preserves the option.

Evidence:
- `ReposToStudy/stemdeck-main/CONTRIBUTING.md:22 - plain modules, no build step`
- `ReposToStudy/stemdeck-main/CONTRIBUTING.md:23 - Tauri shell in Rust`
- `ReposToStudy/stemdeck-main/docs/build-from-source.md:9 - Mac build needs Rust, Node and Python`
- `ReposToStudy/stemdeck-main/package.json:6 - Playwright exists only for browser tests`
- `ReposToStudy/stemdeck-main/.github/workflows/ci.yml:96 - browser suite time`
- `ReposToStudy/stemdeck-main/static/js/midiNotesView.js:37 - note roll that follows the timeline and zoom`
- `ReposToStudy/stemdeck-main/static/js/helpMode.js:945 - ring on its own layer`

## 6. Which engineering habits would help a one-person project: benchmarks, dependency notes, docs, versioning, checks in CI?

Adopt:
- A benchmark script with fixed tuning and held-out data, with results and failed ideas written beside the defaults.
- A reason beside every dependency limit, including when it can be removed.
- A small table of model and tool licences.
- Comments that record the defect that led to a rule, with a test for it. This also helps an AI assistant avoid undoing it.
- One documented set of local checks that matches CI.
- A macOS CI job, as the target machine is a Mac; the present CI is Linux only.

Optional later: a version from git tags, once releases exist, and a dependency audit.

Skip: the 16 workflow files, signing pipeline, split browser runs and release-branch rules. No AGENTS.md or CLAUDE.md was found; CONTRIBUTING.md is the nearest guide.

Evidence:
- `ReposToStudy/stemdeck-main/scripts/midi_bench.py:59 - benchmark commands`
- `ReposToStudy/stemdeck-main/pyproject.toml:16 - dependency reasons`
- `ReposToStudy/stemdeck-main/pyproject.toml:114 - version from tags`
- `ReposToStudy/stemdeck-main/docs/models.md:19 - licence table`
- `ReposToStudy/stemdeck-main/CONTRIBUTING.md:47 - the same checks CI runs`
- `ReposToStudy/stemdeck-main/.github/workflows/ci.yml:52 - lint and format checks`
- `ReposToStudy/stemdeck-main/.github/workflows/ci.yml:193 - dependency audit`
- `.github/workflows/ci.yml:12 - pitch-splitter's CI runs on Linux only`

# Avoid

- Copying any StemDeck code: it is AGPL-3.0-only. Reimplement from the method. The basic-pitch code it bundles is Apache-2.0, but take that from upstream (pyproject.toml:8, docs/models.md:24).
- Copying their thresholds as new defaults. They were tuned for MIDI from separated piano and bass stems, not for slices from a full mix; guitar, vocals and other were not tuned at all (app/core/config.py:1390).
- Treating YourMT3+ as an easy upgrade: 562 MB download, slow on a CPU, and every note has the same loudness, which would weaken take ranking and velocity layers (app/core/config.py:1598, docs/configuration.md:48).
- The RoFormer, fine-tuned and DeFormer separation models on an 8 GB Mac: large, slow or not run on MPS (docs/models.md:109, 150).
- Installing torch and demucs into the main environment. StemDeck needs several tight pins to keep them working (pyproject.toml:16-41), and pitch-splitter already has TensorFlow and numpy<2 limits.
- Switching to a local web interface now: it adds a second language, a desktop shell and browser tests, for features Tkinter can still provide.
- A persistent worker with idle timers, leftover-process tracking and a job queue. For one user and one job, a process that exits when done is enough.
- Quoting their benchmark figures as verified: the result files they cite are git-ignored and absent from this copy (scripts/midi_bench.py:9).
