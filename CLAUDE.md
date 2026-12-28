# Working on pitch-splitter

pitch-splitter turns a recording into a playable instrument: it finds the notes with basic-pitch, cuts one WAV per note, and writes an SFZ instrument and a JSON sampler map. This repo is also the project's home: plans, decisions and research live here, not in chats.

## Where to look

- [README.md](README.md): what it does, every setting, and which file does what ("Changing the code").
- [docs/roadmap.md](docs/roadmap.md): what's done, what's next and why. Start here when asked what to work on.
- [docs/ideas.md](docs/ideas.md): later ideas in detail.
- [docs/similar-tools/](docs/similar-tools/README.md): the study behind the roadmap, with the listening test and the licences.
- [prototypes/](prototypes/README.md): experiments for later steps. Not part of the program.

## How to work

- Do one roadmap item at a time, on its own branch, with its own pull request into `main`. Don't merge unless Calvin asks.
- Look in `prototypes/` before building a step. Write it properly in `pitch_splitter/`, with tests, then delete the prototype and its row in `prototypes/README.md`, unless a later step still needs it.
- To add a setting, a processing step or an export format, follow "Changing the code" in the README.
- In the same pull request, tick the item in the roadmap, and update the README if behaviour changed.
- When a chat leads to a decision or a new idea, offer to add it to the docs, or the next session won't know about it. The repo is public, so leave out anything private.
- Explain technical choices in plain language, and say what they mean for the sound.
- Write comments, docs and commit messages in the plain style that's already here.

## Checking a change

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # 3.10 also works, 3.12 and newer don't
pip install -e ".[dev]"
ruff check .
pytest -rs            # without a display: xvfb-run -a pytest -rs
python -m quality     # for anything that affects the sound; takes about a minute
```

- Report the quality scores that changed, better and worse. Save new ones with `python -m quality --update` only along with the change that caused them.
- Small differences in the scores between computers are normal, so compare with a run of `main` on the same computer.
- Tests that need a tool that isn't installed are skipped. `-rs` lists them, so say which ones didn't run. Without tkinter, that includes the tests of the window.
- Scores aren't enough. When the sound changes, say exactly what to listen for and which slices to compare. Don't change a default that the roadmap wants a listen for until Calvin has listened.
- Keep what was measured apart from what is a guess.

## Decided already

Don't reopen these without new evidence. If one seems wrong, say why before acting on it.

- Slices are retuned by resampling. Rubber Band is only for bigger changes: filled-in notes, which move much further, and the stretching planned in the roadmap.
- Each slice is pitch-corrected by itself, never the whole recording first.
- If the two pitch readings differ by more than 10 cents, the slice is left alone.
- Cleaning is for slices that are at least 60% covered by other notes, at full strength, without a slider. It has to pass a second blind test before it's on by default.
- The window stays in Tkinter for now. No web interface.
- Ableton export is for Simpler, which works in Live Lite, not Sampler.
- Slicing by words would be a separate tool.

## Limits

- Python 3.10 or 3.11, `numpy<2` and `setuptools<81`. basic-pitch needs them.
- It has to work on a Mac. CI only runs on Linux, so point out anything that may differ.
- PitchNet and StemDeck (AGPL) and ConvertWithMoss (LGPL): take ideas and format facts, never code or templates.

## Words

- **Slice:** one WAV, cut from the recording for one note.
- **Take:** one occurrence of a pitch. By default only the best is kept.
- **Covered:** how much of a slice has other notes sounding over it. Don't call cleaning "isolation": `takes.py` uses that word for a score.
- **Filled in:** a missing note, made by moving the nearest slice to its pitch.
- **Replay score:** how close an instrument cut from the first half of a recording comes to playing the second half. 1 is a perfect match.
