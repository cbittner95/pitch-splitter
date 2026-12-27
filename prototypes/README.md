# Prototypes

Experiments for later steps of the [roadmap](../docs/roadmap.md). They work, but they're dense, untested and not part of the program. When a step is built, write it properly in `pitch_splitter/` and delete its prototype here. `ruff` skips this folder.

Run them from the project folder, with its environment active. They use the test pieces from `quality/`.

| File | For step | What it does |
|---|---|---|
| `file_end.py` | 1 | Shows that basic-pitch misses the end of long recordings, and that added silence helps |
| `melodia_off.py` | 1 | Switches off basic-pitch's "melodia trick" without losing the strongest note |
| `isolate.py` | 2 | Cleans one note out of the mix. This is the version to build |
| `isolate_moving.py` | 2 | The same for a note whose pitch moves. Follows too eagerly: wrong in 9 of 49 piano slices |
| `rebuild_overtones.py` | 2 | Rebuilds overtones that cleaning damages |
| `moving_pitch.py` | 1, 2 | Reads a pitch that moves, for speech and vibrato |
| `try_cleaning.py` | 2 | Shows how the three above are used, and compares slices with the true notes |
| `live_simpler.py` | 3 | Writes one Ableton Simpler file that plays every slice. Tested in Live 12 Lite |
| `note_map.py` | 5 | Draws the note map as it is and as proposed, as an SVG |
| `spectrogram.py` | 5 | Times a spectrogram behind the notes in Tkinter |

`results.txt` holds what the experiments measured.
