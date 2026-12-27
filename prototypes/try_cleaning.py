"""How isolate.py and rebuild_overtones.py are used: clean the slices of a test piece, and compare them with the true notes.
usage: try_cleaning.py [PIECE], such as piano1"""
import sys, tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import numpy as np
import soundfile as sf

from isolate import isolate
from pitch_splitter import detection
from pitch_splitter.listening import Listener
from pitch_splitter.pipeline import choose_notes, cut_takes
from pitch_splitter.settings import Settings
from pitch_splitter.tuning import estimate_offset_cents
from quality.pieces import PIECES, SR, SoundFont, piece
from rebuild_overtones import rebuild

quiet = lambda *_: None
closeness = lambda x, true: 10 * np.log10(np.sum(true ** 2) / (np.sum((x - true) ** 2) + 1e-12))

mix, truth = piece(SoundFont(), *PIECES[sys.argv[1] if len(sys.argv) > 1 else "piano1"])
audio, s = mix[:, None], Settings()
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder, "piece.wav")
    sf.write(path, audio, SR, subtype="FLOAT")
    choice = choose_notes(detection.detect_notes(path, s), Listener(audio, SR), s, quiet, quiet)
rows = []
for t in cut_takes(choice, audio, SR, s, quiet)[0]:
    a, b = t.start_frame, t.end_frame
    near = [n[:3] for n in choice.notes if n[1] > a / SR - 0.8 and n[0] < b / SR + 0.8]
    own = min(range(len(near)), key=lambda i: (near[i][2] != t.pitch) * 9 + abs(near[i][0] - a / SR))
    cents = [estimate_offset_cents(audio[int(p * SR):int(e * SR)], SR, m) for p, e, m in near]
    cleaned, first = isolate(mix, SR, near, own, detune=cents, upto=b / SR, iterations=15)
    cleaned = cleaned[a - first:b - first]
    rebuilt = rebuild(cleaned, mix[a:b], SR, a / SR, near, own, cents)
    true = sum(n.between(a, b) for n in truth if n.midi == t.pitch)
    if np.sum(true ** 2) < 1e-6:
        print(f"{t.note_name:4s} isn't a real note")
        continue
    rows.append([closeness(x, true) for x in (mix[a:b], cleaned, rebuilt)])
    print(f"{t.note_name:4s} covered {t.overlap_ratio:4.0%} | dB above what isn't the true note: "
          "as cut {:+.1f}, cleaned {:+.1f}, rebuilt {:+.1f}".format(*rows[-1]))
print("Median: as cut {:+.1f}, cleaned {:+.1f}, rebuilt {:+.1f}".format(*np.median(rows, axis=0)))
