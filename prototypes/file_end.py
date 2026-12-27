"""basic-pitch 0.4.0 is said to drop the end of every file, more for longer ones. Does that lose notes here, and does silence at the end cure it?"""
import sys, tempfile, warnings; warnings.filterwarnings("ignore"); sys.path[:0]=[str(__import__("pathlib").Path(__file__).resolve().parents[1])]
from pathlib import Path
import numpy as np, soundfile as sf
import pitch_splitter.detection as de
from pitch_splitter.settings import Settings
from quality.pieces import PIECES, SR, SoundFont, piece
font=SoundFont(); sr=SR
names=[f"{k}{i}" for i in range(3) for k in("solo","piano","band")]+["strings0"]; X=[]; truth=[]; at=0
for n in names:
    x,notes=piece(font,*PIECES[n]); truth+=[(t.start+at,t.end+at,t.midi) for t in notes]; X.append(x); at+=len(x)/sr
x=np.concatenate(X); last=max(t[0] for t in truth); x=x[:int((last+1.0)*sr)]; whole=len(x)/sr             # ends one second into the last note
def found(y):
    with tempfile.TemporaryDirectory() as td: w=Path(td)/"x.wav"; sf.write(w,y,sr,subtype="FLOAT"); return de.detect_notes(w,Settings())
for seconds in(30,60,whole):
    y=x[-int(seconds*sr):]; T=[(a-whole+seconds,b-whole+seconds,m) for a,b,m in truth if a>whole-seconds and a<whole-.1]
    for label,z in(("as now",y),("with silence added",np.concatenate([y,np.zeros(int((.5+.02*seconds)*sr),np.float32)]))):
        ev=found(z); late=[t for t in T if t[0]>seconds-2]; hit=sum(any(e[2]==t[2] and abs(e[0]-t[0])<.08 for e in ev) for t in late); err=lambda lo,hi: np.median([1000*min((e[0]-t[0] for e in ev if e[2]==t[2]),key=abs) for t in T if lo<=t[0]<hi and any(e[2]==t[2] and abs(e[0]-t[0])<.08 for e in ev)])
        print(f"RESULT {seconds:5.0f} s {label:18s}: latest moment any note reaches {max(e[1] for e in ev)-seconds:+.2f} s from the end; notes of the last 2 s found {hit} of {len(late)}; start error {err(0,20):+.0f} ms early on, {err(seconds-20,seconds):+.0f} ms near the end",flush=True)
