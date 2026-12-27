"""Does decoding without the melodia trick lose lone notes, as StemDeck's authors say?"""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path[:0]=[str(__import__("pathlib").Path(__file__).resolve().parents[1])]
import numpy as np, soundfile as sf, scipy.signal, tempfile, os
import basic_pitch.note_creation as nc
from basic_pitch.inference import predict
from pitch_splitter.detection import _detector_model
from quality.pieces import SoundFont, SR
font=SoundFont(); names=[n for n in font.instruments if any(k in n for k in ("Piano","Nylon","Alto Sax","Oboe","Flute","Cello","Finger","Trumpet"))]; seen=[]; [seen.append(n) for n in names if n.split()[0] not in [s.split()[0] for s in seen]]; names=seen[:8]; print(names)
model=_detector_model(); rng=np.random.default_rng(1); plain=scipy.signal.argrelmax
def first_of_plateau(x,axis=0): up=np.zeros(x.shape,bool); up[1:-1]=(x[1:-1]>x[:-2])&(x[1:-1]>=x[2:]); return np.nonzero(up)
def decode(out,melodia,fix):
    scipy.signal.argrelmax=first_of_plateau if fix else plain
    try: ev=nc.output_to_notes_polyphonic(out["note"].copy(),out["onset"].copy(),.5,.3,10,True,None,None,melodia)
    finally: scipy.signal.argrelmax=plain
    t=nc.model_frames_to_time(len(out["note"])); return [(t[a],t[b],p) for a,b,p,_ in ev]
for count in (1,3):
    res={k:[0,0,0] for k in ("as now","melodia off","melodia off + plateau fix")}; files=0
    for name in names:
        for _ in range(6 if count==1 else 3):
            x=np.zeros(int(SR*(1.0+1.5*count)),np.float32); true=[]
            for q in range(count):
                m=int(rng.integers(43,84)); y=font.play(name,m,0.9,0.0); s=0.3+1.5*q; y=y[:len(x)-int(s*SR)]; x[int(s*SR):int(s*SR)+len(y)]+=y/ (np.abs(y).max()+1e-9)*.4; true.append((s,m))
            x+=rng.normal(0,1e-4,len(x)).astype(np.float32); f=tempfile.mktemp(".wav"); sf.write(f,x,SR); so=os.dup(1); os.dup2(os.open(os.devnull,os.O_WRONLY),1)
            try: out,_,_=predict(f,model)
            finally: os.dup2(so,1); os.close(so); os.unlink(f)
            files+=1
            for key,args in (("as now",(True,False)),("melodia off",(False,False)),("melodia off + plateau fix",(False,True))):
                ev=decode(out,*args); hit=[any(p==m and abs(a-s)<.12 for a,_,p in ev) for s,m in true]; res[key][0]+=sum(hit); res[key][1]+=len(true); res[key][2]+=len(ev)-sum(hit)
    print(f"{files} files of {count} separate note(s): "+" | ".join(f"{k}: found {a}/{b}, extra {c}" for k,(a,b,c) in res.items()),flush=True)
