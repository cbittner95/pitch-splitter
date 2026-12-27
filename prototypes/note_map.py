"""The note map as it is, and with Muse's first step adapted, at the size it really has in the window. Test pieces only.
usage: note_map.py OUTPUT.svg"""
import sys, tempfile, warnings, html, collections; warnings.filterwarnings("ignore"); sys.path[:0]=[str(__import__("pathlib").Path(__file__).resolve().parents[1])]
from pathlib import Path
import numpy as np, soundfile as sf, tkinter as tk
from tkinter import font
import pitch_splitter.pipeline as pl, pitch_splitter.detection as de
from pitch_splitter.settings import Settings
from quality.pieces import PIECES, SoundFont, piece
from pitch_splitter.listening import Listener
from pitch_splitter.gui import window, note_map, style
from pitch_splitter.gui.recording import Recording
from pitch_splitter.gui.track import Track
quiet=lambda *a:None; ORANGE={"light":"#D55E00","dark":"#E69F00"}
root=tk.Tk(); root.attributes("-alpha",0.0); gui=window.PitchSplitterGUI(root); root.update(); W,H=gui.map.canvas.winfo_width(),gui.map.canvas.winfo_height(); PH=gui.map.frame.master.winfo_height(); H2=int(PH*.68)
for w in root.winfo_children(): w.destroy()
class Proposed(note_map.NoteMap):
    reason=None
    def _draw_legend(self,y,colors): seen,self.track.takes=self.track.takes,self.full; super()._draw_legend(y,colors); self.track.takes=seen
    def draw(self):
        c=self.canvas; k=self.colors; mode="dark" if k is style.DARK else "light"
        at=self.track.start_of; self.full=self.track.takes; self.track.takes=[t for t in self.full if at(t)<self.right and at(t)+(t.end_frame-t.start_frame)/self.track.sr>self.left]; super().draw(); c.delete("playhead")
        top=self.ruler+self.wave; P=[t.pitch for t in self.takes]; low,high=min(P)-2,max(P)+2; more=max(0,24-(high-low)); low,high=low-more//2,high+more-more//2; row=(self.bottom-top)/(high-low+1); self.row=row
        for i in c.find_all():                                    # room for a real keyboard
            if c.type(i)=="text" and c.itemcget(i,"anchor")=="e": c.move(i,-12,0)
        c.create_rectangle(self.keys-20,top,self.keys,self.bottom,fill="#ffffff" if mode=="light" else "#cfcfcf",outline=k["axis"])
        for p in range(low,high+1):
            y=top+(high-p)*row
            if note_map.NOTE_NAMES[p%12].endswith("#"): c.create_rectangle(self.keys-20,y,self.keys-7,y+row,fill="#222222",width=0)
            elif p%12 in(0,5): c.create_line(self.keys-20,y+row,self.keys,y+row,fill="#9a9a9a")
        for t,(x0,y0,x1,y1) in zip(self.drawn,self.boxes):        # how much of the slice other notes cover
            if t.left_out in("audible_only","min_confidence","min_duration_s"): c.create_rectangle(x0,y0,x1-1,y1-1,fill=k["surface"],outline=k["rest"],width=1)
            if not t.left_out and t.overlap_ratio>.02 and x1-x0>=20: c.create_rectangle(x0,y1-max(2,(y1-y0)*.35),x0+(x1-x0)*t.overlap_ratio,y1,fill=ORANGE[mode],width=0)
            if self.reason and t.left_out==self.reason: c.create_rectangle(x0,y0,x1,y1,fill=k["ink"],width=0)
        self.track.takes=self.full
def svg(c,x0,y0,H):
    small=font.nametofont("TkSmallCaptionFont").actual("size"); out=[f'<clipPath id="c{x0}-{y0}"><rect width="{W}" height="{H}"/></clipPath><g transform="translate({x0},{y0})" clip-path="url(#c{x0}-{y0})"><rect width="{W}" height="{H}" fill="{c.cget("background")}"/>']
    for i in c.find_all():
        k=c.type(i); q=c.coords(i); f=c.itemcget(i,"fill") or "none"
        if k=="rectangle": w=float(c.itemcget(i,"width")); o=c.itemcget(i,"outline"); out.append(f'<rect x="{q[0]:.1f}" y="{q[1]:.1f}" width="{q[2]-q[0]:.1f}" height="{q[3]-q[1]:.1f}" fill="{f}"'+(f' stroke="{o}" stroke-width="{w}"' if w and o else "")+"/>")
        if k=="line": out.append(f'<line x1="{q[0]:.1f}" y1="{q[1]:.1f}" x2="{q[2]:.1f}" y2="{q[3]:.1f}" stroke="{f}" stroke-width="{c.itemcget(i,"width")}"/>')
        if k=="polygon": out.append('<polygon points="'+" ".join(f"{a:.1f},{b:.1f}" for a,b in zip(q[::2],q[1::2]))+f'" fill="{f}"/>')
        if k=="text": a={"w":"start","e":"end"}.get(c.itemcget(i,"anchor"),"middle"); out.append(f'<text x="{q[0]:.1f}" y="{q[1]+abs(small)*.35:.1f}" fill="{f}" font-size="{abs(small)}" font-family="-apple-system,Helvetica" text-anchor="{a}">{html.escape(c.itemcget(i,"text"))}</text>')
    return "".join(out)+"</g>"
names=[f"{k}{i}" for i in range(3) for k in("solo","piano","band","strings")]; td=tempfile.TemporaryDirectory(); w=Path(td.name)/"test pieces.wav"; F=SoundFont(); X=[piece(F,*PIECES[n])[0] for n in names]; sf.write(w,np.concatenate(X),44100,subtype="FLOAT")
s=Settings(); rec=Recording(w,Path(td.name)); ch=pl.choose_notes(de.detect_notes(w,s),Listener(rec.audio,rec.sr),s,quiet,quiet); kept,others=pl.cut_takes(ch,rec.audio,rec.sr,s,quiet); T=Track(rec,kept+others); why=collections.Counter(t.left_out for t in others)
at=len(X[0])/44100; G=26; parts=[]; cap=lambda x,y,t: f'<text x="{x}" y="{y}" font-size="13" font-family="-apple-system,Helvetica" fill="#222">{t}</text>'
for col,(cls,title) in enumerate(((note_map.NoteMap,"Today"),(Proposed,"Proposed"))):
    m=cls(root,quiet,quiet,quiet); m.canvas.winfo_width=lambda:W; h=H2 if cls is Proposed else H; m.canvas.winfo_height=lambda h=h:h
    if cls is Proposed: m.keys+=12
    m.show(T,"ableton",None)
    for r,(a,b,what) in enumerate(((0,T.duration,"a whole song"),(at,at+15,"15 seconds of it"))):
        m.left,m.right=a,b
        if cls is Proposed and r==1: m.reason=next((q for q,_ in why.most_common() if q!="takes_per_pitch"),None)
        m.draw(); note=f" White: the pointer is on “{note_map.OPTIONS[m.reason].leaves_out}” below." if getattr(m,"reason",None) else ""
        x,y=col*(W+20)+10,r*(H2+G+14)+G; parts+=[cap(x,y-7,f"{title} ({what})."+note),svg(m.canvas,x,y,h)]
    if cls is Proposed: print(f"RESULT map in the default window: {W}x{H} pixels; a semitone is {m.row:.1f} pixels high, a box {min(14,max(3,m.row*.8)):.1f}; {len(T.takes)} notes in {T.duration:.0f} s, {len(kept)} slices; left out: {dict(why)}")
tw,th=2*W+40,2*(H2+G+14); print(f"RESULT the map now gets {H} of the {PH} pixels it shares with the tables; proposed {H2}: a box is then {min(14,max(3,m.row*.8)):.1f} pixels high when zoomed in"); open(sys.argv[1],"w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{tw}" height="{tw}" viewBox="0 0 {tw} {tw}"><rect width="{tw}" height="{tw}" fill="#f0f0f0"/>'+"".join(parts)+"</svg>"); root.destroy()
