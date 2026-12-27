"""Is a spectrogram behind the notes feasible on a Tk canvas? Times the image work only, without opening a window on screen."""
import sys, time, tkinter as tk, numpy as np
sys.path[:0]=[str(__import__("pathlib").Path(__file__).resolve().parents[1])]
from quality.pieces import PIECES, SR as sr, SoundFont, piece
from isolate import stft
font=SoundFont(); mono=np.concatenate([piece(font,*p)[0] for p in PIECES.values()])
t=time.perf_counter(); S=np.abs(stft(mono[:sr*180],4096,1024)); print("spectrogram of",round(len(mono)/sr),"s:",round(time.perf_counter()-t,2),"s",S.shape)
f=np.arange(S.shape[0])*sr/4096; midi=np.arange(24,108,1/3); rows=np.clip(np.searchsorted(f,440*2**((midi-69)/12)),0,len(f)-1)
P=20*np.log10(S[rows][::-1]+1e-6); P=np.clip((P-P.max()+70)/70,0,1)
root=tk.Tk(); root.withdraw(); c=tk.Canvas(root,width=1000,height=500); c.pack()
def image(left,right,w=1000,h=500):
    cols=np.linspace(left*P.shape[1],right*P.shape[1]-1,w).astype(int); r=np.linspace(0,P.shape[0]-1,h).astype(int)
    g=(P[r][:,cols]*255).astype(np.uint8); rgb=np.repeat(g[:,:,None],3,2)
    return tk.PhotoImage(data=b"P6 %d %d 255 "%(w,h)+rgb.tobytes(),format="ppm")
item=c.create_image(0,0,anchor="nw"); ts=[]
for z in np.linspace(1,.1,12):
    t=time.perf_counter(); im=image(0,z); c.itemconfigure(item,image=im); root.update_idletasks(); ts.append(time.perf_counter()-t)
print("new 1000x500 picture for a zoom step: median",round(1000*np.median(ts)),"ms")
ids=[c.create_rectangle(i%900,i%480,i%900+20,i%480+8,width=0,fill="#36c") for i in range(1000)]
t=time.perf_counter()
for k in range(20): c.move(ids[k],3,0); root.update_idletasks()
print("moving one of 1000 note boxes:",round(1000*(time.perf_counter()-t)/20,2),"ms")
t=time.perf_counter()
for k in range(5):
    c.delete("all"); item=c.create_image(0,0,anchor="nw",image=im)
    for i in range(1000): c.create_rectangle(i%900,i%480,i%900+20,i%480+8,width=0,fill="#36c")
    root.update_idletasks()
print("redrawing all 1000 boxes, as now:",round(1000*(time.perf_counter()-t)/5,1),"ms"); root.destroy()
