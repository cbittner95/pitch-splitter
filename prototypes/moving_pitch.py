"""A pitch reader that follows the note first and averages second, so vibrato doesn't pull it to one side."""
import numpy as np
from isolate import stft
from isolate_moving import follow
def moving_reading(x, sr, midi, span=90):
    """(cents off the note `midi`, how far the pitch moves, share of frames that could be read)"""
    f0=440*2**((midi-69)/12); mono=x if x.ndim==1 else x.mean(1); n=int(np.clip(2**np.ceil(np.log2(5*sr/f0)),2048,8192)); d=8; hop=n//8
    if len(mono)<n//2: return None,0.0,0.0
    X=stft(mono,n,hop); later=np.concatenate([mono[d:],np.zeros(d,mono.dtype)]); Y=stft(later,n,hop); V=np.abs(X)+1e-9; k=np.arange(V.shape[0])[:,None]
    turn=np.angle(Y*np.conj(X))-2*np.pi*k*d/n; exact=(k/n+((turn+np.pi)%(2*np.pi)-np.pi)/(2*np.pi*d))*sr
    T=V.shape[1]; edge=min(T//4,2); frames=np.arange(edge,max(edge+1,min(T,1+len(mono)//hop)-edge)); c=follow(V,exact,f0,frames,n,sr,span=span)
    # Refine: average the partials' own readings near the path, weighted by their strength.
    num=np.zeros(len(frames)); den=num.copy()
    for h in range(1,11):
        f=h*f0*2**(c/1200)
        if f.max()>min(6000,.45*sr): break
        j=np.clip(np.round(f*n/sr).astype(int),1,V.shape[0]-3); near=j[None]+np.arange(-1,2)[:,None]; b=near[V[near,frames[None]].argmax(0),np.arange(len(frames))]
        cents=1200*np.log2(np.maximum(exact[b,frames],1)/(h*f0)); ok=np.abs(cents-c)<20; w=np.sqrt(V[b,frames])*ok; num+=w*cents; den+=w
    good=den>.1*den.max() if den.max()>0 else den>0
    if good.sum()<2: return None,0.0,0.0
    path=num[good]/den[good]; w=den[good]; return float((path*w).sum()/w.sum()),float(np.ptp(np.percentile(path,[10,90]))),float(good.mean())
