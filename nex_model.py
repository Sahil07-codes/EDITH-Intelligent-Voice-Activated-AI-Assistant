"""Small trained NEX onset classifier. Runtime dependencies: NumPy only."""
from pathlib import Path
import numpy as np
from audio import RATE
from personal_wake import FILTERS, WINDOW, FRAME, HOP, FFT, DCT

MODEL = Path(__file__).resolve().parent / "models" / "nex-personal.npz"
ROBUST_MODEL = MODEL.with_name("nex-robust.npz")
STEPS=20
DIM=STEPS*14+1
MIN_LEN=16
MAX_LEN=72

class FeatureStream:
    def __init__(self):
        self.tail=np.empty(0,np.float32)
    def feed(self,pcm):
        x=np.r_[self.tail,np.frombuffer(pcm,dtype="<i2").astype(np.float32)/32768]
        if len(x)<FRAME:
            self.tail=x
            return np.empty((0,14),np.float32)
        w=np.lib.stride_tricks.sliding_window_view(x,FRAME)[::HOP]
        energy=10*np.log10(np.maximum(np.mean(w*w,axis=1),1e-12))
        pre=w.copy()
        pre[:,1:]-=.95*w[:,:-1]
        p=np.abs(np.fft.rfft(pre*WINDOW,n=FFT,axis=1))**2
        mel=p@FILTERS.T
        # Relative power floor: independent of input gain.
        logmel=np.log(np.maximum(mel, np.maximum(mel.max(axis=1,keepdims=True)*1e-5,1e-14)))
        cep=logmel@DCT.T/8
        flat=np.log(np.maximum(mel.mean(axis=1),1e-14))-np.mean(logmel,axis=1)
        self.tail=x[len(w)*HOP:].copy()
        return np.column_stack((cep,flat/5,energy)).astype(np.float32)

def features(pcm):
    return FeatureStream().feed(pcm)

def onset(f,robust=False):
    if len(f)<4:return None
    e=f[:,-1]
    floor=np.percentile(e[:min(12,len(e))],30)
    threshold=max(-70,min(-39,floor+7)) if robust else max(-67,min(-42,floor+12))
    active=e>threshold
    ix=np.flatnonzero(active[:-1]&active[1:])
    return int(ix[0]) if len(ix) else None

def vector_batch(f,starts,ends):
    starts=np.asarray(starts)
    ends=np.asarray(ends)
    lens=ends-starts
    grid=starts[:,None]+(lens[:,None]-1)*np.linspace(0,1,STEPS)[None,:]
    lo=grid.astype(int); hi=np.minimum(lo+1,ends[:,None]-1)
    w=(grid-lo).astype(np.float32)
    values=f[lo]*(1-w[:,:,None])+f[hi]*w[:,:,None]
    # Energy relative to peak, rather than microphone volume.
    values[:,:,-1]=np.maximum(-45,values[:,:,-1]-np.max(values[:,:,-1],axis=1,keepdims=True))/20
    return np.column_stack((values.reshape(len(starts),-1),np.log(lens/32))).astype(np.float32)

def candidates(n,start,robust=False):
    # Two endpoints per 20 ms tick and three start offsets.
    return [(a,b) for a in range(max(0,start-(6 if robust else 3)),start+(7 if robust else 4),3)
            for b in range(n-1,n+1) if MIN_LEN<=b-a<=MAX_LEN]

class NexWake:
    name="Trained personal NEX"
    personal_trained=True
    def __init__(self,path=MODEL,*,params=None):
        if params is None:
            path=Path(path)
            if path.stat().st_size>250000:raise ValueError("Invalid trained NEX model size")
            with np.load(path,allow_pickle=False) as z:params={k:z[k] for k in z.files}
        self.version=int(params["version"])
        if self.version not in (1,2):raise ValueError("Unsupported NEX model version")
        self.robust=self.version==2
        self.name="Noise-adaptive trained NEX" if self.robust else "Trained personal NEX"
        self.weight=np.asarray(params["weight"],np.float32)
        self.bias=float(params["bias"])
        self.hidden=np.asarray(params["hidden"],np.float32) if "hidden" in params else None
        self.offset=np.asarray(params["offset"],np.float32) if "offset" in params else None
        if self.hidden is not None and (self.hidden.shape!=(DIM,24) or self.offset.shape!=(24,) or not np.isfinite(self.hidden).all() or not np.isfinite(self.offset).all()):raise ValueError("Invalid NEX hidden layer")
        self.threshold=float(params["threshold"])
        if self.weight.shape!=((24,) if self.hidden is not None else (DIM,)) or not np.isfinite(self.weight).all() or not np.isfinite([self.bias,self.threshold]).all():raise ValueError("Invalid trained NEX model")
        self.reset()
    def reset(self):
        self.fe=FeatureStream()
        self.f=np.empty((0,14),np.float32)
        self.start=None
        self.checked=0
        self.closed=False
        self.best_score=-float("inf")
        self.last=None
    def feed(self,pcm):
        if self.closed:return None
        new=self.fe.feed(pcm)
        if not len(new):return None
        self.f=np.concatenate((self.f,new),axis=0)[:160]
        n=len(self.f)
        if self.start is None:
            if n<12:return None
            self.start=onset(self.f,self.robust)
            if self.start is None:
                if n>=160:self.closed=True
                return None
        # Score each newly available endpoint tick, even for multi-frame blocks.
        first=max(self.checked+1,self.start+MIN_LEN)
        for end in range(first,n-3+1):
            if end%2:continue
            c=candidates(end,self.start,self.robust)
            # A short low-energy boundary confirms a full keyword, not
            # merely the first syllable of an ordinary sentence.
            if self.robust:
                # Relative-to-ambient boundary, so fan noise is not mistaken
                # for a never-ending wake word. Allow a shallow valley only
                # for stronger scores below.
                floor=float(np.percentile(self.f[:max(3,self.start),-1],25))
                strong=[]
                weak=[]
                for a,b in c:
                    peak=float(np.max(self.f[a:b,-1]))
                    threshold=min(peak-6,max(peak-16,floor+5,-75.))
                    if np.count_nonzero(self.f[b:b+3,-1]<threshold)>=2:
                        strong.append((a,b))
                    else:weak.append((a,b))
                c=strong+weak
                n_strong=len(strong)
            else:
                c=[(a,b) for a,b in c if np.count_nonzero(
                    self.f[b:b+3,-1] < max(-75.,float(np.max(self.f[a:b,-1]))-16))>=2]
                n_strong=len(c)
            if not c:continue
            a,b=np.array(c).T
            v=vector_batch(self.f,a,b)
            scores=(np.tanh(v@self.hidden+self.offset) if self.hidden is not None else v)@self.weight+self.bias
            if self.robust and n_strong<len(c):
                # No pause between NEXT and task: require a stronger match
                # and still require consistent detections across two ticks.
                scores[n_strong:]-=2.0
            i=int(np.argmax(scores)); s=float(scores[i])
            self.best_score=max(self.best_score,s)
            if s>=self.threshold:
                if self.last is not None and end-self.last[3]<=2:
                    best=max(self.last,(s,int(a[i]),int(b[i]),end))
                    self.closed=True
                    from kws import Hit
                    return Hit("NEX",best[1]*HOP/RATE,((best[2]-1)*HOP+FRAME)/RATE,True)
                self.last=(s,int(a[i]),int(b[i]),end)
            else:self.last=None
        self.checked=max(0,n-3)
        if n-self.start>MAX_LEN+6 or n>=160:self.closed=True
        return None

class DualNexWake:
    """Noise-adaptive profile plus the earlier verified quiet-mic profile.

    The legacy profile is only allowed on quiet pre-roll; a single bounded
    detector session evaluates both small networks, never full speech ASR.
    """
    name="Dual-profile NEX (noise-adaptive)"
    personal_trained=True
    robust=True
    threshold=0.0
    def __init__(self):
        self.primary=NexWake(ROBUST_MODEL)
        self.quiet=NexWake(MODEL)
        self.reset()
    def reset(self):
        self.primary.reset()
        self.quiet.reset()
        self.closed=False
        self.best_score=-float("inf")
    def feed(self,pcm):
        if self.closed:return None
        hit=self.primary.feed(pcm)
        backup=self.quiet.feed(pcm)
        self.best_score=max(self.best_score,self.primary.best_score-self.primary.threshold)
        f=self.primary.f
        quiet=len(f)>=4 and float(np.percentile(f[:min(12,len(f)),-1],25)) < -60.
        if quiet:
            self.best_score=max(self.best_score,self.quiet.best_score-self.quiet.threshold)
        if hit or (backup and quiet):
            self.closed=True
            return hit or backup
        if self.primary.closed and self.quiet.closed:self.closed=True
        return None
