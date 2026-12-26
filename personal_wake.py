"""Local, few-shot acoustic keyword matching; no speech or speaker transcription.

Features are 12 weighted mel cepstra, resampled to a small temporal template.
Everything is bounded to the beginning of a VAD speech segment. Training and
verification are performed on the user's actual microphone by train_wake.py.
"""
from pathlib import Path
import os
import numpy as np
from audio import RATE

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "data" / "edith_wake_profile.npz"
VERSION = 1
FRAME = 400
HOP = 160
FFT = 512
N_MELS = 26
N_CEP = 12
STEPS = 32
MIN_FRAMES = 16       # at least 160 ms of acoustic pattern
MAX_FRAMES = 160      # at most 1.6 seconds
MAX_STREAM = 220      # initial segment only (includes pre-roll)
CHECK_EVERY = 4       # candidate check every 40 ms

def mel(hz):
    return 2595 * np.log10(1 + hz / 700)

def hz(m):
    return 700 * (10**(m / 2595) - 1)

def _filters():
    f = np.arange(FFT//2 + 1) * RATE / FFT
    b = hz(np.linspace(mel(90), mel(7200), N_MELS+2))
    lo = (f[None,:] - b[:-2,None]) / (b[1:-1,None] - b[:-2,None])
    hi = (b[2:,None] - f[None,:]) / (b[2:,None] - b[1:-1,None])
    return np.maximum(0, np.minimum(lo, hi)).astype(np.float32)

FILTERS = _filters()
DCT = (np.sqrt(2/N_MELS) * np.cos(np.pi/N_MELS *
       np.arange(1,N_CEP+1)[:,None] * (np.arange(N_MELS)[None,:]+0.5))).astype(np.float32)
WINDOW = np.hamming(FRAME).astype(np.float32)
# Suppress dominance of the lowest cepstrum without erasing phonetic shape.
WEIGHTS = (1 / np.sqrt(np.arange(1,N_CEP+1))).astype(np.float32)

class Features:
    """Incremental feature extraction with bounded carry-over samples."""
    def __init__(self):
        self.tail = np.empty(0, np.float32)
    def feed(self, pcm):
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        x = np.concatenate((self.tail, x))
        if len(x) < FRAME:
            self.tail = x
            return np.empty((0,N_CEP), np.float32), np.empty(0,np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
        energy = 10*np.log10(np.maximum(np.mean(windows*windows,axis=1),1e-10))
        # Pre-emphasis inside each short frame; remove dominant DC/rumble.
        pre = windows.copy()
        pre[:,1:] = windows[:,1:] - .97*windows[:,:-1]
        pre[:,0] = windows[:,0]
        power = np.abs(np.fft.rfft(pre * WINDOW, n=FFT, axis=1))**2
        logmel = np.log(np.maximum(power @ FILTERS.T,1e-10))
        cep = np.tanh((logmel @ DCT.T) * WEIGHTS / 3.0).astype(np.float32)
        self.tail = x[len(windows)*HOP:].copy()
        return cep, energy.astype(np.float32)

def get_features(pcm):
    return Features().feed(pcm)

def onset(energy):
    """Find the first sustained energy rise, including low-energy beginnings."""
    if len(energy)<3:
        return None
    floor = float(np.percentile(energy[:min(12,len(energy))],25))
    threshold = max(-59.,min(-34.,floor+10.))
    active = energy >= threshold
    found = np.flatnonzero(active[:-1] & active[1:])
    return max(0,int(found[0])-1) if len(found) else None

def trim_sample(pcm):
    cep,energy = get_features(pcm)
    start = onset(energy)
    if start is None:
        raise ValueError("No clear speech onset. Wait briefly before speaking and try again.")
    # Find tail with an amplitude-relative floor. Ignore isolated noisy frames.
    peak = float(np.max(energy))
    threshold = max(-57., peak-26.)
    active = energy >= threshold
    ends = np.flatnonzero(active[:-1] & active[1:])
    if not len(ends):
        raise ValueError("No usable keyword speech.")
    end = min(len(cep),int(ends[-1])+3)
    count=end-start
    if not MIN_FRAMES<=count<=MAX_FRAMES:
        raise ValueError(f"Keyword duration {count*.01:.2f}s is outside 0.16-1.60s. Say only EDITH.")
    if peak < -45:
        raise ValueError("Keyword sample is too quiet. Speak at your usual microphone distance.")
    return cep[start:end], count

def resample(x):
    if len(x)==STEPS:
        return x.astype(np.float32,copy=True)
    grid=np.linspace(0,len(x)-1,STEPS)
    a=grid.astype(int)
    b=np.minimum(a+1,len(x)-1)
    w=(grid-a).astype(np.float32)[:,None]
    return (x[a]*(1-w)+x[b]*w).astype(np.float32)

def distances(templates, query):
    """Scale-independent time-normalized distance, including temporal changes."""
    delta = templates-query[None,:,:]
    plain=np.sqrt(np.mean(delta**2,axis=(1,2)))
    temporal=np.sqrt(np.mean(np.diff(delta,axis=1)**2,axis=(1,2)))
    return .82*plain+.18*temporal

def nearest(templates, lengths, query, length):
    valid=(length>=lengths*.63)&(length<=lengths*1.50)
    if np.count_nonzero(valid)<2:
        return float("inf")
    scores=distances(templates[valid], query)
    return float(np.mean(np.partition(scores,1)[:2]))

def calibration(templates, lengths):
    if len(templates)<4:
        raise ValueError("At least four keyword examples are required.")
    scores=[]
    for i,x in enumerate(templates):
        keep=np.arange(len(templates))!=i
        scores.append(nearest(templates[keep],lengths[keep],x,lengths[i]))
    return np.asarray(scores)

def save_profile(path, templates, lengths, threshold):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,version=np.array(VERSION),
             templates=np.asarray(templates,np.float32),lengths=np.asarray(lengths,np.int32),
             threshold=np.array(float(threshold)))
    os.replace(tmp,path)

def load_profile(path=PROFILE):
    path=Path(path)
    if path.stat().st_size>512*1024:
        raise ValueError("Unexpected wake profile size.")
    with np.load(path,allow_pickle=False) as data:
        version=int(data["version"])
        templates=np.asarray(data["templates"],dtype=np.float32)
        lengths=np.asarray(data["lengths"],dtype=np.int32)
        threshold=float(data["threshold"])
    if (version!=VERSION or templates.ndim!=3 or templates.shape[1:]!=(STEPS,N_CEP)
        or not 4<=len(templates)<=12 or lengths.shape!=(len(templates),)
        or not np.isfinite(templates).all() or np.any(abs(templates)>1.001)
        or np.any(lengths<MIN_FRAMES) or np.any(lengths>MAX_FRAMES)
        or not np.isfinite(threshold) or not .01<=threshold<=.85):
        raise ValueError("Wake profile is invalid; rerun train-wake.bat.")
    return templates,lengths,threshold

class PersonalWake:
    """Wake-only matching, trained on the user's pronunciation."""
    name="Personal acoustic wake"
    def __init__(self,path=PROFILE,*,templates=None,lengths=None,threshold=None):
        if templates is None:
            templates,lengths,threshold=load_profile(path)
        self.templates=np.asarray(templates,np.float32)
        self.lengths=np.asarray(lengths,np.int32)
        self.threshold=float(threshold)
        self.min_len=max(MIN_FRAMES,int(np.floor(min(self.lengths)*.63)))
        self.max_len=min(MAX_FRAMES,int(np.ceil(max(self.lengths)*1.50)))
        self.reset()
    def reset(self):
        self.fe=Features()
        self.cep=np.empty((0,N_CEP),np.float32)
        self.energy=np.empty(0,np.float32)
        self.start=None
        self.checked=0
        self.best_score=float("inf")  # observable for training; no audio stored
        self.last_match=None
        self.previous_candidate=None
        self.best_pair_score=float("inf")
        self.closed=False
    def feed(self,pcm):
        if self.closed:
            return None
        cep, energy=self.fe.feed(pcm)
        if not len(cep):
            return None
        self.cep=np.concatenate((self.cep,cep),axis=0)[:MAX_STREAM]
        self.energy=np.concatenate((self.energy,energy))[:MAX_STREAM]
        n=len(self.cep)
        if self.start is None:
            # FastPipeline includes pre-roll; don't estimate floor from only
            # the first two frames. Wait at most ~130 ms for this estimate.
            if n<12:
                return None
            self.start=onset(self.energy)
            if self.start is None:
                if n>=MAX_STREAM:self.closed=True
                return None
        if n-self.start<self.min_len:
            return None
        if n-self.checked<CHECK_EVERY:
            return None
        self.checked=n
        # Score the last few possible boundaries and a tiny onset jitter.
        # Accept two overlapping checks, then return the best acoustic end.
        best=None
        for start in range(max(0,self.start-2),self.start+3,2):
            for end in range(n,max(start+self.min_len-1,n-9),-2):
                length=end-start
                if not self.min_len<=length<=self.max_len:
                    continue
                score=nearest(self.templates,self.lengths,resample(self.cep[start:end]),length)
                if best is None or score<best[0]:
                    best=(score,start,end)
        if best is not None:
            self.best_score=min(self.best_score,best[0])
            if self.previous_candidate is not None:
                self.best_pair_score=min(self.best_pair_score,max(best[0],self.previous_candidate))
            self.previous_candidate=best[0]
            if best[0]<=self.threshold:
                if self.last_match is not None:
                    candidate=min(best,self.last_match,key=lambda x:x[0])
                    self.closed=True
                    from kws import Hit
                    # End of final analysis frame, not the detection instant.
                    return Hit("EDITH",candidate[1]*HOP/RATE,
                               ((candidate[2]-1)*HOP+FRAME)/RATE, True)
                self.last_match=best
            elif self.last_match is not None:
                # One isolated low-distance window is insufficient.
                self.last_match=None
        if n>=MAX_STREAM or n-self.start>self.max_len+8:
            self.closed=True
        return None
