"""Reproduce the personalized NEX training experiment.
Run from project root with the original user-owned recording and the optional
independent microphone WAV. This is not needed to operate EDITH.
"""
import os,sys,time,json,argparse,subprocess
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
cli=argparse.ArgumentParser()
cli.add_argument("recording",help="Original 117-second labeled M4A, using the recorded order")
cli.add_argument("--mic-test",help="Optional independent 16 kHz mono PCM WAV")
cli.add_argument("--output",default="nex-candidate.npz",help="New candidate profile; do not overwrite deployed weights")
args=cli.parse_args()
if Path(args.output).exists():cli.error("Output exists; choose a fresh filename")
import numpy as np
from scipy.signal import resample
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from nex_model import *
from audio import EnergyDetector,FRAME_BYTES
from fast_voice import FastPipeline
rng=np.random.default_rng(77)
pcm=subprocess.check_output(["ffmpeg","-loglevel","error","-i",args.recording,"-ac","1","-ar","16000","-f","s16le","-"])
x=np.frombuffer(pcm,dtype="<i2")
def clip(a,b):return x[round(a*RATE):round(b*RATE)]
# Sample boundaries identified from waveform; recording order confirmed by user.
solo=[(3.36,3.64),(4.08,4.35),(4.77,5.00),(5.46,5.72),(6.17,6.40),(6.81,7.11),(7.83,8.31),(8.56,8.88),(9.18,9.50),(10.23,10.77),(11.24,11.47),(12.15,12.45),(13.59,14.06),(14.84,15.13),(16.17,16.38),(17.99,18.46),(19.63,19.96),(21.20,21.67),(22.69,22.92),(24.42,24.79),(26.48,26.69),(28.36,28.62),(30.29,30.56),(32.09,32.53),(33.05,33.36)]
cmd=[(36.95,37.32,39.74),(40.48,40.70,42.48),(43.81,44.14,45.86),(47.28,47.69,49.51),(51.11,51.27,53.13),(54.66,54.98,57.35)]
neg=[(72.75,73.65),(74.8,77.72),(78.5,81.62),(82.95,84.28),(85.16,86.88),(90.23,90.79),(94.74,97.02),(102.86,104.89),(105.90,108.83),(109.97,112.48),(113.70,115.05)]
hold={2,7,10,15,20,23,24}
cal={5,12,18,21}
train=[s for i,s in enumerate(solo) if i not in hold|cal]+[s[:2] for s in cmd[:3]]
poscal=[s for i,s in enumerate(solo) if i in cal]+[cmd[3][:2]]
postest=[s for i,s in enumerate(solo) if i in hold]+[s[:2] for s in cmd[4:]]
def aug(raw,k):
    y=raw.astype(np.float32)
    speed=1 if k==0 else rng.uniform(.80,1.25)
    gain=1 if k==0 else rng.uniform(.38,2.5)
    if k:y=resample(y,round(len(y)/speed)).astype(np.float32)*gain
    if k and rng.random()<.75:
        noise=rng.normal(0,rng.uniform(.3,5),len(y))
        y+=noise
    return np.clip(y,-32768,32767).astype("<i2"),speed
X=[]; Y=[]
def add(v,y):
    X.extend(v);Y.extend([y]*len(v))
for a,b in train:
    # Preserve very quiet consonants just beyond amplitude-defined boundaries.
    s=max(0,a-.22); e=b+.16
    for k in range(16):
        y,speed=aug(clip(s,e),k)
        f=features(y.tobytes())
        first=onset(f)
        if first is None:continue
        # end is feature-frame index after the nominal vocal boundary.
        last=int(round((b-s)/speed*100))-1
        pairs=[(st,en) for st in range(max(0,first-3),first+4,2) for en in range(last-3,last+5,2) if MIN_LEN<=en-st<=MAX_LEN and en<=len(f)]
        if pairs:
            aa,bb=np.array(pairs).T;add(vector_batch(f,aa,bb),1)
        pairs=[(first,en) for en in range(first+MIN_LEN,max(first+MIN_LEN,last-9),3) if en<=len(f)]
        if pairs:
            aa,bb=np.array(pairs).T;add(vector_batch(f,aa,bb),0)
# Ordinary speech and command body: candidate windows at differing syllable starts.
negative_train=neg[:4]+neg[8:10]+[(a+.10,e) for _,a,e in cmd[:3]]
for a,b in negative_train:
    for k in range(10):
        y,_=aug(clip(max(0,a-.05),b),k)
        f=features(np.r_[np.zeros(4000,dtype="<i2"),y].tobytes())
        # Explicitly train the exact onset candidates used by the deployed engine.
        st0=onset(f)
        if st0 is not None:
            focused=[(st,en) for st in range(max(0,st0-4),st0+5,2)
                     for en in range(st+MIN_LEN,min(len(f),st+MAX_LEN)+1,2)
                     if np.count_nonzero(f[en:en+3,-1]<max(-75,float(np.max(f[st:en,-1]))-16))>=2]
            if focused:
                aa,bb=np.array(focused).T
                for rep in range(3):add(vector_batch(f,aa,bb),0)
        pairs=[]
        for st in range(0,len(f)-MIN_LEN,6):
            if f[st,-1]<-65:continue
            for l in (16,20,24,28,34,40,48,58,68):
                if st+l<=len(f):pairs.append((st,st+l))
        if pairs:
            aa,bb=np.array(pairs).T;add(vector_batch(f,aa,bb),0)
X=np.asarray(X);Y=np.asarray(Y)
print("TRAIN windows",X.shape,"positives",sum(Y),"negatives",sum(1-Y),flush=True)
# Fit standardization using training data only, fold into weights for tiny runtime.
mu=X.mean(0); sd=np.maximum(X.std(0),.10)
class Dummy:
    def feed(self,pcm):pass
    def finish(self):return {"text":"","result":[]}
def run(params,a,b,raw=None):
    if raw is None:raw=np.r_[np.zeros(int(.35*RATE),dtype="<i2"),clip(max(0,a-.15),b+.15)]
    w=NexWake(params=params)
    hits=[]
    p=FastPipeline(w,Dummy,EnergyDetector(),lambda hit,delay:hits.append((round(p.frames*.02,2),delay)),lambda _:False)
    # Keep wake detection isolated so no real ASR is needed.
    prev=-1; best=-float("inf")
    raw=np.r_[raw,np.zeros(RATE,dtype="<i2")]
    for j in range(0,len(raw)//320*320,320):
        p.feed(raw[j:j+320].tobytes())
        best=max(best,w.best_score)
    return hits,best
for C in (1.,5.,12.):
    ix=np.r_[np.flatnonzero(Y),rng.choice(np.flatnonzero(1-Y),sum(Y)*2,replace=False)]
    model=MLPClassifier(hidden_layer_sizes=(24,),activation="tanh",alpha=C,max_iter=80,batch_size=128,random_state=77,early_stopping=False).fit((X[ix]-mu)/sd,Y[ix])
    hidden=(model.coefs_[0]/sd[:,None]).astype(np.float32)
    offset=(model.intercepts_[0]-mu@hidden).astype(np.float32)
    params=dict(version=1,weight=model.coefs_[1].ravel().astype(np.float32),bias=float(model.intercepts_[1][0]),hidden=hidden,offset=offset,threshold=1000.)
    cp=[run(params,a,b)[1] for a,b in poscal]
    cn=[run(params,a,b)[1] for a,b in neg[4:6]]
    print("C",C,"cal pos",np.round(cp,2),"cal neg",np.round(cn,2),flush=True)
    # Require at least two candidate score checks, choose threshold from calibration only.
    thresholds=np.linspace(max(cn)+.2,min(cp)-.2,8) if min(cp)>max(cn)+.4 else np.linspace(max(cn)+.2,max(cp),8)
    out=[]
    for t in thresholds:
        params["threshold"]=float(t)
        ps=[bool(run(params,a,b)[0]) for a,b in poscal]
        ns=[bool(run(params,a,b)[0]) for a,b in neg[4:6]]
        out.append((sum(ps),-sum(ns),float(t)))
    best=max(out,key=lambda row:(row[1],row[0],row[2]))
    print("chosen",best,flush=True)
    if C==1. or (best[1],best[0])>(best_quality[1],best_quality[0]):
        selected=params.copy();selected["threshold"]=best[2];best_quality=best
print("SELECTED",selected["threshold"],flush=True)
print("TEST solo + command",[(a,run(selected,a,b)) for a,b in postest],flush=True)
print("DEVELOPMENT neg",[(a,run(selected,a,b)) for a,b in neg],flush=True)
print("FULL COMMAND TEST",[(a,run(selected,a,e)) for a,b,e in cmd[4:]],flush=True)
# New waveform region not used in fitting or calibration.
print("UNUSED COMMAND REGION",[(a,run(selected,a,e)) for a,e in [(58.55,62.15),(62.71,68.60)]],flush=True)
import wave
if args.mic_test:
    with wave.open(args.mic_test) as r:
        if (r.getframerate(),r.getnchannels(),r.getsampwidth())!=(16000,1,2):raise ValueError("Expected 16 kHz mono 16-bit WAV")
        raw=np.frombuffer(r.readframes(r.getnframes()),"<i2")
    print("INDEPENDENT MIC",run(selected,0,0,raw),flush=True)
np.savez_compressed(args.output,**selected)
