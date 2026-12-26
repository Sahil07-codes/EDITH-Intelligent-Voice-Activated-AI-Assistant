"""Interactive calibration of the keyword, NOT speaker enrollment.

Only derived keyword features and a calibrated threshold are written,
and only if fresh microphone verification succeeds. No audio is saved.
"""
import argparse
import math
import sys
import numpy as np
from audio import RATE, FRAME_BYTES, make_detector
from personal_wake import PROFILE, PersonalWake, trim_sample, resample, save_profile
from fast_voice import FastPipeline, VoskCommand
from wake import WakeSession

SILENCE=b"\x00"*FRAME_BYTES
EXAMPLES=5

class NoCommand:
    def feed(self,pcm):pass
    def finish(self):return {"text":"","result":[]}

class TrackingWake:
    def __init__(self,engine):
        self.engine=engine
        self.score=float("inf")
    def reset(self):
        self.engine.reset()
    def feed(self,pcm):
        hit=self.engine.feed(pcm)
        self.score=min(self.score,self.engine.best_pair_score)
        return hit

def probe(pcm, templates, lengths, threshold=0., model=None):
    detector,_=make_detector()
    wake=TrackingWake(PersonalWake(templates=templates,lengths=lengths,threshold=threshold))
    hits=[]
    commands=[]
    tasks=[]
    gate=WakeSession()
    def on_wake(hit,delay):
        gate.activate()
        hits.append((hit.keyword,delay))
    def on_command(text):
        commands.append(text)
        outcome=gate.process(text,allow_wake=False)
        if outcome["kind"]=="task":
            tasks.append(outcome["task"])
        return gate.remaining()>0
    pipeline=FastPipeline(wake,lambda:VoskCommand(model) if model is not None else NoCommand(),
                          detector,on_wake,on_command,gate.clear)
    # Match the live WebRTC-VAD pipeline and supply time to finish a phrase.
    for pos in range(0,len(pcm),FRAME_BYTES*2):
        pipeline.feed(pcm[pos:pos+FRAME_BYTES*2])
    for _ in range(75):
        pipeline.feed(SILENCE)
    return {"hits":hits,"score":wake.score,"commands":commands,"tasks":tasks}

def record(prompt, seconds):
    import sounddevice as sd
    from voice import input_device
    input("\n"+prompt+"\nPress Enter when ready.")
    chunks=[]
    overflow=False
    with sd.RawInputStream(samplerate=RATE,blocksize=RATE//25,
           channels=1,dtype="int16",device=input_device()) as stream:
        print("SPEAK NOW",flush=True)
        for _ in range(int(seconds*25)):
            raw,err=stream.read(RATE//25)
            chunks.append(bytes(raw))
            overflow|=bool(err)
    if overflow:
        raise RuntimeError("Microphone overflow during training; close other audio-heavy apps and retry.")
    print("Done.",flush=True)
    return b"".join(chunks)

def choose_threshold(positives, negatives):
    p=float(max(positives))
    n=float(min(negatives))
    if not math.isfinite(p):
        raise ValueError("A training example never formed a complete match. Repeat training using one consistent pronunciation.")
    if p<.0 or p>.80:
        raise ValueError("Keyword examples are too inconsistent. Repeat them in the same natural voice.")
    if math.isfinite(n) and n<=p+.012:
        raise ValueError("The wake word overlaps ordinary speech in these samples. Repeat training, or use a more distinctive phrase such as 'Hey EDITH'.")
    threshold=max(.015,p+max(.012,p*.15))
    if math.isfinite(n):
        threshold=min(threshold,(p+n)/2)
    return min(.85,threshold)

def main():
    from voice import input_device, load_models
    import sounddevice as sd

    parser=argparse.ArgumentParser(description="Personal EDITH keyword calibration")
    parser.add_argument("--phrase",default="EDITH",help="Pronunciation or phrase to record, e.g. Hey EDITH")
    args=parser.parse_args()
    phrase=args.phrase.strip()
    if not phrase or len(phrase)>40:parser.error("Wake phrase must be 1-40 characters")
    print("EDITH personal wake setup")
    print("Stop EDITH in the other terminal before training.")
    print("This learns the SOUND of your wake word, not voice identity.")
    print("No raw audio is saved. Existing profile is replaced only after successful verification.")
    print("Input:",sd.query_devices(input_device(),"input")["name"],flush=True)
    print(f"Say {phrase!r} exactly once per sample in your normal speaking voice, then stay quiet.")
    print("Keep the microphone at the same distance you normally use.")
    raw=[]
    templates=[]
    lengths=[]
    for index in range(EXAMPLES):
        for attempt in range(3):
            pcm=record(f"Keyword sample {index+1}/{EXAMPLES}: {phrase}",2.8)
            try:
                cep,n=trim_sample(pcm)
            except ValueError as e:
                print("Please retry:",e)
                continue
            raw.append(pcm)
            templates.append(resample(cep))
            lengths.append(n)
            print(f"Accepted sample: {n*.01:.2f}s.")
            break
        else:
            raise RuntimeError("Could not collect a clear wake word; no profile changes were made.")
    templates=np.asarray(templates,np.float32)
    lengths=np.asarray(lengths,np.int32)
    negatives=[
        record("Ordinary speech sample 1/2: say 'It is a good day.' Do NOT say the wake word.",3.5),
        record("Ordinary speech sample 2/2: say 'Today I need to finish my assignment.' Do NOT say the wake word.",4.5),
    ]
    print("\nCalibrating against the actual streaming/VAD pipeline...",flush=True)
    positive_scores=[]
    for i,pcm in enumerate(raw):
        keep=np.arange(len(raw))!=i
        result=probe(pcm,templates[keep],lengths[keep])
        positive_scores.append(result["score"])
    negative_scores=[probe(x,templates,lengths)["score"] for x in negatives]
    threshold=choose_threshold(positive_scores,negative_scores)
    print("Leave-one-out positive scores:",[round(x,4) for x in positive_scores])
    print("Ordinary speech scores:",[round(x,4) for x in negative_scores])
    print("Calibrated distance threshold:",round(threshold,4),"(lower distance is a closer match)")
    # Hold-out samples are genuinely new recordings, not training replicas.
    model=load_models()
    standalone=record(f"Verification 1/3: say only {phrase}, then stay quiet.",3.0)
    r=probe(standalone,templates,lengths,threshold,model=model)
    print("Standalone wake:",r["hits"],"| score:",round(r["score"],4))
    if not r["hits"]:
        raise RuntimeError("Fresh standalone wake failed. Profile NOT installed. Run again with consistent pronunciation.")
    if r["tasks"]:
        raise RuntimeError("Wake-only speech was interpreted as a task. Profile NOT installed. Repeat training.")
    compound=record(f"Verification 2/3: say '{phrase}, submit my assignment today.' No long pause.",5.5)
    r=probe(compound,templates,lengths,threshold,model=model)
    print("Continuous wake:",r["hits"],"| score:",round(r["score"],4))
    print("Recognized command:",r["commands"])
    print("Would save (test only):",r["tasks"])
    if not r["hits"]:
        raise RuntimeError("Wake followed immediately by a command failed. Profile NOT installed. Try consistent pronunciation.")
    if not r["tasks"]:
        print("NOTE: Wake succeeded, but Vosk did not produce a complete task. The speech model is a separate issue.")
    distractor=record("Verification 3/3: say 'I need to call my teacher tomorrow.' Do NOT say the wake word.",4.5)
    r=probe(distractor,templates,lengths,threshold)
    print("Ordinary speech wake hits:",r["hits"],"| score:",round(r["score"],4))
    if r["hits"]:
        raise RuntimeError("Ordinary speech triggered wake. Profile NOT installed. Use a more distinctive pronunciation.")
    save_profile(PROFILE,templates,lengths,threshold)
    print("\nPERSONAL WAKE PROFILE VERIFIED AND SAVED.")
    print("Standalone and continuous wake passed; the held-out ordinary phrase did not trigger.")
    print("Open start-edith.bat. Dashboard engine should read 'Personal acoustic wake'.")
    print("No tasks were written. This validates these samples, not all possible real-world speech.")

if __name__=="__main__":
    try:
        from check_nex import main as check_trained_nex
        print("The trained NEX model is bundled. Running verification instead of legacy enrollment.")
        check_trained_nex()
    except KeyboardInterrupt:
        print("\nCancelled. Existing profile unchanged.")
        sys.exit(1)
    except Exception as e:
        print("\nTRAINING STOPPED:",e,file=sys.stderr)
        sys.exit(1)
