"""Live verification of the actual configured wake + command engines.
Record in RAM, then replay the captured samples without modifying tasks.
"""
import sys
from audio import RATE, FRAME_BYTES, make_detector, peak_level
from fast_voice import FastPipeline
from voice import load_command_backend, input_device
from kws import make_wake
from wake import WakeSession
from app import correct_speech, init, get_pause_seconds

def capture(prompt,seconds):
    import sounddevice as sd
    input("\n"+prompt+"\nPress Enter when ready.")
    chunks=[]
    with sd.RawInputStream(samplerate=RATE,channels=1,dtype="int16",
                           blocksize=RATE//25,device=input_device()) as stream:
        print("SPEAK NOW",flush=True)
        for _ in range(int(seconds*25)):
            raw,overflow=stream.read(RATE//25)
            if overflow:raise RuntimeError("Microphone overflow; retry the check.")
            chunks.append(bytes(raw))
    pcm=b"".join(chunks)
    print("Microphone peak:",peak_level(pcm),"dBFS")
    return pcm

def evaluate(wake,factory,pcm,accurate):
    detector,_=make_detector()
    gate=WakeSession()
    hits=[];commands=[];tasks=[];review=[]
    def on_wake(hit,delay):
        gate.activate();hits.append((hit.keyword,delay))
    def on_result(result):
        text=result.get("text","")
        if result.get("error"):review.append(result["error"]);gate.clear();return False
        commands.append(text)
        outcome=gate.process(text,allow_wake=False,transform=correct_speech)
        if result.get("review_reason"):
            review.append(result["review_reason"]);gate.clear();return False
        if outcome["kind"]=="task":
            task=outcome["task"];tasks.append((task["title"],task["due"]))
        return gate.remaining()>0
    pipe=FastPipeline(wake,factory,detector,on_wake,lambda text:on_result({"text":text}),gate.clear,gate.touch,
                      pause_seconds=get_pause_seconds(),on_result=on_result if accurate else None,full_context=accurate)
    for pos in range(0,len(pcm),FRAME_BYTES*2):
        pipe.feed(pcm[pos:pos+FRAME_BYTES*2])
    for _ in range(450):pipe.feed(b"\x00"*FRAME_BYTES)
    return {"wake":hits,"commands":commands,"would_save":tasks,"would_review":review,"ignored":pipe.ignored}

def main():
    import sounddevice as sd
    print("EDITH v2.7 listening check. Stop the app first. No audio/task files are saved.")
    print("Input:",sd.query_devices(input_device(),"input")["name"])
    init()
    name,factory,legacy,accurate=load_command_backend()
    wake,_=make_wake(legacy);print("Engines:",wake.name,"|",name)
    prompts=["NEXT, today I have to submit my assignment by tomorrow.",
             "NEXT, remind me to call my teacher tomorrow evening.",
             "NEXT, mujhe kal assignment submit karna hai."]
    hits=tasks=0
    for prompt in prompts:
        pcm=capture("Say naturally: "+prompt,8)
        w,_=make_wake(legacy)
        result=evaluate(w,factory,pcm,accurate)
        print("Result:",result,flush=True)
        hits+=bool(result["wake"]);tasks+=bool(result["would_save"])
        if not result["wake"]:
            independent=factory()
            independent.feed(pcm)
            print("Independent transcription (wake missed):",independent.finish().get("text",""))
    ordinary=capture("Say: I will go to the next page. Do not start with NEXT.",5)
    w,_=make_wake(legacy)
    result=evaluate(w,factory,ordinary,accurate)
    print("Ordinary phrase wake hits:",result["wake"])
    print("Wake detections:",hits,"/ 3 | proposed automatic tasks:",tasks,"/ 3")
    print("Check transcript accuracy manually; no tasks or audio were written.")

if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:print("Check cancelled.");sys.exit(1)
    except Exception as e:print("Check failed:",e);sys.exit(1)
