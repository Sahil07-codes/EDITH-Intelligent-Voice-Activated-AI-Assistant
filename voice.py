"""EDITH wake-word listener. NEX is the dedicated wake word."""
import argparse
import datetime as dt
import json
import os
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from app import ROOT, create_task, correct_speech, get_pause_seconds, stage_voice_review, NEG, normalize_language
from audio import RATE, FRAME_SAMPLES, make_detector, peak_level
from fast_voice import FastPipeline, VoskCommand
from kws import make_wake

BLOCK=FRAME_SAMPLES*2 # 40 ms, down from 100 ms
from wake import WakeSession, WAKE_WINDOW

MODEL=ROOT/"models"/"speech"


def load_models(log_level=-1):
    import vosk
    if not MODEL.is_dir():
        raise RuntimeError("Place the Vosk speech model in models/speech")
    vosk.SetLogLevel(log_level)
    return vosk.Model(str(MODEL))


def load_command_backend():
    engine=os.getenv("EDITH_ASR_ENGINE","whisper").lower().strip()
    wake_engine=os.getenv("EDITH_WAKE_ENGINE","trained").lower().strip()
    if engine=="whisper":
        from accuracy_asr import load_whisper,WhisperCommand,NAME
        model=load_whisper()
        return NAME,lambda:WhisperCommand(model),load_models() if wake_engine=="vosk" else None,True
    if engine=="vosk":
        model=load_models()
        return "Vosk (lightweight compatibility)",lambda:VoskCommand(model),model,False
    raise ValueError("EDITH_ASR_ENGINE must be whisper or vosk")

def recognizer(model):
    import vosk
    return vosk.KaldiRecognizer(model,RATE)


def recognize_pcm(model,pcm):
    r=recognizer(model)
    for offset in range(0,len(pcm),8000):
        r.AcceptWaveform(pcm[offset:offset+8000])
    return json.loads(r.FinalResult())


def input_device():
    value=os.environ.get("TASK_INPUT_DEVICE","").strip()
    return int(value) if value.isdecimal() else value or None


def diagnose():
    import sounddevice as sd
    from app import init
    init()
    print("EDITH streaming test. Stop the app listener first. No tasks are saved.")
    print("Input device:",sd.query_devices(input_device(),"input")["name"])
    asr_name,factory,legacy,accurate=load_command_backend()
    wake,warning=make_wake(legacy)
    print("Wake engine:",wake.name,"| Speech engine:",asr_name)
    if warning:print(warning)
    detector,_=make_detector()
    gate=WakeSession()
    def on_wake(hit,delay):
        gate.activate()
        print("WAKE DETECTED:",hit.keyword,"| estimated detection lag:",delay,"ms",flush=True)
    def on_command(text):
        outcome=gate.process(text,allow_wake=False,transform=correct_speech)
        print("Command:",text,"|",outcome["kind"],flush=True)
        if outcome["kind"]=="task":print("Would save:",outcome["task"]["title"],"| due:",outcome["task"]["due"],flush=True)
        return gate.remaining()>0
    def on_result(result):
        if result.get("review_reason"):print("Would require review:",result["review_reason"])
        if result.get("error"):print(result["error"]);return False
        return on_command(result.get("text",""))
    pipeline=FastPipeline(wake,factory,detector,on_wake,on_command,gate.clear,gate.touch,pause_seconds=get_pause_seconds(),on_result=on_result,full_context=accurate)
    input("Press Enter, then say: NEXT, today I need to submit my assignment.")
    with sd.RawInputStream(samplerate=RATE,channels=1,dtype="int16",blocksize=BLOCK,device=input_device()) as stream:
        for _ in range(int(35*RATE/BLOCK)):
            audio,overflow=stream.read(BLOCK)
            if overflow:
                pipeline.reset()
                gate.clear()
                print("Audio overflow: say NEX again.",flush=True)
            else:pipeline.feed(bytes(audio))
    print("Wake audio:",round(pipeline.kws_seconds,2),"s | task ASR:",round(pipeline.asr_seconds,2),"s")
    print("No recognized private background conversation was saved.")


class Listener:
    def __init__(self):
        self.status="off"
        self.stop_event=threading.Event()
        self.thread=None
        self.lock=threading.Lock()
        self.diag_lock=threading.RLock()
        self.gate=WakeSession()
        self.pause_seconds=get_pause_seconds()
        self.reset_diagnostics()
    def reset_diagnostics(self):
        with self.diag_lock:
            self.gate.clear()
            self.diagnostics={"device":None,"peak_dbfs":None,"blocks":0,"dropped_blocks":0,
                              "utterances":0,"wake_hits":0,"ignored":0,"expired":0,"created":0,
                              "duplicates":0,"last":None,"activity":"idle",
                              "vad":None,"audio_seconds":0.0,"decoded_seconds":0.0,
                              "processing_ms":0,"mode":"fast_wake","wake_window":WAKE_WINDOW,
                              "wake_word":"NEX","wake_pronunciation":"NEXT","wake_backend":None,"wake_warning":None,"wake_delay_ms":None,"keyword_seconds":0.0,
                              "wake_score":None,"wake_threshold":None,"draft":"","silence_remaining":None,"asr_backend":None,"reviewed":0,"asr_language":None}
            self.last_audio=None
    def snapshot(self):
        with self.diag_lock:
            d=dict(self.diagnostics)
            d["pause_seconds"]=self.pause_seconds
            d["seconds_since_audio"]=round(time.monotonic()-self.last_audio,1) if self.last_audio is not None else None
            d["wake_remaining"]=round(self.gate.remaining(),1)
            d["armed"]=d["wake_remaining"]>0
            d["decode_percent"]=round(d["decoded_seconds"]*100/d["audio_seconds"],1) if d["audio_seconds"] else 0
            return d
    def start(self):
        with self.lock:
            if self.thread and self.thread.is_alive():return
            self.reset_diagnostics()
            self.stop_event.clear()
            self.status="starting"
            self.thread=threading.Thread(target=self.run,daemon=True)
            self.thread.start()
    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)
        if not self.thread or not self.thread.is_alive():
            self.status="off"
            self.reset_diagnostics()
    def record_decision(self,decision,**fields):
        self.diagnostics["last"]={"decision":decision,"at":dt.datetime.now().astimezone().isoformat(timespec="seconds"),**fields}
    def expire(self):
        with self.diag_lock:
            if self.gate.expire():
                self.diagnostics["expired"]+=1
                self.record_decision("Command window expired. Say NEX again.")
    def accept_wake(self,hit,delay):
        with self.diag_lock:
            self.gate.activate()
            self.diagnostics["wake_hits"]+=1
            self.diagnostics["wake_delay_ms"]=delay
            self.record_decision("Wake word detected. Speak your task.",keyword=hit.keyword)
        print("[EDITH] Wake detected: "+hit.keyword,flush=True)
    def command_progress(self):
        with self.diag_lock:
            self.gate.touch()
    def command_expired(self):
        with self.diag_lock:
            self.gate.clear()
            self.diagnostics["expired"]+=1
            self.record_decision("Command timed out; no partial task saved. Say NEX again.")
    def accept_command(self,text):
        self.process_result({"text":text},acoustic=True)
        with self.diag_lock:return self.gate.remaining()>0 and not self.stop_event.is_set()
    def accept_result(self,result):
        if self.stop_event.is_set():return False
        with self.diag_lock:
            self.diagnostics["asr_language"]=result.get("language")
            if result.get("error") or not result.get("text"):
                self.gate.clear()
                self.record_decision("Speech not recognized. Say NEX and try again.",detail=result.get("error"))
                return False
        self.process_result(result,acoustic=True)
        with self.diag_lock:return self.gate.remaining()>0 and not self.stop_event.is_set()
    def process_result(self,result,at=None,acoustic=False):
        if self.stop_event.is_set():return
        text=str(result.get("text") or "").strip()
        with self.diag_lock:
            outcome=self.gate.process(text,at,allow_wake=not acoustic,transform=correct_speech)
            kind=outcome["kind"]
            if outcome.get("expired"):
                self.diagnostics["expired"]+=1
                self.record_decision("Command window expired. Say NEX again.")
            if kind=="empty":return
            self.diagnostics["utterances"]+=1
            if outcome.get("woke"):self.diagnostics["wake_hits"]+=1
            if kind=="ignored":
                self.diagnostics["ignored"]+=1
                # Do not retain or display background conversation.
                return
            if kind=="armed":
                self.record_decision("Wake word detected. Speak your task.")
                return
            if kind=="incomplete":
                if result.get("review_reason"):
                    self.gate.clear()
                    try:
                        stage_voice_review({},text,result["review_reason"])
                        self.diagnostics["reviewed"]+=1
                        self.record_decision("Uncertain speech sent to review; no task created.",command=text)
                    except Exception:self.record_decision("Could not save review; repeat the command.")
                else:self.record_decision("Listening for the rest of your task")
                return
            if kind in ("cancel","stop") and result.get("review_reason"):
                self.record_decision("Uncertain control command ignored.")
                return
            if kind=="cancel":
                self.record_decision("Command cancelled")
                return
            if kind=="stop":
                self.record_decision("Listening paused by voice command")
                self.stop_event.set()
                return
        if kind=="task" and not self.stop_event.is_set():
            task=outcome["task"]
            if result.get("engine")=="whisper" and not result.get("review_reason"):
                normalized=normalize_language(outcome["command"])
                if NEG.search(normalized):
                    result["review_reason"]="Command may be negative or uncertain"
                elif not task["due"] and re.search(r"\b(?:by|before|until|due on|no later than)\s+|तक",normalized,re.I):
                    result["review_reason"]="Possible deadline could not be resolved"
            try:
                if result.get("review_reason"):
                    stage_voice_review(task,outcome.get("raw_command",text),result["review_reason"])
                    with self.diag_lock:
                        self.diagnostics["reviewed"]+=1
                        self.record_decision("Uncertain transcription sent to review; no task created.",title=task["title"],due=task["due"],command=outcome["command"],raw_command=outcome.get("raw_command"),detail=result["review_reason"])
                    return
                saved=create_task(**task,deduplicate=True)
                with self.diag_lock:
                    if saved.get("duplicate"):
                        self.diagnostics["duplicates"]+=1
                        self.record_decision("Duplicate task ignored",title=task["title"],due=task["due"],command=outcome["command"],raw_command=outcome.get("raw_command"))
                    else:
                        self.diagnostics["created"]+=1
                        self.record_decision("Task saved automatically",title=task["title"],due=task["due"],command=outcome["command"],raw_command=outcome.get("raw_command"))
                print("[EDITH] Task saved" if not saved.get("duplicate") else "[EDITH] Duplicate task ignored",flush=True)
            except Exception:
                with self.diag_lock:
                    self.record_decision("Task recognized but saving failed. Say NEX and try again.")
    def run(self):
        executor=None
        try:
            import sounddevice as sd
            asr_name,factory,legacy,accurate=load_command_backend()
            detector,vad_name=make_detector()
            wake,warning=make_wake(legacy)
            executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="EDITH-ASR") if accurate else None
            pipeline=FastPipeline(wake,factory,detector,self.accept_wake,self.accept_command,self.command_expired,self.command_progress,
                                  pause_seconds=self.pause_seconds,submit_finish=executor.submit if executor else None,
                                  on_result=self.accept_result if accurate else None,full_context=accurate)
            q=queue.Queue(maxsize=32)
            seq=0
            def callback(indata,frames,timing,status):
                nonlocal seq
                seq+=1
                try:q.put_nowait((seq,bytes(indata),bool(status)))
                except queue.Full:
                    with self.diag_lock:self.diagnostics["dropped_blocks"]+=1
            device=input_device()
            with self.diag_lock:
                self.diagnostics.update(device=sd.query_devices(device,"input")["name"],vad=vad_name,wake_backend=wake.name,wake_warning=warning,
                                        wake_threshold=getattr(wake,"threshold",None),asr_backend=asr_name)
            print("[EDITH] Wake word NEX (say NEXT) | engine:",wake.name,"| ASR:",asr_name,flush=True)
            if warning:print("[EDITH]",warning,flush=True)
            with sd.RawInputStream(samplerate=RATE,blocksize=BLOCK,dtype="int16",channels=1,device=device,callback=callback):
                self.status="listening"
                max_peak=-90.3
                latest_update=time.monotonic()
                expected=1
                while not self.stop_event.is_set():
                    try:number,chunk,stream_error=q.get(timeout=.3)
                    except queue.Empty:continue
                    if number!=expected or stream_error:
                        if pipeline.processing:
                            # Command is already captured: a later mic gap must
                            # not discard its worker result.
                            with self.diag_lock:self.diagnostics["dropped_blocks"]+=1
                            expected=number+1
                            continue
                        pipeline.reset()
                        with self.diag_lock:
                            self.gate.clear()
                            self.diagnostics.update(draft="",silence_remaining=None,activity="waiting")
                            self.diagnostics["dropped_blocks"]+=int(stream_error)
                            self.record_decision("Audio gap. Say NEX again.")
                        expected=number+1
                        continue
                    expected=number+1
                    max_peak=max(max_peak,peak_level(chunk))
                    if not pipeline.armed and pipeline.pause_seconds!=self.pause_seconds:
                        pipeline.configure_pause(self.pause_seconds)
                    pipeline.feed(chunk)
                    now=time.monotonic()
                    with self.diag_lock:
                        self.last_audio=now
                        self.diagnostics["blocks"]+=1
                        self.diagnostics["audio_seconds"]+=len(chunk)/(RATE*2)
                        self.diagnostics.update(activity=pipeline.activity,decoded_seconds=pipeline.asr_seconds,
                            keyword_seconds=pipeline.kws_seconds,ignored=pipeline.ignored,processing_ms=pipeline.last_finalize_ms,
                            wake_score=pipeline.wake_score,draft=pipeline.draft,silence_remaining=pipeline.remaining_silence)
                        if now-latest_update>=.25:
                            self.diagnostics["peak_dbfs"]=max_peak
                            max_peak=-90.3
                            latest_update=now
            self.status="off"
            self.reset_diagnostics()
        except Exception as e:
            with self.diag_lock:self.gate.clear()
            self.status="error: "+str(e)
            print("[EDITH] Listener failed:",e,flush=True)
        finally:
            if executor is not None:executor.shutdown(wait=False,cancel_futures=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["enroll","calibrate","diagnose","devices"])
    args=parser.parse_args()
    if args.command in ("enroll","calibrate"):
        print("NEX training is bundled in models/nex-personal.npz. Run check-nex.bat to verify, or start-edith.bat to use it.")
    elif args.command=="diagnose":
        from check_nex import main as check_live
        check_live()
    else:
        import sounddevice as sd
        print(sd.query_devices())
