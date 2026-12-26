"""Streaming wake/command state machine. No microphone or native dependency here."""
from collections import deque
import json
import math
import os
import re
from audio import FRAME_BYTES, FRAME_MS, RATE, EnergyDetector, AdaptiveWakeDetector
from wake import WAKE, normalize, needs_continuation, WAKE_WINDOW
from wake_config import WAKE_LABEL, TEXT_ALIASES

STEP=FRAME_MS/1000
PRE=12                    # 240 ms before wake-stream onset
RING=100                  # at most 2 s PCM in RAM
WAKE_TAIL=45              # 900 ms tail permits acoustic keyword lookahead
COMMAND_END=125           # 2.5 s continuous non-speech; normal thinking pauses allowed
INCOMPLETE_END=225        # 4.5 s for likely unfinished phrases
MAX_COMMAND=120           # hard safety cap; discard unfinished command, never save partial
PROGRESS_INTERVAL=50      # renew wall-clock gate once per second of active speech
PREVIEW_INTERVAL=15       # refresh draft only ~3 times/sec during command
WAKE_WORDS=TEXT_ALIASES

class CommandLeveler:
    """Lightweight bounded gain for quiet task audio; never changes KWS/VAD.

    Do not amplify digital silence or boost beyond 3x. Smooth gain between
    blocks and limit peaks. Set EDITH_COMMAND_LEVELING=0 to bypass.
    """
    def __init__(self,enabled=True):
        import numpy as np
        self.np=np
        self.enabled=enabled
        self.gain=1.0
    def feed(self,pcm):
        if not self.enabled or not pcm:return pcm
        np=self.np
        x=np.frombuffer(pcm,dtype="<i2").astype(np.float32)
        peak=float(np.max(np.abs(x)))
        rms=float(np.sqrt(np.mean(x*x)))
        if rms>=65:  # about -54 dBFS: ignore near-silent blocks
            target=min(3.,max(1.,1600./max(rms,1.)))
            self.gain=.75*self.gain+.25*target
        # Limit positive gain when the input is already loud.
        gain=min(self.gain,31000./max(1.,peak))
        if gain<=1.:return pcm
        return np.clip(x*gain,-32768,32767).astype("<i2").tobytes()

class VoskCommand:
    """Continuous ASR; only finalization is performed after the user stops."""
    def __init__(self,model):
        import vosk
        self.r=vosk.KaldiRecognizer(model,RATE)
        self.r.SetWords(True)
        self.results=[]
        self.leveler=CommandLeveler(os.getenv("EDITH_COMMAND_LEVELING","1")!="0")
    def feed(self,pcm):
        if self.r.AcceptWaveform(self.leveler.feed(pcm)):
            self.results.append(json.loads(self.r.Result()))
    def preview(self):
        # Vosk can internally finalize multiple phrases. Keep them all and
        # append the current partial result without ending the decoder.
        partial=json.loads(self.r.PartialResult()).get("partial","")
        return " ".join([*(r.get("text","") for r in self.results),partial]).strip()
    def finish(self):
        self.results.append(json.loads(self.r.FinalResult()))
        words=[w for r in self.results for w in r.get("result",[])]
        return {"text":" ".join(r.get("text","") for r in self.results).strip(),"result":words}

def after_wake(result,cutoff,precise=False):
    """Remove buffered wake audio without depending on its correct transcription.
    cutoff is keyword-end time relative to command recognizer start."""
    words=result.get("result") or []
    text=normalize(result.get("text"))
    if cutoff is None:return text
    if words:
        # If ASR understood the wake word, its own alignment is best. Only
        # consider a keyword at the expected acoustic position, not later.
        for i,w in enumerate(words):
            for length in (1,2):
                group=words[i:i+length]
                if len(group)!=length:continue
                token=" ".join(str(x.get("word","")).lower().strip(" ,.!?;:।") for x in group)
                end=float(group[-1].get("end",0))
                start=float(group[0].get("start",0))
                aligned=(start<cutoff and abs(end-cutoff)<=(.32 if result.get("engine")=="whisper" else .18)) if precise else abs(end-cutoff)<=.65
                if token in WAKE_WORDS|{"नेक्स्ट","नेक्स","नेक्सट"} and aligned:
                    return " ".join(str(x["word"]) for x in words[i+length:])
            if float(w.get("start",0))>=cutoff+(.04 if precise else .65):
                break # a later segment must never be mistaken for the wake
        # Acoustic wake was valid even if Vosk misheard its spelling. Do
        # not save buffered words before the keyword as a task.
        for i,w in enumerate(words):
            if (float(w.get("start",0))>=max(0,cutoff-.04)
                    or (precise and float(w.get("end",0))>=cutoff+.18)):
                # Only strip a PREFIX: later Vosk segments must survive
                # even if their word time offsets restart.
                return " ".join(str(x["word"]) for x in words[i:])
        return ""
    # Native Vosk normally returns timings. In their absence accept a clear
    # textual wake prefix; don't turn a questionable wake-only clip into a task.
    m=WAKE.match(text)
    return text[m.end():] if m else ""

class FastPipeline:
    def __init__(self,wake,command_factory,detector,on_wake,on_command,on_expire=None,on_progress=None,pause_seconds=2.5,submit_finish=None,on_result=None,full_context=False):
        self.wake=wake
        self.command_factory=command_factory
        self.detector=detector
        # Exact tested onset gate for the personal model, while preserving
        # WebRTC command endpoint detection. No double ASR or KWS.
        self.wake_detector=(AdaptiveWakeDetector() if getattr(wake,"robust",False) else EnergyDetector()) if getattr(wake,"personal_trained",False) else detector
        self.wake_tail=22 if getattr(wake,"robust",False) else WAKE_TAIL
        self.on_wake=on_wake
        self.on_command=on_command
        self.on_expire=on_expire or (lambda:None)
        self.on_progress=on_progress or (lambda:None)
        self.submit_finish=submit_finish
        self.full_context=full_context
        self.on_result=on_result
        self.future=None
        self.configure_pause(pause_seconds)
        self.frames=0
        self.kws_seconds=0.
        self.asr_seconds=0.
        self.last_finalize_ms=0
        self.wake_delay_ms=None
        self.wake_score=None
        self.ignored=0
        self.reset()
    def configure_pause(self,seconds):
        self.pause_seconds=max(2.5,min(6.,float(seconds)))
        self.base_end=round(self.pause_seconds/STEP)
        self.long_end=round((self.pause_seconds+2.)/STEP)
    def reset(self):
        if self.future is not None:self.future.cancel()
        self.future=None
        self.wake.reset()
        self.ring=deque(maxlen=RING)
        self.wake_active=False
        self.wake_blocked=False
        self.wake_silence=0
        self.command=None
        self.cutoff=None
        self.armed_until=None
        self.hard_until=None
        self.last_progress=0
        self.draft=""
        self.end_frames=self.base_end
        self.cmd_silence=0
        self.residual=b""
        self.pending_pcm=[]
    @property
    def armed(self):return self.armed_until is not None
    @property
    def processing(self):return self.future is not None
    @property
    def activity(self):
        if self.processing:return "transcribing command"
        return ("capturing command" if self.cmd_silence<20 else "waiting for sentence end") if self.command is not None else "awaiting command" if self.armed else "checking keyword" if self.wake_active else "waiting"
    @property
    def remaining_silence(self):
        return max(0,(self.end_frames-self.cmd_silence)*STEP) if self.command is not None else None
    def _renew(self,force=False):
        if not self.armed:return
        self.armed_until=self.frames+int(WAKE_WINDOW/STEP)
        if force or self.frames-self.last_progress>=PROGRESS_INTERVAL:
            self.last_progress=self.frames
            self.on_progress()
    def _preview(self):
        if self.command is None:return
        preview=getattr(self.command,"preview",None)
        if preview:
            full=normalize(preview())
            self.draft=full[:4000]
            self.end_frames=self.long_end if needs_continuation(full) else self.base_end
    def _feed_asr(self,pcm):
        self.command.feed(pcm)
        self.asr_seconds+=len(pcm)/(RATE*2)
    def _feed_wake(self,pcm):
        self.kws_seconds+=len(pcm)/(RATE*2)
        hit=self.wake.feed(pcm)
        score=getattr(self.wake,"best_score" if getattr(self.wake,"personal_trained",False) else "best_pair_score",float("inf"))
        if math.isfinite(score):self.wake_score=round(score,4)
        return hit
    def _disarm(self):
        self.wake.reset()
        self.wake_active=False
        self.wake_blocked=False
        self.ring.clear()
        self.armed_until=None
        self.hard_until=None
        self.draft=""
        self.command=None
        self.pending_pcm=[]
        self.cutoff=None
    def _start_command(self,history,cutoff,precise=False):
        self.command=self.command_factory()
        self.cutoff=cutoff
        self.precise=precise
        self.cmd_silence=0
        self.end_frames=self.base_end
        self.draft=""
        self.pending_pcm=[]
        self.guard_command=bool(getattr(self.wake,"personal_trained",False) and cutoff is not None)
        self.command_energy=(AdaptiveWakeDetector(warmup=0) if getattr(self.wake,"robust",False) else EnergyDetector()) if getattr(self.wake,"personal_trained",False) else None
        if getattr(self.wake,"robust",False) and self.command_energy is not None:
            self.command_energy.history.extend(self.wake_detector.history)
            self.command_energy.floor=self.wake_detector.floor
        self.post_wake_frames=0
        if history:self._feed_asr(b"".join(f for _,f,_ in history))
        # Trailing buffered speech/silence. Count only speech after cutoff
        # for the initial continuous command; wake alone must not save.
        for i,frame,v in history:
            if cutoff is not None and (i-history[0][0])*STEP<cutoff:continue
            if self.command_energy is not None and self.command_energy(frame):
                self.post_wake_frames+=1
            if v:self.cmd_silence=0
            else:self.cmd_silence+=1
    def _activate(self,hit):
        # Timestamp from KWS stream, not the wall-clock detection time.
        # On grammar fallback an unknown end is estimated conservatively.
        absolute_end=(self.wake_origin*STEP+hit.end) if hit.end is not None else (self.frames*STEP-0.18)
        absolute_end=min(self.frames*STEP,max(0.,absolute_end))
        # "Next" is common English. Accept only a NEX hit near the
        # start of a speech segment, not an occurrence in ongoing talk.
        # Native token timestamps are approximate, so allow a short margin.
        late=(self.wake_origin*STEP+hit.start-self.voice_origin*STEP>.70
              if hit.start is not None else (self.frames-self.voice_origin)*STEP>1.40)
        if hit.keyword!=WAKE_LABEL or late:
            self.wake.reset()
            self.wake_active=False
            self.wake_blocked=True
            self.wake_silence=0
            self.ring.clear()
            self.ignored+=1
            return
        self.wake_delay_ms=max(0,round((self.frames*STEP-absolute_end)*1000)) if hit.end is not None else None
        self.armed_until=self.frames+int(WAKE_WINDOW/STEP)
        self.hard_until=self.frames+int(MAX_COMMAND/STEP)
        self.last_progress=self.frames
        self.on_wake(hit,self.wake_delay_ms)
        # Include keyword for a robust recognized-word boundary plus samples
        # already spoken while the keyword engine finished its lookahead.
        precise=getattr(hit,"precise",False)
        pre=.85 if precise and self.full_context else .30 if precise else 1.15
        history=[item for item in self.ring if item[0]*STEP>=absolute_end-pre]
        if not history:history=list(self.ring)
        cutoff=max(0,absolute_end-history[0][0]*STEP) if history else 0
        self._start_command(history,cutoff,precise)
        self.wake_active=False
        self.ring.clear()
    def _complete(self,result,started,cutoff,precise):
        import time
        text=normalize(after_wake(result,cutoff,precise))
        if result.get("engine")=="whisper":
            # Evaluate command words after wake, rather than the wake name.
            from accuracy_asr import quality_reason
            checked=dict(result)
            if cutoff is not None:
                checked["result"]=[w for w in result.get("result",[]) if float(w.get("end",0))>cutoff+.03]
            result=dict(result,text=text,review_reason=quality_reason(checked) if text else None)
        else:result=dict(result,text=text)
        if self.on_result and (text or result.get("error") or result.get("engine")=="whisper"):
            keep=self.on_result(result)
        else:keep=self.on_command(text) if text else True
        self.last_finalize_ms=round((time.perf_counter()-started)*1000)
        self.draft=""
        self.command=None
        self.cutoff=None
        self.ring.clear()
        if not keep:self._disarm()
        elif text:self._renew(force=True)
    def _finish(self):
        import time
        started=time.perf_counter()
        if self.pending_pcm:self._feed_asr(b"".join(self.pending_pcm));self.pending_pcm=[]
        cmd=self.command
        if getattr(cmd,"async_capable",False):
            # Never run a heavyweight recognizer for a wake-only recording.
            if self.guard_command and self.post_wake_frames<5:
                self.command=None;self.cutoff=None;self.ring.clear();self.draft=""
                return
            cmd.set_tail_silence(self.cmd_silence*STEP)
            if self.submit_finish is not None:
                self.future=self.submit_finish(cmd.finish)
                self.finish_context=(started,self.cutoff,self.precise)
                self.command=None;self.draft=""
                return
        result=cmd.finish()
        if self.guard_command and self.post_wake_frames<5:
            result={"text":"","result":[]}
        self._complete(result,started,self.cutoff,self.precise)
    def _poll_finish(self):
        if not self.future.done():
            self._renew()
            return
        future=self.future;self.future=None
        started,cutoff,precise=self.finish_context
        try:result=future.result()
        except Exception as exc:result={"text":"","result":[],"error":"Offline speech recognition failed: "+str(exc),"engine":"whisper"}
        self._renew(force=True)
        self._complete(result,started,cutoff,precise)
    def feed(self,chunk):
        chunk=self.residual+chunk
        end=len(chunk)-len(chunk)%FRAME_BYTES
        self.residual=chunk[end:]
        for pos in range(0,end,FRAME_BYTES):
            self._frame(chunk[pos:pos+FRAME_BYTES])
    def _frame(self,pcm):
        self.frames+=1
        if self.processing:
            self._poll_finish()
            return  # drain microphone without interpreting speech during final decoding
        voiced=bool((self.detector if self.armed else self.wake_detector)(pcm))
        idx=self.frames-1
        if self.armed and self.frames>=self.hard_until:
            self._disarm()
            self.on_expire()
            return
        # Idle deadline is only for waiting for a command or genuine inactivity.
        # A voiced frame renews it BEFORE it can cut off an ongoing sentence.
        if self.armed and self.frames>=self.armed_until and not voiced:
            self._disarm()
            self.on_expire()
            return
        if self.armed:
            if self.command is None:
                if getattr(self.wake,"personal_trained",False):
                    voiced=voiced or self.wake_detector(pcm)
                self.ring.append((idx,pcm,voiced))
                if voiced:
                    self._renew(force=True)
                    self._start_command(list(self.ring)[-PRE:],None)
                return
            if self.command_energy is not None and self.command_energy(pcm):
                self.post_wake_frames+=1
                # Supplement WebRTC for quiet speech; keep
                # silence detection from treating low-volume words as a pause.
                voiced=True
            self.pending_pcm.append(pcm)
            if len(self.pending_pcm)>=2:
                self._feed_asr(b"".join(self.pending_pcm));self.pending_pcm=[]
            if voiced:
                self.cmd_silence=0
                self._renew()
            else:self.cmd_silence+=1
            if self.frames%PREVIEW_INTERVAL==0 or self.cmd_silence==self.base_end:
                self._preview()
            if self.cmd_silence>=self.end_frames:
                # A wake-only segment has no post-wake command. Final text
                # stripping decides; keep the command window for a later task.
                self._finish()
            return
        if self.wake_blocked:
            self.wake_silence=0 if voiced else self.wake_silence+1
            if self.wake_silence>=self.wake_tail:
                self.wake_blocked=False
                self.ring.clear()
            return
        self.ring.append((idx,pcm,voiced))
        if not self.wake_active:
            if not voiced:return
            self.wake_active=True
            self.voice_origin=idx
            self.wake_silence=0
            history=list(self.ring)[-PRE:]
            self.wake_origin=history[0][0]
            self.wake.reset()
            hit=self._feed_wake(b"".join(f for _,f,_ in history))
        else:
            hit=self._feed_wake(pcm)
            self.wake_silence=0 if voiced else self.wake_silence+1
        if hit:
            self._activate(hit)
        elif getattr(self.wake,"personal_trained",False) and self.wake.closed:
            self.ignored+=1
            self.wake_active=False
            self.wake_blocked=True
            self.ring.clear()
        elif self.wake_silence>=self.wake_tail:
            self.ignored+=1
            self.wake_active=False
            self.wake.reset()
            self.ring.clear()
