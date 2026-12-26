"""Local command-only Whisper (CTranslate2) recognition.

No network calls during listening; the setup script installs public model
files explicitly. Audio is retained only in a bounded in-memory command.
"""
from pathlib import Path
import math
import os
import re
import numpy as np
from audio import RATE
from fast_voice import MAX_COMMAND

MODEL=Path(__file__).resolve().parent/"models"/"whisper-base"
REQUIRED=("model.bin","config.json","tokenizer.json","vocabulary.txt")
NAME="Whisper base multilingual · CPU INT8"

def model_available(path=MODEL):
    path=Path(path)
    return all((path/file).is_file() and (path/file).stat().st_size>0 for file in REQUIRED)

def load_whisper(path=MODEL):
    if not model_available(path):
        raise RuntimeError("Accuracy model missing. Stop EDITH and run setup-accuracy.bat once.")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("Accuracy dependencies missing. Run setup-accuracy.bat once.") from exc
    threads=max(1,min(4,int(os.environ.get("EDITH_ASR_THREADS","4")),os.cpu_count() or 1))
    return WhisperModel(str(path),device="cpu",compute_type="int8",cpu_threads=threads,num_workers=1,local_files_only=True)

def quality_reason(result):
    """Heuristic only: confidence is not a calibrated probability of truth."""
    if result.get("error"):return str(result["error"])
    words=result.get("result") or []
    probs=[float(w["conf"]) for w in words if w.get("conf") is not None]
    if not probs:return "No reliable word confidence available"
    if any(not math.isfinite(x) for x in probs):return "Invalid recognition confidence"
    if sum(probs)/len(probs)<.67:return "Low overall word confidence"
    # Pay special attention to a misrecognized deadline: a single wrong
    # weekday or number can cause a much bigger mistake than a typo.
    deadline=re.compile(r"\b(today|tomorrow|tonight|monday|tuesday|wednesday|thursday|friday|saturday|sunday|one|two|three|four|five|six|seven|eight|nine|ten|kal|aaj|parso)\b|\d|आज|कल|परसों",re.I)
    if any(deadline.search(str(w.get("word",""))) and float(w.get("conf",1))<.64 for w in words):
        return "Deadline word may be misrecognized"
    if min(probs)<.32 or sum(x<.5 for x in probs)>max(1,len(probs)//4):
        return "One or more words may be misrecognized"
    if any(float(s.get("avg_logprob",0)) < -.95 for s in result.get("segments",[])):
        return "Uncertain speech segment"
    if any(float(s.get("no_speech_prob",0))>.65 and float(s.get("avg_logprob",0))<-.45
           for s in result.get("segments",[])):return "Possible background noise"
    return None

class WhisperCommand:
    """Collect one command, then decode once using the offline multilingual model."""
    async_capable=True
    full_wake_context=True
    def __init__(self,model):
        self.model=model
        self.audio=bytearray()
        self.trim_seconds=0.
    def feed(self,pcm):
        if len(self.audio)+len(pcm)>(MAX_COMMAND+2)*RATE*2:
            raise RuntimeError("Command exceeded bounded audio buffer")
        self.audio.extend(pcm)
    def preview(self):
        # No weaker decoder, no repeated Whisper inference while speaking.
        return ""
    def set_tail_silence(self,seconds):
        self.trim_seconds=max(0.,seconds-.45)
    def finish(self):
        x=np.frombuffer(self.audio,dtype="<i2").astype(np.float32)/32768.
        self.audio.clear()
        trim=int(self.trim_seconds*RATE)
        if trim and trim<len(x):x=x[:-trim]
        # One constant bounded gain preserves relative timing and never clips.
        peak=float(np.max(np.abs(x))) if len(x) else 0.
        if len(x)<RATE//5 or peak<.0007:
            return {"text":"","result":[],"engine":"whisper","segments":[]}
        if peak<.4:x*=min(4.,.4/max(peak,1e-6))
        language=os.getenv("EDITH_ASR_LANGUAGE","auto").strip().lower()
        if language=="auto":language=None
        elif language not in ("en","hi"):raise ValueError("EDITH_ASR_LANGUAGE must be auto, en or hi")
        segments,info=self.model.transcribe(
            x,language=language,task="transcribe",beam_size=3,
            temperature=0.0,condition_on_previous_text=False,
            word_timestamps=True,vad_filter=False,
            no_speech_threshold=.6,log_prob_threshold=-1.,
            compression_ratio_threshold=2.4)
        # faster-whisper decodes lazily: iteration must occur on the worker.
        texts=[];words=[];stats=[]
        for seg in segments:
            texts.append(seg.text.strip())
            stats.append({"start":float(seg.start),"end":float(seg.end),
                          "avg_logprob":float(seg.avg_logprob),"no_speech_prob":float(seg.no_speech_prob)})
            for w in seg.words or []:
                if w.word.strip():
                    words.append({"word":w.word.strip(),"start":float(w.start),"end":float(w.end),"conf":float(w.probability)})
        return {"text":" ".join(texts),"result":words,"segments":stats,"engine":"whisper",
                "language":getattr(info,"language",None)}
