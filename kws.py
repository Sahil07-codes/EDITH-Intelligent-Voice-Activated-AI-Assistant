"""Small local keyword engines. The normal Vosk decoder never checks idle speech."""
from dataclasses import dataclass
from pathlib import Path
import json
import os
import re

from audio import RATE
from wake_config import WAKE_LABEL, SPOKEN_WORD, KEYWORDS_FILE

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"models"/"wake"
STEM="epoch-12-avg-2-chunk-16-left-64.int8.onnx"
MODEL_FILES=("tokens.txt","bpe.model",*(f"{part}-{STEM}" for part in ("encoder","decoder","joiner")))

@dataclass(frozen=True)
class Hit:
    keyword: str
    start: float | None
    end: float | None
    precise: bool = False

def keywords(directory):
    import sentencepiece as spm
    sp=spm.SentencePieceProcessor(model_file=str(directory/"bpe.model"))
    allowed={line.rsplit(maxsplit=1)[0] for line in (directory/"tokens.txt").read_text(encoding="utf-8").splitlines() if line.strip()}
    lines=[]
    for word in (SPOKEN_WORD,):
        pieces=sp.encode_as_pieces(word)
        if not pieces or any(p not in allowed or p=="<unk>" for p in pieces):
            raise RuntimeError("Wake model has incompatible keyword tokens")
        lines.append(" ".join(pieces)+" @"+WAKE_LABEL)
    path=directory/KEYWORDS_FILE
    content="\n".join(lines)+"\n"
    if not path.exists() or path.read_text(encoding="utf-8")!=content:
        path.write_text(content,encoding="utf-8")
    return path

class SherpaWake:
    name="Sherpa Zipformer INT8"
    def __init__(self,directory=MODEL):
        import numpy as np
        import sherpa_onnx
        self.np=np
        directory=Path(directory)
        if not all((directory/f).is_file() for f in MODEL_FILES):
            raise RuntimeError("Run setup-fast-voice.bat to install the wake model")
        threshold=float(os.environ.get("EDITH_WAKE_THRESHOLD","0.25"))
        if not 0.1<=threshold<=0.8:
            raise ValueError("EDITH_WAKE_THRESHOLD must be between 0.1 and 0.8")
        self.engine=sherpa_onnx.KeywordSpotter(
            tokens=str(directory/"tokens.txt"),encoder=str(directory/f"encoder-{STEM}"),
            decoder=str(directory/f"decoder-{STEM}"),joiner=str(directory/f"joiner-{STEM}"),
            num_threads=1,max_active_paths=4,keywords_file=str(keywords(directory)),
            keywords_score=1.4,keywords_threshold=threshold,num_trailing_blanks=1,provider="cpu")
        self.reset()
    def reset(self):
        # New stream keeps timestamps relative to one continuous audio segment.
        self.stream=self.engine.create_stream()
    def feed(self,pcm):
        samples=self.np.frombuffer(pcm,dtype="<i2").astype(self.np.float32)
        samples*=1/32768
        self.stream.accept_waveform(RATE,samples)
        while self.engine.is_ready(self.stream):
            self.engine.decode_stream(self.stream)
            # Fetch native result once. Separate wrapper calls can consume
            # the detection before timestamps are read (sherpa issue #3677).
            native=getattr(self.engine,"keyword_spotter",None)
            if native is not None:
                result=native.get_result(self.stream)
                word=result.keyword.strip().upper()
                timestamps=list(result.timestamps)
            else:
                word=self.engine.get_result(self.stream).strip().upper()
                timestamps=[]
            if word in (WAKE_LABEL,SPOKEN_WORD):
                return Hit(WAKE_LABEL,timestamps[0] if timestamps else None,
                           timestamps[-1] if timestamps else None)
        return None

WAKE_GRAMMAR=["next","[unk]"]
EXACT=re.compile(r"^next(?:\s+\[unk\])*$")
class GrammarWake:
    """Compatibility mode, with restricted vocabulary (not general ASR).
    The dedicated neural engine is preferred for wake accuracy."""
    name="Vosk restricted vocabulary (fallback)"
    def __init__(self,model):
        import vosk
        self.model=model
        self.vosk=vosk
        # A model with a static graph cannot use a restricted grammar.
        self.reset()
    def reset(self):
        self.r=self.vosk.KaldiRecognizer(self.model,RATE,json.dumps(WAKE_GRAMMAR))
        self.r.SetWords(True)
        if hasattr(self.r,"SetPartialWords"):self.r.SetPartialWords(True)
        self.last=""
        self.stable=0
        self.seconds=0.
    def feed(self,pcm):
        self.seconds+=len(pcm)/(RATE*2)
        final=self.r.AcceptWaveform(pcm)
        data=json.loads(self.r.Result() if final else self.r.PartialResult())
        word=data.get("text" if final else "partial","").lower().strip()
        m=EXACT.fullmatch(word)
        if not m:
            self.last=""
            self.stable=0
            return None
        self.stable=self.stable+1 if word==self.last else 1
        self.last=word
        if not final and self.stable<3:return None
        words=data.get("result" if final else "partial_result",[])
        w=next((x for x in words if x.get("word","").lower()=="next"),{})
        return Hit(WAKE_LABEL,w.get("start"),w.get("end"))

def make_wake(model):
    """Prefer the explicitly trained NEX model. Never load a legacy EDITH profile."""
    requested=os.environ.get("EDITH_WAKE_ENGINE","trained").strip().lower()
    if requested not in ("trained","sherpa","vosk"):
        raise ValueError("EDITH_WAKE_ENGINE must be trained, sherpa or vosk")
    if requested=="trained":
        from nex_model import DualNexWake, MODEL as trained_model, ROBUST_MODEL
        if not trained_model.is_file():
            raise RuntimeError("Trained NEX model is missing. Extract the v2.5 ZIP including models/nex-personal.npz.")
        if not ROBUST_MODEL.is_file():
            raise RuntimeError("Noise-adaptive NEX model missing. Extract the complete v2.7 update.")
        return DualNexWake(),None
    if requested=="vosk":
        return GrammarWake(model),"Compatibility wake engine selected; use only if NEX test succeeds."
    try:
        return SherpaWake(),None
    except Exception as e:
        # Dependency/model installation problems are visible; don't run two
        # wake detectors in parallel or silently restore an old profile.
        return GrammarWake(model),"Fast wake model unavailable; repair setup-fast-voice.bat. "+str(e)
