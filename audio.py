"""Bounded audio segmentation. All captured PCM stays in RAM."""
import math
from array import array
from collections import deque

RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2
# Capture 100 ms blocks, classify 20 ms units.
BLOCK = FRAME_SAMPLES * 5
PRE_FRAMES = 12       # 240 ms, retain the start of words
END_FRAMES = 35       # 700 ms of continuous non-speech
MAX_FRAMES = 600      # 12 seconds bounded
MIN_VOICED = 6       # 120 ms, retain short wake words


def peak_level(chunk):
    samples = array("h", chunk)
    peak = max(abs(min(samples)),abs(max(samples))) if samples else 0
    return round(20 * math.log10(max(1,peak)/32768),1)


class EnergyDetector:
    """Conservative fallback if WebRTC VAD is not installed."""
    name = "Energy fallback"
    def __init__(self):
        self.floor = -60.0
    def __call__(self, frame):
        pcm = array("h", frame)
        rms = math.sqrt(sum(x*x for x in pcm)/max(1,len(pcm)))
        db = 20*math.log10(max(1,rms)/32768)
        threshold = max(-58.0,min(-32.0,self.floor+8.0))
        active = db > threshold
        if not active:
            self.floor = self.floor*0.97 + db*0.03
        return active


def make_detector():
    try:
        import webrtcvad
        vad = webrtcvad.Vad(1)
        return (lambda frame: vad.is_speech(frame,RATE)), "WebRTC VAD"
    except ImportError:
        detector = EnergyDetector()
        return detector, detector.name


class Segmenter:
    """One utterance at a time, including pre-roll and a brief pause.

    Separate segments never share speech buffers. An overflow is signaled
    externally and discards the entire incomplete utterance.
    """
    def __init__(self, detector):
        self.detector = detector
        self.reset()
    def reset(self):
        self.pre = deque(maxlen=PRE_FRAMES)
        self.active = []
        self.voiced = 0
        self.silence = 0
        self.residual = b""
        self.recent = deque(maxlen=3)
    @property
    def capturing(self):
        return bool(self.active)
    def _finish(self):
        data = b"".join(self.active) if self.voiced>=MIN_VOICED else None
        self.active = []
        self.voiced = 0
        self.silence = 0
        self.pre.clear()
        self.recent.clear()
        return data
    def feed(self, chunk):
        chunk = self.residual + chunk
        end = len(chunk) - len(chunk)%FRAME_BYTES
        self.residual = chunk[end:]
        clips = []
        for i in range(0,end,FRAME_BYTES):
            frame = chunk[i:i+FRAME_BYTES]
            voiced = bool(self.detector(frame))
            if not self.active:
                self.pre.append((frame,voiced))
                self.recent.append(voiced)
                if sum(self.recent)>=2:
                    self.active = [x[0] for x in self.pre]
                    self.voiced = sum(x[1] for x in self.pre)
                    self.silence = 0
                    self.pre.clear()
                continue
            self.active.append(frame)
            if voiced:
                self.voiced += 1
                self.silence = 0
            else:
                self.silence += 1
            if self.silence>=END_FRAMES or len(self.active)>=MAX_FRAMES:
                clip = self._finish()
                if clip:
                    clips.append(clip)
        return clips
    def flush(self):
        return self._finish() if self.active else None

class AdaptiveWakeDetector:
    """Relative energy onset gate that learns ambient noise even when active.

    Short warm-up uses pre-roll. Percentile updates only 10 times/sec.
    Unlike the older gate, constant fan noise cannot permanently lock it on.
    """
    name="Adaptive noise-floor gate"
    def __init__(self, warmup=6):
        self.history=deque(maxlen=75)
        self.floor=-65.
        self.frames=0
        self.warmup=warmup
    def __call__(self,frame):
        pcm=array("h",frame)
        rms=math.sqrt(sum(x*x for x in pcm)/max(1,len(pcm)))
        db=20*math.log10(max(1,rms)/32768)
        self.history.append(db)
        self.frames+=1
        if self.frames<=self.warmup or self.frames%5==0:
            ordered=sorted(self.history)
            self.floor=ordered[int(.20*(len(ordered)-1))]
        if self.frames<=self.warmup:return False
        threshold=max(-66.,min(-29.,self.floor+7.))
        return db>threshold
