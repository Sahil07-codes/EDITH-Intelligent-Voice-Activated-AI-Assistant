"""Deterministic stream tests using tagged PCM. Not acoustic accuracy tests."""
import struct
import unittest
from fast_voice import FastPipeline, after_wake, STEP, COMMAND_END
from audio import FRAME_BYTES
from kws import Hit
from wake import WakeSession

SILENCE=0
WORDS={1:"next",2:"today",3:"i",4:"have",5:"to",6:"submit",7:"my",8:"assignment",9:"edit",10:"cancel",11:"noise",12:"tomorrow",13:"report"}
def frame(label):return struct.pack("<h",label)*(FRAME_BYTES//2)
def labels(pcm):return [struct.unpack_from("<h",pcm,i)[0] for i in range(0,len(pcm),FRAME_BYTES)]

class FakeWake:
    def __init__(self,delay=12,keyword="NEX"):
        self.delay=delay
        self.keyword=keyword
        self.calls=0
        self.total=0
        self.reset()
    def reset(self):
        self.n=0
        self.first=None
        self.last=None
    def feed(self,pcm):
        self.calls+=1
        for word in labels(pcm):
            self.total+=1
            if word==1:
                if self.first is None:self.first=self.n
                self.last=self.n
            self.n+=1
            if self.last is not None and self.n-self.last>=self.delay:
                return Hit(self.keyword,self.first*STEP,(self.last+1)*STEP)
        return None

class FakeCommand:
    def __init__(self,wrong_wake=False):
        self.samples=[]
        self.wrong_wake=wrong_wake
    def feed(self,pcm):self.samples.extend(labels(pcm))
    def finish(self):
        result=[]
        p=0
        while p<len(self.samples):
            value=self.samples[p]
            end=p+1
            while end<len(self.samples) and self.samples[end]==value:end+=1
            if value:
                word="it" if self.wrong_wake and value==1 else WORDS[value]
                result.append({"word":word,"start":p*STEP,"end":end*STEP})
            p=end
        return {"text":" ".join(w["word"] for w in result),"result":result}

class StreamTests(unittest.TestCase):
    def setup_pipeline(self,delay=12,keyword="NEX",wrong_wake=False):
        self.gate=WakeSession()
        self.wake=FakeWake(delay,keyword)
        self.hits=[]
        self.tasks=[]
        self.events=[]
        self.finished_frames=[]
        self.expired=0
        self.decoder_count=0
        def on_wake(hit,delay):
            self.gate.activate()
            self.hits.append(hit.keyword)
        def on_expire():
            self.expired+=1
            self.gate.clear()
        def command_factory():
            self.decoder_count+=1
            return FakeCommand(wrong_wake)
        def on_command(text):
            self.finished_frames.append(self.p.frames)
            outcome=self.gate.process(text,allow_wake=False)
            self.events.append(outcome["kind"])
            if outcome["kind"]=="task":self.tasks.append(outcome["task"])
            return self.gate.remaining()>0
        self.p=FastPipeline(self.wake,command_factory,lambda pcm:bool(labels(pcm)[0]),on_wake,on_command,on_expire)
    def feed(self,label,n):
        for _ in range(n):self.p.feed(frame(label))
    def command(self):
        for label in (2,3,4,5,6,7,8):self.feed(label,9)
    def test_idle_silence_no_inference(self):
        self.setup_pipeline()
        self.feed(0,3000)
        self.assertEqual(self.wake.calls,0)
        self.assertEqual(self.decoder_count,0)
    def test_background_only_no_asr(self):
        self.setup_pipeline()
        self.feed(11,250);self.feed(0,50)
        self.assertEqual(self.p.asr_seconds,0)
        self.assertEqual(self.decoder_count,0)
        self.assertEqual(self.p.ignored,1)
    def test_wake_detected_during_continuous_speech_and_keeps_command(self):
        self.setup_pipeline()
        self.feed(0,20);self.feed(1,22)
        self.command()
        self.assertEqual(self.hits,["NEX"])
        self.assertEqual(self.tasks,[])
        end=self.p.frames
        self.feed(0,COMMAND_END-1)
        self.assertFalse(self.tasks)
        self.feed(0,1)
        self.assertEqual(self.tasks[0]["title"],"Submit my assignment")
        self.assertEqual(self.finished_frames[0]-end,COMMAND_END)
        self.assertLessEqual(self.p.asr_seconds,self.p.frames*STEP+1e-6)
    def test_separate_wake_then_command(self):
        self.setup_pipeline()
        self.feed(1,25);self.feed(0,60)
        self.assertTrue(self.p.armed)
        self.assertFalse(self.tasks)
        self.command();self.feed(0,COMMAND_END)
        self.assertEqual(self.tasks[0]["title"],"Submit my assignment")
    def test_failsafe_when_asr_mishears_wake(self):
        self.setup_pipeline(wrong_wake=True)
        self.feed(1,25);self.command();self.feed(0,COMMAND_END)
        self.assertEqual(self.tasks[0]["title"],"Submit my assignment")
    def test_wrong_wake_alone_never_creates_task(self):
        self.setup_pipeline(wrong_wake=True)
        self.feed(1,25);self.feed(0,100)
        self.assertFalse(self.tasks)
        self.assertTrue(self.p.armed)
    def test_one_task_per_wake(self):
        self.setup_pipeline()
        self.feed(1,25);self.command();self.feed(0,COMMAND_END)
        self.command();self.feed(0,60)
        self.assertEqual(len(self.tasks),1)
        self.feed(1,25);self.feed(13,20);self.feed(0,COMMAND_END)
        self.assertEqual(len(self.tasks),2)
    def test_long_silence_expires(self):
        self.setup_pipeline()
        self.feed(1,25);self.feed(0,800)
        self.assertEqual(self.expired,1)
        self.command();self.feed(0,60)
        self.assertFalse(self.tasks)
    def test_cancel(self):
        self.setup_pipeline()
        self.feed(1,25);self.feed(10,30);self.feed(0,COMMAND_END)
        self.assertEqual(self.events,["cancel"])
        self.assertFalse(self.p.armed)
        self.assertFalse(self.tasks)
    def test_audio_gap_resets_buffered_command(self):
        self.setup_pipeline()
        self.feed(1,25);self.feed(6,20)
        self.p.reset();self.gate.clear()
        self.feed(8,30);self.feed(0,60)
        self.assertFalse(self.tasks)
    def test_legacy_hit_does_not_activate(self):
        self.setup_pipeline(keyword="EDITH")
        self.feed(1,25);self.command();self.feed(0,COMMAND_END)
        self.assertEqual(self.hits,[])
        self.assertEqual(len(self.tasks),0)
    def test_avoid_next_in_background(self):
        self.setup_pipeline(keyword="NEX")
        self.feed(11,80);self.feed(1,25);self.command();self.feed(0,COMMAND_END)
        self.assertFalse(self.hits)
        self.assertFalse(self.tasks)
    def test_word_alignment_prefers_actual_keyword(self):
        r={"text":"someone next today call","result":[
            {"word":"someone","start":0.,"end":.4},{"word":"next","start":.5,"end":.9},
            {"word":"today","start":.91,"end":1.2},{"word":"call","start":1.3,"end":1.5}]}
        self.assertEqual(after_wake(r,.8),"today call")
    def test_no_timing_fail_safe(self):
        self.assertEqual(after_wake({"text":"unknown"},.3),"")
        self.assertEqual(after_wake({"text":"next pay fees"},.3),"pay fees")
    def test_split_microphone_blocks(self):
        self.setup_pipeline()
        chunk=frame(1)*25+frame(13)*19+frame(0)*COMMAND_END
        for i in range(0,len(chunk),1024):self.p.feed(chunk[i:i+1024])
        self.assertEqual(self.tasks[0]["title"],"Report")

if __name__=="__main__":unittest.main()
