import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import Future
from unittest.mock import patch
import numpy as np
import app
from voice import Listener
from accuracy_asr import WhisperCommand,quality_reason,load_whisper,REQUIRED,model_available
from fast_voice import FastPipeline,COMMAND_END
from test_fast_voice import FakeWake, FakeCommand, frame, labels
from audio import AdaptiveWakeDetector,FRAME_BYTES

def recog(text="submit my assignment tomorrow",conf=.92):
    return {"engine":"whisper","text":text,"result":[{"word":w,"start":.35+i*.2,"end":.51+i*.2,"conf":conf} for i,w in enumerate(text.split())],
            "segments":[{"avg_logprob":-.2,"no_speech_prob":.01}],"language":"en"}

class MockWhisper:
    def __init__(self):self.calls=[]
    def transcribe(self,x,**kwargs):
        self.calls.append((x.copy(),kwargs))
        seg=SimpleNamespace(text=" Submit my assignment tomorrow.",start=.1,end=1.,avg_logprob=-.2,no_speech_prob=.01,
                            words=[SimpleNamespace(word=" "+w,start=.1+i*.2,end=.25+i*.2,probability=.96) for i,w in enumerate("Submit my assignment tomorrow.".split())])
        return iter([seg]),SimpleNamespace(language="en")

class AccuracyEngineTests(unittest.TestCase):
    def test_command_decode_once_and_tail_crop(self):
        model=MockWhisper();cmd=WhisperCommand(model)
        raw=np.full(32000,500,dtype="<i2").tobytes()
        cmd.feed(raw[:1000]);cmd.feed(raw[1000:]);self.assertEqual(model.calls,[])
        cmd.set_tail_silence(1.0)
        result=cmd.finish()
        self.assertEqual(len(model.calls),1)
        self.assertEqual(result["text"],"Submit my assignment tomorrow.")
        self.assertEqual(result["language"],"en")
        x,kw=model.calls[0]
        self.assertEqual(len(x),32000-int(.55*16000))
        self.assertEqual(kw["task"],"transcribe")
        self.assertTrue(kw["word_timestamps"])
        self.assertEqual(len(cmd.audio),0)
        self.assertIsNone(quality_reason(result))
    def test_silent_audio_no_decode(self):
        model=MockWhisper();cmd=WhisperCommand(model);cmd.feed(bytes(32000))
        self.assertEqual(cmd.finish()["text"],"")
        self.assertEqual(model.calls,[])
    def test_local_only_model_and_settings(self):
        import sys
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for f in REQUIRED:(root/f).write_bytes(b"test")
            self.assertTrue(model_available(root))
            class Mock:
                def __init__(self,*a,**kw):self.args=a;self.kw=kw
            with patch.dict(sys.modules,{"faster_whisper":SimpleNamespace(WhisperModel=Mock)}):
                w=load_whisper(root)
                self.assertEqual(w.kw["device"],"cpu")
                self.assertEqual(w.kw["compute_type"],"int8")
                self.assertTrue(w.kw["local_files_only"])
    def test_unreliable_words_reviewed(self):
        r=recog(conf=.4)
        self.assertIsNotNone(quality_reason(r))
        r=recog()
        r["result"][-1]["conf"]=.55
        self.assertEqual(quality_reason(r),"Deadline word may be misrecognized")
    def test_adaptive_noise_gate_recovers(self):
        rng=np.random.default_rng(2);gate=AdaptiveWakeDetector()
        noise=[gate(rng.normal(0,60,320).astype("<i2").tobytes()) for _ in range(100)]
        self.assertLess(sum(noise[-40:]),3)
        self.assertTrue(gate(np.full(320,700,dtype="<i2").tobytes()))

class AsyncCaptureTests(unittest.TestCase):
    def setup(self):
        self.f=Future();self.results=[];self.jobs=[]
        class Command(FakeCommand):
            async_capable=True
            def set_tail_silence(self,seconds):self.silence=seconds
            def finish(self):return recog()
        def submit(fn):self.jobs.append(fn);return self.f
        def result(r):self.results.append(r);return False
        self.pipe=FastPipeline(FakeWake(),Command,lambda pcm:bool(labels(pcm)[0]),lambda *_:None,
                               lambda _:False,submit_finish=submit,on_result=result,full_context=True)
    def feed(self,n,count):self.pipe.feed(frame(n)*count)
    def start(self):
        self.feed(0,20);self.feed(1,22);self.feed(6,22);self.feed(8,22);self.feed(0,COMMAND_END)
    def test_worker_does_not_block_audio_loop(self):
        self.setup();self.start()
        self.assertTrue(self.pipe.processing)
        self.assertEqual(len(self.jobs),1)
        frames=self.pipe.frames
        self.feed(0,250)
        self.assertEqual(self.pipe.frames,frames+250)
        self.assertEqual(self.results,[])
        self.f.set_result(self.jobs[0]())
        self.feed(0,1)
        self.assertEqual(len(self.results),1)
        self.assertFalse(self.pipe.processing)
        self.assertFalse(self.pipe.armed)
        self.feed(0,100)
        self.assertEqual(len(self.results),1)
    def test_reset_cancels_pending_result(self):
        self.setup();self.start();self.pipe.reset()
        self.assertTrue(self.f.cancelled())
        self.feed(0,100)
        self.assertEqual(self.results,[])
    def test_worker_error_no_task(self):
        self.setup();self.start()
        self.f.set_exception(RuntimeError("decode failed"))
        self.feed(0,1)
        self.assertIn("decode failed",self.results[0]["error"])
        self.assertFalse(self.pipe.armed)

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.old=app.DATA
        app.DATA=Path(self.temp.name);app.init();self.listener=Listener()
    def tearDown(self):
        app.DATA=self.old;self.temp.cleanup()
    def test_uncertain_task_is_not_saved_until_approved(self):
        self.listener.gate.activate()
        self.listener.accept_result(dict(recog(),review_reason="Low word confidence"))
        with app.connect() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],0)
            review=dict(c.execute("SELECT * FROM voice_reviews").fetchone())
        t=app.create_task("Submit my assignment",review["due"],review["priority"],review_id=review["id"])
        self.assertIn("tomorrow",t["source"])
        with app.connect() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],1)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM voice_reviews").fetchone()[0],0)
        with self.assertRaises(ValueError):app.create_task("repeat",review_id=review["id"])
    def test_confident_task_is_saved_automatically(self):
        self.listener.gate.activate();self.listener.accept_result(dict(recog(),review_reason=None))
        self.assertEqual(self.listener.snapshot()["created"],1)
        self.assertEqual(self.listener.snapshot()["reviewed"],0)
    def test_unresolved_deadline_goes_to_review(self):
        self.listener.gate.activate()
        self.listener.accept_result(dict(recog("submit my assignment by morning"),review_reason=None))
        self.assertEqual(self.listener.snapshot()["created"],0)
        self.assertEqual(self.listener.snapshot()["reviewed"],1)
    def test_low_confidence_control_not_executed(self):
        self.listener.gate.activate()
        self.listener.accept_result(dict(recog("pause listening"),review_reason="Uncertain"))
        self.assertFalse(self.listener.stop_event.is_set())

if __name__=="__main__":unittest.main()
