import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import app
from fast_voice import (FastPipeline, STEP, COMMAND_END, INCOMPLETE_END, MAX_COMMAND,
                        CommandLeveler, VoskCommand, after_wake)
from test_fast_voice import FakeWake, FakeCommand, labels, frame
from wake import WakeSession,task_from_command
from speech_learning import apply_rules

class PreviewCommand(FakeCommand):
    def preview(self):return self.finish()["text"]

class AdaptiveCaptureTests(unittest.TestCase):
    def setup_pipeline(self,pause=2.5,preview=True):
        self.gate=WakeSession()
        self.tasks=[];self.expired=0;self.progress=0;self.commands=[]
        self.decoders=0
        ref=dt.datetime(2026,12,26,10,0,tzinfo=app.TZ)
        def wake(hit,delay):self.gate.activate(self.p.frames*STEP)
        def finish(text):
            at=self.p.frames*STEP
            self.commands.append(text)
            outcome=self.gate.process(text,at,ref,False)
            if outcome["kind"]=="task":self.tasks.append(outcome["task"])
            return self.gate.remaining(at)>0
        def expire():self.expired+=1;self.gate.clear()
        def progress():self.progress+=1;self.gate.touch(self.p.frames*STEP)
        def decoder():
            self.decoders+=1
            return PreviewCommand() if preview else FakeCommand()
        self.p=FastPipeline(FakeWake(),decoder,lambda pcm:bool(labels(pcm)[0]),wake,finish,expire,progress,pause)
    def feed(self,label,n):self.p.feed(frame(label)*n)
    def start(self):
        self.feed(0,20);self.feed(1,22)
    def words(self,*items):
        for w in items:self.feed(w,15)
    def test_preserves_deadline_after_thinking_pause(self):
        self.setup_pipeline()
        self.start()
        self.words(2,3,4,5,6,7,8)
        self.feed(0,90) # 1.8 sec, would previously create partial task
        self.assertEqual([],self.tasks)
        self.words(12)
        self.feed(0,COMMAND_END)
        self.assertEqual(len(self.tasks),1)
        self.assertIn("tomorrow",self.tasks[0]["source"])
        self.assertEqual(self.tasks[0]["due"][:10],"2026-12-27")
        self.assertEqual(self.decoders,1)
    def test_unfinished_phrase_waits_longer(self):
        self.setup_pipeline()
        self.start();self.words(2,3,4,5)
        self.feed(0,160) # 3.2 sec: longer than normal endpoint
        self.assertEqual(self.p.end_frames,INCOMPLETE_END)
        self.assertEqual([],self.commands)
        self.words(6,7,8)
        self.feed(0,COMMAND_END)
        self.assertEqual(self.tasks[0]["title"],"Submit my assignment")
        self.assertEqual(self.decoders,1)
    def test_long_command_renewed_in_both_clocks(self):
        self.setup_pipeline()
        self.start();self.words(3,4,5,6,7,8)
        # 35+ seconds of speech with repeated natural gaps.
        for i in range(12):
            self.feed(0,65);self.feed(13,90)
            self.assertEqual([],self.tasks)
            self.assertTrue(self.p.armed)
        self.words(12);self.feed(0,COMMAND_END)
        self.assertEqual(len(self.tasks),1)
        self.assertEqual(self.expired,0)
        self.assertGreater(self.progress,12)
        self.assertTrue(self.tasks[0]["source"].endswith("tomorrow"))
    def test_command_timeout_discards_without_partial_save(self):
        self.setup_pipeline(preview=False)
        self.start();self.words(3,4,5,6,7,8)
        self.feed(13,int(MAX_COMMAND/STEP)+10)
        self.assertEqual(self.expired,1)
        self.assertEqual(self.tasks,[])
        self.assertEqual(self.commands,[])
    def test_selectable_long_pause(self):
        self.setup_pipeline(pause=6)
        self.start();self.words(6,7,8)
        self.feed(0,230) # 4.6 sec
        self.assertFalse(self.tasks)
        self.words(12);self.feed(0,300)
        self.assertTrue(self.tasks[0]["source"].endswith("tomorrow"))
    def test_pause_before_command_is_not_task(self):
        self.setup_pipeline()
        self.start();self.feed(0,280)
        self.assertTrue(self.p.armed)
        self.assertFalse(self.tasks)
        self.words(6,7,8)
        self.feed(0,COMMAND_END)
        self.assertEqual(len(self.tasks),1)
    def test_later_asr_segments_preserved(self):
        result={"text":"next submit tomorrow","result":[
            {"word":"next","start":0,"end":.2},
            {"word":"submit","start":.25,"end":.55},
            {"word":"tomorrow","start":0.0,"end":.17}]}
        self.assertEqual(after_wake(result,.2,True),"submit tomorrow")
    def test_leveler_bounded_and_silence_stays_silence(self):
        leveler=CommandLeveler()
        x=np.full(640,150,dtype="<i2")
        for _ in range(10):out=np.frombuffer(leveler.feed(x.tobytes()),"<i2")
        self.assertGreater(int(out.max()),150)
        self.assertLessEqual(int(out.max()),450)
        loud=np.full(640,30000,dtype="<i2")
        self.assertLessEqual(np.frombuffer(leveler.feed(loud.tobytes()),"<i2").max(),31000)
        self.assertEqual(leveler.feed(bytes(1280)),bytes(1280))
        self.assertEqual(CommandLeveler(False).feed(x.tobytes()),x.tobytes())
    def test_vosk_internal_segments_and_preview(self):
        import sys,json
        class Recognizer:
            def __init__(self,*a):self.i=0
            def SetWords(self,*a):pass
            def AcceptWaveform(self,pcm):self.i+=1;return self.i==1
            def Result(self):return json.dumps({"text":"submit my","result":[{"word":"submit","start":0,"end":.2}]})
            def PartialResult(self):return json.dumps({"partial":"assignment"})
            def FinalResult(self):return json.dumps({"text":"assignment tomorrow","result":[{"word":"assignment","start":.4,"end":.8}]})
        with patch.dict(sys.modules,{"vosk":type("Mock",(),{"KaldiRecognizer":Recognizer})}):
            c=VoskCommand(None);c.feed(bytes(1280))
            self.assertEqual(c.preview(),"submit my assignment")
            self.assertEqual(c.finish()["text"],"submit my assignment tomorrow")

class SpeechLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.old=app.DATA;app.DATA=Path(self.temp.name);app.init()
    def tearDown(self):
        app.DATA=self.old;self.temp.cleanup()
    def test_learn_persistent_and_applies_before_deadline_parse(self):
        app.learn_speech("sign mint","assignment")
        app.learn_speech("to more row","tomorrow")
        app.init() # existing database is migrated without dropping rules
        gate=WakeSession()
        ref=dt.datetime(2026,12,26,10,0,tzinfo=app.TZ)
        r=gate.process("next submit my sign mint to more row",at=1,reference=ref,transform=app.correct_speech)
        self.assertEqual(r["task"]["title"],"Submit my assignment")
        self.assertEqual(r["task"]["due"][:10],"2026-12-27")
        self.assertIn("sign mint",r["task"]["source"])
        self.assertEqual(len(app.speech_corrections()),2)
        app.forget_speech("SIGN MINT")
        self.assertEqual(app.correct_speech("sign mint"),"sign mint")
    def test_no_background_learning_or_correction(self):
        gate=WakeSession()
        def never(text):self.fail("Idle text must not be processed")
        self.assertEqual(gate.process("normal conversation",transform=never)["kind"],"ignored")
    def test_longest_boundary_no_cascade(self):
        rules=[{"heard":"sign","intended":"form"},{"heard":"sign mint","intended":"assignment"},{"heard":"assignment","intended":"project"}]
        self.assertEqual(apply_rules("Sign mint, resign signed sign",rules),"assignment, resign signed form")
    def test_validation(self):
        for a,b in [("","word"),("foo","FOO"),("word\nword","fine"),("a b c d e f g h i","word")]:
            with self.assertRaises(ValueError):app.learn_speech(a,b)
    def test_pause_preference_persists(self):
        self.assertEqual(app.get_pause_seconds(),2.5)
        app.set_pause_seconds(6);app.init();self.assertEqual(app.get_pause_seconds(),6.)
        with self.assertRaises(ValueError):app.set_pause_seconds(20)
    def test_incomplete_dangling_deadline_not_saved(self):
        self.assertIsNone(task_from_command("submit my report by"))
        self.assertIsNone(task_from_command("submit my report and"))

if __name__=="__main__":unittest.main()
