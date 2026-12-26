import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import app
import voice
from wake import WakeSession, task_from_command

REF=dt.datetime(2026,12,26,10,0,tzinfo=app.TZ)

class GateTests(unittest.TestCase):
    def setUp(self):self.gate=WakeSession()
    def check(self,text,at=1):return self.gate.process(text,at,REF)
    def test_same_sentence(self):
        r=self.check("NEX today I have to finish my assignment")
        self.assertEqual(r["kind"],"task")
        self.assertEqual(r["task"]["title"],"Finish my assignment")
        self.assertEqual(r["task"]["due"][:10],"2026-12-26")
    def test_spoken_next(self):self.assertEqual(self.check("Next, buy milk tomorrow")["task"]["title"],"Buy milk")
    def test_nex_alias(self):self.assertEqual(self.check("nex send the report")["kind"],"task")
    def test_hindi_after_wake(self):self.assertEqual(self.check("next मुझे कल फीस जमा करना है")["kind"],"task")
    def test_no_wake(self):self.assertEqual(self.check("I have to call my teacher tomorrow")["kind"],"ignored")
    def test_keyword_middle(self):self.assertEqual(self.check("I will go to the next page")["kind"],"ignored")
    def test_word_boundary(self):self.assertEqual(self.check("nextdoor is a word")["kind"],"ignored")
    def test_old_name_is_not_wake(self):
        self.assertEqual(self.check("EDITH call my teacher")["kind"],"ignored")
        self.assertEqual(self.check("Edit call my teacher")["kind"],"ignored")
    def test_task_intro(self):
        r=self.check("Next, this is my task: submit my assignment by Friday")
        self.assertEqual(r["kind"],"task")
        self.assertTrue(r["task"]["title"].lower().startswith("submit my assignment"))
    def test_separate_wake(self):
        self.assertEqual(self.check("NEX",1)["kind"],"armed")
        self.assertEqual(self.check("Pay the electricity bill",3)["kind"],"task")
    def test_one_task_per_wake(self):
        self.check("NEX call my teacher",1)
        self.assertEqual(self.check("submit the assignment",2)["kind"],"ignored")
    def test_timeout(self):
        self.check("NEX",1)
        r=self.check("buy milk",17)
        self.assertEqual(r["kind"],"ignored")
        self.assertTrue(r["expired"])
    def test_explicit_cancel(self):
        self.check("nex")
        self.assertEqual(self.check("cancel",2)["kind"],"cancel")
        self.assertEqual(self.check("pay fees",3)["kind"],"ignored")
    def test_incomplete_continuation(self):
        self.assertEqual(self.check("nex today i have to",1)["kind"],"incomplete")
        r=self.check("submit my assignment",4)
        self.assertEqual(r["task"]["title"],"Submit my assignment")
        self.assertEqual(r["task"]["due"][:10],"2026-12-26")
    def test_ignore_empty(self):
        self.check("nex",1)
        self.assertEqual(self.check("",2)["kind"],"empty")
        self.assertEqual(self.check("study math",3)["kind"],"task")
    def test_wake_alone_no_task(self):
        self.assertEqual(self.check("next")["kind"],"armed")
    def test_greeting_no_task(self):
        self.assertEqual(self.check("nex how are you")["kind"],"incomplete")
        self.assertEqual(self.check("study math",2)["task"]["title"],"Study math")
    def test_spoken_priority(self):
        r=self.check("next urgent pay my fees tomorrow")
        self.assertEqual(r["task"]["priority"],"high")
    def test_no_intent_verb_required(self):self.assertEqual(self.check("nex math assignment")["task"]["title"],"Math assignment")
    def test_user_example(self):
        r=self.check("Next. Today I have to done this task.")
        self.assertEqual(r["task"]["title"],"Complete this task")
        self.assertEqual(r["task"]["due"][:10],"2026-12-26")
    def test_stop_only_when_awake(self):
        self.assertEqual(self.check("stop listening")["kind"],"ignored")
        self.assertEqual(self.check("nex pause listening")["kind"],"stop")
    def test_task_prefix(self):self.assertEqual(self.check("next save a task call my teacher tomorrow")["task"]["title"],"Call my teacher")

class ListenerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.old=app.DATA
        app.DATA=Path(self.temp.name)
        app.init()
        self.listener=voice.Listener()
    def tearDown(self):
        app.DATA=self.old
        self.temp.cleanup()
    def test_saves_without_speaker_vector(self):
        self.listener.process_result({"text":"next submit my assignment tomorrow"})
        self.assertEqual(self.listener.snapshot()["created"],1)
        with app.connect() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],1)
    def test_ignores_background(self):
        self.listener.process_result({"text":"i need to buy a laptop tomorrow","spk":[1,0]})
        self.assertEqual(self.listener.snapshot()["ignored"],1)
        self.assertIsNone(self.listener.snapshot()["last"])
        with app.connect() as c:self.assertEqual(c.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],0)
    def test_keeps_last_saved_status(self):
        self.listener.process_result({"text":"nex call my teacher tomorrow"})
        previous=self.listener.snapshot()["last"]
        self.listener.process_result({"text":"private background conversation"})
        self.assertEqual(self.listener.snapshot()["last"],previous)
    def test_duplicate(self):
        self.listener.process_result({"text":"nex call my teacher tomorrow"})
        self.listener.process_result({"text":"next call my teacher tomorrow"})
        self.assertEqual(self.listener.snapshot()["created"],1)
        self.assertEqual(self.listener.snapshot()["duplicates"],1)
    def test_saving_error_recovers(self):
        r={"text":"next submit the report tomorrow"}
        with patch("voice.create_task",side_effect=RuntimeError("disk unavailable")):
            self.listener.process_result(r)
        self.assertIn("saving failed",self.listener.snapshot()["last"]["decision"])
        self.listener.process_result(r)
        self.assertEqual(self.listener.snapshot()["created"],1)
    def test_no_profile_required_start(self):
        with patch.object(self.listener,"run",return_value=None):
            self.listener.start()
            self.listener.thread.join(1)
        self.assertNotEqual(self.listener.status,"Enrollment required")
    def test_pause_command(self):
        self.listener.process_result({"text":"nex pause listening"})
        self.assertTrue(self.listener.stop_event.is_set())
    def test_decoder_no_speaker_model(self):
        class FakeVosk:
            def KaldiRecognizer(self,model,rate):return (model,rate)
        import sys
        with patch.dict(sys.modules,{"vosk":FakeVosk()}):
            self.assertEqual(voice.recognizer("speech"),("speech",16000))

if __name__=="__main__":unittest.main()
