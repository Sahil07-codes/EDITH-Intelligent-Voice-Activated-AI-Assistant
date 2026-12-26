import datetime as dt
import math
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

import app
import audio
import speaker
import voice


def vec(score):
    return [score,math.sqrt(1-score*score)]


def profile_with_tests(other=True):
    # Synthetic vectors only. They prove decision logic, not model performance.
    refs={b:[[1,0],[1,0],[1,0]] for b in speaker.BANDS}
    tests={"short":[vec(.50),vec(.58)],"long":[vec(.80),vec(.87)]}
    others={"short":[vec(.12),vec(.19)],"long":[vec(.30),vec(.35)]} if other else {}
    return speaker.build_profile(refs,tests,others)


class CalibrationTests(unittest.TestCase):
    def test_duration_thresholds(self):
        p=profile_with_tests()
        self.assertAlmostEqual(p["thresholds"]["short"],.345,places=3)
        self.assertAlmostEqual(p["thresholds"]["long"],.575,places=3)
        self.assertEqual(p["calibration"]["short"]["mode"],"separated")
        self.assertEqual(p["calibration"]["short"]["owner_pass_count"],2)
        self.assertEqual(p["calibration"]["long"]["other_reject_count"],2)
    def test_screenshot_like_owner_score(self):
        p=profile_with_tests()
        r={"spk":vec(.497),"spk_frames":105,"text":"i need to send my report tomorrow"}
        self.assertTrue(speaker.match(r,p)["accepted"])
        self.assertFalse(speaker.match(r,{"embedding":[1,0],"threshold":.72})["accepted"])
    def test_nonowner_rejected(self):
        p=profile_with_tests()
        self.assertFalse(speaker.match({"spk":vec(.19),"spk_frames":120},p)["accepted"])
    def test_correct_duration_band(self):
        p=profile_with_tests()
        r={"spk":vec(.50),"spk_frames":250}
        self.assertEqual(speaker.match(r,p)["band"],"long")
        self.assertFalse(speaker.match(r,p)["accepted"])
    def test_missing_or_tiny_speech(self):
        p=profile_with_tests()
        for r in ({"spk":[1,0],"spk_frames":40},{"spk":[1,0]},{"spk_frames":100}):
            self.assertFalse(speaker.match(r,p)["accepted"])
    def test_no_other_speaker_conservative(self):
        p=profile_with_tests(False)
        self.assertEqual(p["thresholds"]["short"],.72)
        self.assertEqual(p["calibration"]["short"]["mode"],"owner_only")
    def test_overlap_conservative(self):
        t,stats=speaker.choose_threshold([.50,.60],[.55,.62])
        self.assertGreater(t,.62)
        self.assertEqual(stats["mode"],"overlap")
    def test_legacy_unsafe_lower_value_not_inherited(self):
        self.assertEqual(speaker.validate_profile({"embedding":[1,0],"threshold":.45})["threshold"],.72)
    def test_template_outlier_not_sufficient(self):
        self.assertLess(speaker.template_score([1,0],[[1,0],[0,1],[0,1]]),.72)
    def test_invalid_versioned_profile(self):
        p=profile_with_tests()
        del p["references"]["long"]
        with self.assertRaises(ValueError):
            speaker.validate_profile(p)
    def test_no_negative_vectors_saved(self):
        p=profile_with_tests()
        self.assertEqual(set(p["references"]),{"short","long"})
        self.assertNotIn("others",p)
        self.assertNotIn("negatives",p)
    def test_utterance_duration_boundary(self):
        self.assertIsNone(speaker.band_for(59))
        self.assertEqual(speaker.band_for(60),"short")
        self.assertEqual(speaker.band_for(199),"short")
        self.assertEqual(speaker.band_for(200),"long")


SILENCE=b"\0"*audio.FRAME_BYTES
SPEECH=array("h",[1200]*audio.FRAME_SAMPLES).tobytes()
DETECTOR=lambda f:f!=SILENCE

class SegmentTests(unittest.TestCase):
    def test_silence_does_not_decode(self):
        s=audio.Segmenter(DETECTOR)
        self.assertEqual(s.feed(SILENCE*3000),[])
        self.assertFalse(s.capturing)
    def test_preroll_preserves_sentence_and_pause(self):
        s=audio.Segmenter(DETECTOR)
        self.assertEqual(s.feed(SILENCE*15+SPEECH*25+SILENCE*10),[])
        clips=s.feed(SPEECH*30+SILENCE*audio.END_FRAMES)
        self.assertEqual(len(clips),1)
        self.assertIn(SPEECH*25,clips[0])
        self.assertIn(SPEECH*30,clips[0])
    def test_separate_utterances(self):
        s=audio.Segmenter(DETECTOR)
        clips=s.feed(SPEECH*30+SILENCE*audio.END_FRAMES+SPEECH*25+SILENCE*audio.END_FRAMES)
        self.assertEqual(len(clips),2)
    def test_short_noise_ignored(self):
        s=audio.Segmenter(DETECTOR)
        self.assertEqual(s.feed(SPEECH*3+SILENCE*audio.END_FRAMES),[])
    def test_bounded_memory(self):
        s=audio.Segmenter(DETECTOR)
        clips=s.feed(SPEECH*(audio.MAX_FRAMES*3))
        self.assertTrue(all(len(c)<=audio.MAX_FRAMES*audio.FRAME_BYTES for c in clips))
        self.assertLessEqual(len(s.active),audio.MAX_FRAMES)
    def test_overflow_reset_discards_unfinished_speech(self):
        s=audio.Segmenter(DETECTOR)
        s.feed(SPEECH*20)
        s.reset()
        self.assertEqual(s.feed(SILENCE*50),[])
    def test_partial_block(self):
        s=audio.Segmenter(DETECTOR)
        chunk=SPEECH*20+SILENCE*audio.END_FRAMES
        out=[]
        for i in range(0,len(chunk),103):
            out.extend(s.feed(chunk[i:i+103]))
        self.assertEqual(len(out),1)
    def test_decode_uses_one_final_result(self):
        class FakeRecognizer:
            def __init__(self):self.chunks=[]
            def AcceptWaveform(self,data):self.chunks.append(data);return True
            def FinalResult(self):return '{"text":"one utterance"}'
        fake=FakeRecognizer()
        with patch("voice.recognizer",return_value=fake):
            self.assertEqual(voice.recognize_pcm(None,b"1"*16001)["text"],"one utterance")
        self.assertEqual(sum(map(len,fake.chunks)),16001)


class TaskParserTests(unittest.TestCase):
    def test_event_commitments(self):
        self.assertIsNotNone(app.extract_task("I have an interview tomorrow"))
        self.assertIsNotNone(app.extract_task("my application is due Friday"))
        self.assertIsNone(app.extract_task("my friend has a meeting tomorrow"))
        self.assertIsNone(app.extract_task("I have a meeting"))
    def test_spoken_times(self):
        ref=dt.datetime(2026,12,26,10,0,tzinfo=app.TZ)
        self.assertEqual(app.parse_deadline("tomorrow at six p m",ref)[:16],"2026-12-27T18:00")
        self.assertEqual(app.parse_deadline("at six pm",ref)[:16],"2026-12-26T18:00")
        self.assertEqual(app.parse_deadline("in 15 minutes",ref)[:16],"2026-12-26T10:15")

if __name__=="__main__":
    unittest.main()
