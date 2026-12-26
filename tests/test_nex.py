import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from kws import keywords,SherpaWake,make_wake
from wake_config import KEYWORDS_FILE

class WakeConfigTests(unittest.TestCase):
    def test_keyword_file_targets_spoken_next(self):
        class Sp:
            def __init__(self,**kwargs):pass
            def encode_as_pieces(self,word):
                if word!="NEXT":raise AssertionError(word)
                return ["▁NEXT"]
        with tempfile.TemporaryDirectory() as t,patch.dict(sys.modules,{"sentencepiece":SimpleNamespace(SentencePieceProcessor=Sp)}):
            root=Path(t)
            (root/"tokens.txt").write_text("▁NEXT 12\n",encoding="utf-8")
            (root/"bpe.model").write_bytes(b"mock")
            f=keywords(root)
            self.assertEqual(f.name,KEYWORDS_FILE)
            self.assertEqual(f.read_text(encoding="utf-8"),"▁NEXT @NEX\n")
    def test_native_label_only_nex(self):
        class Stream:
            def accept_waveform(self,rate,samples):pass
        class Engine:
            def __init__(self,word):
                self.word=word
                self.keyword_spotter=self
                self.ready=True
            def is_ready(self,stream):return self.ready
            def decode_stream(self,stream):self.ready=False
            def get_result(self,stream):
                return SimpleNamespace(keyword=self.word,timestamps=[.1,.35])
        w=SherpaWake.__new__(SherpaWake)
        w.np=np
        w.stream=Stream()
        w.engine=Engine("NEX")
        self.assertEqual(w.feed(b"\x00"*1280).keyword,"NEX")
        w.engine=Engine("EDITH")
        self.assertIsNone(w.feed(b"\x00"*1280))
    def test_legacy_profile_is_not_used(self):
        with patch.dict(os.environ,{"EDITH_WAKE_ENGINE":"sherpa"}),patch("kws.SherpaWake") as gen:
            wake,warning=make_wake("speech")
            self.assertIs(wake,gen.return_value)
            self.assertIsNone(warning)
    def test_compatibility_engine_explicit_selection(self):
        with patch.dict(os.environ,{"EDITH_WAKE_ENGINE":"vosk"}),patch("kws.GrammarWake") as grammar:
            wake,warning=make_wake("speech")
            self.assertIs(wake,grammar.return_value)
            grammar.assert_called_once_with("speech")
            self.assertIn("Compatibility",warning)
if __name__=="__main__":unittest.main()
