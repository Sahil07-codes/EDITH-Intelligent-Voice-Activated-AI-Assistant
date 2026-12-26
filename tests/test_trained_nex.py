import os, unittest
from unittest.mock import patch
import numpy as np
from kws import make_wake
from nex_model import NexWake, DualNexWake, ROBUST_MODEL, MODEL, DIM, FeatureStream
from audio import FRAME_BYTES

class TrainedNexTests(unittest.TestCase):
    @unittest.skipUnless(MODEL.is_file() and ROBUST_MODEL.is_file(),
                         "private trained NEX profiles are not part of the public checkout")
    def test_bundled_model_selected_and_compact(self):
        with patch.dict(os.environ,{"EDITH_WAKE_ENGINE":"trained"}):
            w,warning=make_wake(None)
        self.assertIsInstance(w,DualNexWake)
        self.assertIsNone(warning)
        self.assertLess(MODEL.stat().st_size,30000)
        self.assertEqual(w.quiet.hidden.shape,(DIM,24))
        self.assertEqual(w.primary.hidden.shape,(DIM,24))
        self.assertLess(ROBUST_MODEL.stat().st_size,30000)
    def test_silence_never_detected(self):
        params=dict(version=2,weight=np.zeros(24,dtype=np.float32),
                    bias=0.,threshold=9.,hidden=np.zeros((DIM,24),dtype=np.float32),
                    offset=np.zeros(24,dtype=np.float32))
        w=NexWake(params=params)
        for _ in range(150):
            self.assertIsNone(w.feed(bytes(FRAME_BYTES)))
        self.assertTrue(w.closed)
    def test_invalid_profile_is_rejected(self):
        p=dict(version=1,weight=np.zeros(24),bias=0.,threshold=0.,hidden=np.zeros((DIM,23)),offset=np.zeros(24))
        with self.assertRaises(ValueError):NexWake(params=p)
    def test_chunk_features_equivalent(self):
        p=np.random.default_rng(1).integers(-150,150,3200,dtype=np.int16).tobytes()
        a=FeatureStream().feed(p)
        f=FeatureStream()
        b=np.concatenate([f.feed(p[i:i+640]) for i in range(0,len(p),640)])
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-5)

if __name__=="__main__":unittest.main()
