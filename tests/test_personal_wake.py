"""Tests on deterministic speech-like synthetic signals, not user microphone audio."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

from audio import FRAME_BYTES, RATE
from personal_wake import (Features, PersonalWake, get_features, trim_sample,
                           resample, calibration, save_profile, load_profile)
from train_wake import choose_threshold, probe
from fast_voice import after_wake

def synthetic_syllables(formants, durations, pitch=125, amp=.25, seed=1):
    rng=np.random.default_rng(seed)
    out=[]
    phase=0.
    # Voiced, harmonic-rich pseudo-vowels. Not actual wake-word samples.
    for (f1,f2),sec in zip(formants,durations):
        n=int(sec*RATE)
        t=np.arange(n)/RATE
        hz=np.arange(1,35)*pitch
        weights=(np.exp(-.5*((hz-f1)/130)**2)+.6*np.exp(-.5*((hz-f2)/180)**2)) / np.sqrt(np.arange(1,35))
        sig=np.sum(weights[:,None]*np.sin(2*np.pi*hz[:,None]*t[None,:]),axis=0)
        sig/=max(np.max(abs(sig)),1e-6)
        envelope=np.minimum(1,np.arange(n)/120)*np.minimum(1,np.arange(n)[::-1]/120)
        out.append(sig*envelope*amp)
    x=np.concatenate([np.zeros(int(.25*RATE)),*out,np.zeros(int(.35*RATE))])
    x+=rng.normal(0,.0004,len(x))
    return (np.clip(x,-.999,.999)*32768).astype("<i2").tobytes()

PATTERN=[(310,2300),(450,1600),(350,2400),(630,1000)]
OTHER=[(670,1000),(400,1200),(650,1900),(280,1700)]
DURATION=[.15,.10,.13,.12]
def make_pattern(speed=1., pitch=125, amp=.25, seed=1,formants=PATTERN):
    return synthetic_syllables(formants,[x*speed for x in DURATION],pitch,amp,seed)

def collect():
    samples=[make_pattern(s,p,a,i) for i,(s,p,a) in enumerate([
        (1.,125,.25),(.94,129,.21),(1.06,121,.29),(1.02,127,.18),(1.10,123,.24)])]
    features=[trim_sample(x) for x in samples]
    return samples,np.asarray([resample(x) for x,n in features]),np.asarray([n for x,n in features])

def listen(wake,pcm):
    hits=[]
    for pos in range(0,len(pcm),FRAME_BYTES*2):
        hit=wake.feed(pcm[pos:pos+FRAME_BYTES*2])
        if hit:hits.append(hit)
    return hits

class PersonalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples,cls.templates,cls.lengths=collect()
        pos=[]
        for i,pcm in enumerate(cls.samples):
            keep=np.arange(len(cls.samples))!=i
            pos.append(probe(pcm,cls.templates[keep],cls.lengths[keep])["score"])
        negatives=[probe(make_pattern(1.,126,.25,11,formants=OTHER),cls.templates,cls.lengths)["score"]]
        cls.threshold=choose_threshold(pos,negatives)
    def test_stream_features_equal_batch(self):
        pcm=self.samples[0]
        batch,energy=get_features(pcm)
        f=Features();parts=[];levels=[]
        for offset in range(0,len(pcm),640):
            x,e=f.feed(pcm[offset:offset+640]);parts.append(x);levels.append(e)
        np.testing.assert_allclose(np.concatenate(parts),batch,atol=1e-5)
        np.testing.assert_allclose(np.concatenate(levels),energy,atol=1e-5)
    def test_calibration_scores_finite(self):
        self.assertTrue(np.isfinite(calibration(self.templates,self.lengths)).all())
    def test_hold_out_pattern_detects(self):
        wake=PersonalWake(templates=self.templates,lengths=self.lengths,threshold=self.threshold)
        hits=listen(wake,make_pattern(.98,126,.20,9))
        self.assertTrue(hits)
        self.assertEqual(hits[0].keyword,"EDITH")
        self.assertTrue(hits[0].precise)
        self.assertGreater(hits[0].end,hits[0].start)
        self.assertLess(hits[0].end,1.2)
    def test_different_pattern_rejects(self):
        wake=PersonalWake(templates=self.templates,lengths=self.lengths,threshold=self.threshold)
        self.assertFalse(listen(wake,make_pattern(1.,126,.25,11,formants=OTHER)))
    def test_silence_rejects(self):
        wake=PersonalWake(templates=self.templates,lengths=self.lengths,threshold=self.threshold)
        self.assertFalse(listen(wake,b"\0"*(RATE*2*3)))
    def test_stream_buffers_bounded(self):
        wake=PersonalWake(templates=self.templates,lengths=self.lengths,threshold=self.threshold)
        listen(wake,make_pattern(1.,126,.25,11,formants=OTHER)*20)
        self.assertLessEqual(len(wake.cep),220)
    def test_reset_rearms_detector(self):
        wake=PersonalWake(templates=self.templates,lengths=self.lengths,threshold=self.threshold)
        self.assertTrue(listen(wake,self.samples[0]))
        wake.reset()
        self.assertTrue(listen(wake,self.samples[1]))
    def test_save_load_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"wake.npz"
            save_profile(p,self.templates,self.lengths,self.threshold)
            t,n,th=load_profile(p)
            np.testing.assert_array_equal(t,self.templates)
            np.testing.assert_array_equal(n,self.lengths)
            self.assertAlmostEqual(th,self.threshold)
            self.assertLess(p.stat().st_size,30000)
    def test_invalid_profile_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"wake.npz"
            save_profile(p,np.zeros((4,32,12)),np.ones(4),.3)
            with self.assertRaises(ValueError):load_profile(p)
    def test_overlapping_negative_rejects_calibration(self):
        with self.assertRaises(ValueError):choose_threshold([.2,.22],[.21,.4])
    def test_nonfinite_positive_rejects(self):
        with self.assertRaises(ValueError):choose_threshold([.2,float("inf")],[.5,.4])
    def test_precise_boundary_retains_edit_as_command(self):
        r={"text":"edit my report","result":[{"word":"edit","start":.10,"end":.35},
           {"word":"my","start":.36,"end":.47},{"word":"report","start":.5,"end":.9}]}
        self.assertEqual(after_wake(r,.1,precise=True),"edit my report")
    def test_precise_boundary_retains_overlapping_word(self):
        r={"text":"submit my report","result":[{"word":"submit","start":.01,"end":.35},
           {"word":"my","start":.36,"end":.47},{"word":"report","start":.5,"end":.9}]}
        self.assertEqual(after_wake(r,.1,precise=True),"submit my report")

if __name__=="__main__":unittest.main()
