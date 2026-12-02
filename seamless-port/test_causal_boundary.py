import unittest
import numpy as np
from causal_boundary_policy import can_reset,quiet_tail
class PolicyTest(unittest.TestCase):
    def test_no_future_audio(self):
        x=np.zeros(20000,dtype=np.int16);x[10000:]=3000
        self.assertTrue(quiet_tail(x,9600,0))
        self.assertFalse(quiet_tail(x,9599,0))
        self.assertFalse(quiet_tail(x,10000,1000))
        self.assertFalse(quiet_tail(x,10320,0))
    def test_guards(self):
        self.assertTrue(can_reset(False,384,3,True,True,.5,True))
        for args in ((True,384,3,True,True,.5,True),(False,383,3,True,True,.5,True),
                     (False,384,2,True,True,.5,True),(False,384,3,False,True,.5,True),
                     (False,384,3,True,False,.5,True),(False,384,3,True,True,.49,True),
                     (False,384,3,True,True,.5,False)):
            self.assertFalse(can_reset(*args))


# Exercise the real runtime loop, rather than only the policy predicate.
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import causal_boundary_runtime as runtime

class FakeEncoder:
    def __init__(self):
        self.intervals=[]
    def run(self,names,feeds):
        x=feeds["fbank"]
        self.intervals.append((int(x[0,0,0]),int(x[0,-1,0])+1))
        if x.shape[1]%2:raise AssertionError("odd encoder input")
        return [np.zeros((1,1,4),np.float32)]

class FakeProjection:
    def get_outputs(self):return [SimpleNamespace(name="projected")]
    def run(self,names,feeds):return [feeds["encoded"]]

class FakeDecoder:
    def __init__(self,*args):pass
    def run(self,ids,position):
        # Generate three tokens then EOS for each new context. The comma
        # step returns a feature row as the original decoder does.
        t={2:7,3:8,4:9}.get(len(ids) if position==0 else position+1,2)
        return t,1.,np.zeros((1,len(ids),4),np.float32)

class FakeUnits:
    def run(self,names,feeds):
        # Force a nonzero acoustic-unit offset on a later synthesis call:
        # two 60-unit durations => cursor 1 after first output.
        logits=np.zeros((1,120,8),np.float32);logits[:,:,5]=1
        return logits,np.array([[60,60]],dtype=np.int64)

class FakeVocoder:
    def run(self,names,feeds):
        return [np.full((1,1,8000),.1,np.float32)]

class RuntimeTest(unittest.TestCase):
    def simulate(self,mode,quiet=True,frames=731):
        enc=FakeEncoder()
        loaded=({"prefix":[3,10],"eos":2,"comma":11},{},
                (enc,FakeProjection(),None,FakeUnits(),FakeVocoder()),0.)
        with TemporaryDirectory() as td:
            root=Path(td)
            f=np.zeros((frames,80),np.float32);f[:,0]=np.arange(frames)
            f.tofile(root/"x.fbank")
            np.full(frames*160+400,0 if quiet else 3000,np.int16).tofile(root/"x.pcm")
            with patch.object(runtime,"IncrementalDecoder",FakeDecoder),patch.object(runtime,"map_chars",return_value=(np.zeros((1,2),np.int64),np.zeros((1,2),np.int64))):
                report=runtime.run(loaded,root/"x.fbank",root/"x.pcm",root/"out",mode)
            self.assertTrue(report["pass"])
            self.assertEqual(report["processed_frames"],frames&~1)
            self.assertEqual(report["discarded_odd_eof_frames"],frames%2)
            self.assertEqual(sum(s["end_frame"]-s["start_frame"] for s in report["segments"]),frames&~1)
            self.assertTrue(all((b-a)%2==0 for a,b in enc.intervals))
            self.assertTrue(all(s["input_seconds"]>0 and s["processing_rtf"]>=0 for s in report["segments"]))
            return report,enc.intervals

    def test_baseline_even_eof_and_unit_offset(self):
        r,intervals=self.simulate("baseline")
        self.assertEqual(r["reset_frames"],[])
        self.assertEqual(intervals,[(0,n) for n in (192,256,320,384,448,512,576,640,704,730)])
        self.assertEqual(r["segments"][0]["start_frame"],0)

    def test_causal_reset_keeps_exact_source_cursor(self):
        r,intervals=self.simulate("causal")
        self.assertEqual(r["reset_frames"],[384])
        self.assertEqual(intervals,[(0,192),(0,256),(0,320),(0,384),(384,576),(384,640),(384,704),(384,730)])
        self.assertEqual([(s["start_frame"],s["end_frame"]) for s in r["segments"]],[(0,384),(384,730)])
        self.assertEqual(r["segments"][1]["input_seconds"],3.46)

    def test_no_reset_matches_baseline(self):
        a,ai=self.simulate("baseline",quiet=False,frames=730)
        b,bi=self.simulate("causal",quiet=False,frames=730)
        self.assertEqual(ai,bi)
        self.assertEqual(b["reset_frames"],[])
        self.assertEqual(a["segments"][0]["token_ids"],b["segments"][0]["token_ids"])
        self.assertEqual(a["waveform_sha256"],b["waveform_sha256"])

if __name__=="__main__":unittest.main()
