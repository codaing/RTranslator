"""Held-out schedule experiment: all frames, full-prefix encoder, unchanged weights.

Baseline: 64-frame updates. Adaptive: 64 after WRITE, 128 after first
no-WRITE update, 192 after consecutive no-WRITE updates. Start at 192;
always evaluate exact EOF. Guarded: stay on the baseline grid until first
speech, then allow 128 frames only after two consecutive no-WRITE updates.
No audio reset within a fixture, no stale caches.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import onnxruntime as ort
from speech_smoke import IncrementalDecoder,map_chars

class Cadence:
    def __init__(self,profile):
        if profile not in ("baseline","adaptive","guarded"):raise ValueError("unknown cadence")
        self.profile=profile;self.reads=0
    def advance(self,wrote,has_audio=False):
        if self.profile=="guarded" and not has_audio:
            self.reads=0
            return 64
        self.reads=0 if wrote else self.reads+1
        if self.profile=="guarded":
            return 128 if self.reads>=2 else 64
        return 64 if self.profile=="baseline" or wrote else min(192,64*(1+self.reads))

def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def run(directory,fbank,output,profile):
    enc_threads=down_threads=4
    directory,output=Path(directory),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    features=np.fromfile(fbank,dtype="<f4").reshape(-1,80)
    end=len(features)&~1
    if end<400:raise ValueError("fixture too short")
    meta=json.loads((directory/"tokenizer.json").read_text())
    layout=json.loads((directory/"decoder.incremental.meta.json").read_text())
    def session(name,threads):
        o=ort.SessionOptions();o.intra_op_num_threads=threads;o.inter_op_num_threads=1
        # Identical for both serial and parallel profiles: idle pools must
        # not burn the other stage's CPU budget.
        o.add_session_config_entry("session.intra_op.allow_spinning","0")
        o.add_session_config_entry("session.inter_op.allow_spinning","0")
        return ort.InferenceSession(str(directory/name),o,providers=["CPUExecutionProvider"])
    load=time.perf_counter()
    enc=session("encoder.int8.onnx",enc_threads)
    proj=session("decoder.source-projections.onnx",enc_threads)
    dec=session("decoder.cached-step.onnx",down_threads)
    unit=session("units.onnx",down_threads);voc=session("vocoder.onnx",down_threads)
    load=time.perf_counter()-load
    proj_names=[x.name for x in proj.get_outputs()]
    def produce(count):
        t=time.perf_counter()
        encoded=enc.run(["encoded"],{"fbank":features[None,:count,:]})[0]
        enc_s=time.perf_counter()-t;t=time.perf_counter()
        projected=dict(zip(proj_names,proj.run(proj_names,{"encoded":encoded})))
        return encoded,projected,enc_s,time.perf_counter()-t
    tokens=list(meta["prefix"]);cursor=0;waves=[];updates=[]
    totals={k:0.0 for k in ("encoder","projection","decoder","units","vocoder","consumer_wait")}
    first_audio=None;final_eos=False
    start=time.perf_counter()
    cadence=Cadence(profile)
    count=192
    while True:
        t=time.perf_counter()
        encoded,projected,e,p=produce(count)
        wait=time.perf_counter()-t
        totals["encoder"]+=e;totals["projection"]+=p;totals["consumer_wait"]+=wait
        finished=count==end;old=len(tokens)
        state=IncrementalDecoder(dec,layout,encoded,projected)
        t=time.perf_counter();tok,prob,f=state.run(tokens,0);rows=list(f[0])
        totals["decoder"]+=time.perf_counter()-t
        decisions=[]
        # Match Android's streaming limit; final flush explicitly allows
        # the remaining context budget and must actually reach EOS.
        for i in range(101 if finished else 50):
            write=tok!=meta["eos"] and (finished or prob>=.5)
            decisions.append([int(tok),bool(write),bool(tok==meta["eos"])])
            if not write:break
            if len(tokens)-len(meta["prefix"])>=100:raise RuntimeError("100-token context limit")
            tokens.append(tok);t=time.perf_counter()
            tok,prob,f=state.run([tok],len(tokens)-1);rows.append(f[0][0])
            totals["decoder"]+=time.perf_counter()-t
        if finished:final_eos=tok==meta["eos"]
        row={"frames":count,"encoded_sha256":digest(encoded),"decisions":decisions,
             "tokens":len(tokens),"audio_samples":0,"unit_sha256":None}
        if len(tokens)>3 and (len(tokens)>old or finished):
            t=time.perf_counter()
            _,_,f=state.run([meta["comma"]],len(tokens));rows.append(f[0][0])
            totals["decoder"]+=time.perf_counter()-t
            chars,lengths=map_chars(tokens+[meta["comma"]],meta)
            t=time.perf_counter()
            logits,durations=unit.run(["logits","durations"],{"features":np.asarray([rows],np.float32),"chars":chars,"char_lens":lengths})
            totals["units"]+=time.perf_counter()-t
            d=durations[0]
            if cursor>len(d) or np.any(d<0) or int(d.sum())!=logits.shape[1]:raise RuntimeError("invalid unit durations")
            offset=int(d[:cursor].sum())
            if int(d.sum())-offset>=(1 if finished else 50):
                ids=logits[0,offset:].argmax(-1)
                ids=(np.where((ids==1)|(ids==2),5,ids)-4).astype(np.int64)
                if np.any(ids<0) or np.any(ids>=10000):raise RuntimeError("invalid acoustic unit")
                t=time.perf_counter();pcm=voc.run(["waveform"],{"units":ids[None,:]})[0].reshape(-1)
                totals["vocoder"]+=time.perf_counter()-t
                if not len(pcm) or not np.isfinite(pcm).all():raise RuntimeError("invalid waveform")
                waves.append(pcm);cursor=max(0,len(d)-1)
                row.update(audio_samples=len(pcm),unit_sha256=digest(ids))
                if first_audio is None:first_audio={"source_seconds":count/100,"compute_wall_seconds":time.perf_counter()-start,"before_eof":not finished}
        updates.append(row)
        del state,rows,encoded,projected
        if finished:break
        count=min(end,count+cadence.advance(len(tokens)>old,first_audio is not None))
    elapsed=time.perf_counter()-start
    pcm=np.concatenate(waves) if waves else np.empty(0,np.float32)
    success=bool(final_eos and len(pcm)>=8000 and np.isfinite(pcm).all() and np.sqrt(np.mean(pcm**2))>1e-5 and first_audio)
    np.save(output/"waveform.npy",pcm)
    report={"pass":success,"profile":profile,"threads":[enc_threads,down_threads],"cpu_affinity":len(os.sched_getaffinity(0)),
            "scope":"held-out preloaded-file screen; no live capture timing","input_seconds":end/100,
            "fbank_sha256":digest(features),"processing_seconds":elapsed,"processing_rtf":elapsed/(end/100),
            "load_seconds":load,"stage_seconds":totals,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            "first_audio":first_audio,"update_count":len(updates),"final_eos":final_eos,"token_ids":tokens,"samples":len(pcm),"updates":updates}
    (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("updates","token_ids")}),flush=True)
    if not success:raise RuntimeError("streaming completion gate failed")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory");p.add_argument("fbank");p.add_argument("output");p.add_argument("profile",choices=("baseline","adaptive","guarded"))
    run(**vars(p.parse_args()))
