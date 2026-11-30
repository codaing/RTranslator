"""Bounded two-stage streaming pipeline, original projected model only.

Host compute-throughput screen: source prefixes are already available from
a file. One future at most; no prefix skipped, no stale state, no audio cuts.
The consumer processes source updates strictly in order. No live timing or
Android throughput claim. Explicit final EOS required.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import wave
import numpy as np
import onnxruntime as ort
from speech_smoke import IncrementalDecoder, map_chars

def ordered_prefetch(counts, produce, parallel):
    if not parallel:
        for count in counts:
            t=time.perf_counter();value=produce(count)
            yield count,value,time.perf_counter()-t
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        it=iter(counts)
        count=next(it,None)
        if count is None:return
        future=pool.submit(produce,count)
        while True:
            t=time.perf_counter();value=future.result()
            wait=time.perf_counter()-t
            following=next(it,None)
            # Only one subsequent source update in flight. Its computation
            # can overlap the downstream work for the current prefix.
            future=pool.submit(produce,following) if following is not None else None
            yield count,value,wait
            if following is None:break
            count=following

def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def run(directory,fbank,output,profile,enc_threads,down_threads):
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
    for count,value,wait in ordered_prefetch(list(range(192,end,64))+[end],produce,profile=="overlap"):
        encoded,projected,e,p=value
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
        del state,rows,encoded,projected,value
    elapsed=time.perf_counter()-start
    pcm=np.concatenate(waves) if waves else np.empty(0,np.float32)
    success=bool(final_eos and len(pcm)>=8000 and np.isfinite(pcm).all() and np.sqrt(np.mean(pcm**2))>1e-5 and first_audio and first_audio["before_eof"])
    np.save(output/"waveform.npy",pcm)
    report={"pass":success,"profile":profile,"threads":[enc_threads,down_threads],"cpu_affinity":len(os.sched_getaffinity(0)),
            "scope":"preloaded-file compute throughput; no live capture timing","input_seconds":end/100,
            "fbank_sha256":digest(features),"processing_seconds":elapsed,"processing_rtf":elapsed/(end/100),
            "load_seconds":load,"stage_seconds":totals,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            "first_audio":first_audio,"final_eos":final_eos,"token_ids":tokens,"samples":len(pcm),"updates":updates}
    (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("updates","token_ids")}),flush=True)
    if not success:raise RuntimeError("streaming completion gate failed")

def compare(directory,fbank,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Fair shared four-core budget; if more cores exist, limit thread totals
    # to four here too. This is not a Pixel big/little affinity experiment.
    if len(os.sched_getaffinity(0))<4:raise RuntimeError("need four available CPUs")
    reports={}
    for label,mode,e,d in (("serial","serial",4,4),("overlap","overlap",2,2)):
        folder=out/label;folder.mkdir(exist_ok=True)
        with (folder/"run.log").open("w") as log:
            p=subprocess.run([sys.executable,__file__,"run",str(directory),str(fbank),str(folder),mode,str(e),str(d)],stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        path=folder/"report.json"
        reports[label]=(p.returncode,json.loads(path.read_text()) if path.exists() else {})
    ca,a=reports["serial"];cb,b=reports["overlap"]
    result={"baseline_exit":ca,"candidate_exit":cb,"eligible":False,"waveform_nrms":None}
    if ca==cb==0 and a.get("pass") and b.get("pass"):
        result["exact_tokens"]=a["token_ids"]==b["token_ids"]
        result["exact_updates"]=a["updates"]==b["updates"]
        result["exact_sample_count"]=a["samples"]==b["samples"]
        x,y=(np.load(out/k/"waveform.npy").astype(np.float64) for k in ("serial","overlap"))
        if x.shape==y.shape and x.size:result["waveform_nrms"]=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12))
        result["rtf_ratio"]=b["processing_rtf"]/a["processing_rtf"]
        result["rss_ratio"]=b["peak_rss_mib"]/a["peak_rss_mib"]
        result["eligible"]=bool(result["exact_tokens"] and result["exact_updates"] and result["exact_sample_count"] and result["waveform_nrms"] is not None and result["waveform_nrms"]<=.02 and result["rtf_ratio"]<=.90 and result["rss_ratio"]<=1.10)
    for label,(_,d) in reports.items():result[label]={k:v for k,v in d.items() if k not in ("updates","token_ids")}
    (out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
    if not result["eligible"]:raise RuntimeError("overlap failed strict completion/parity/throughput/memory gate")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="command",required=True)
    for cmd in ("run","compare"):
        q=s.add_parser(cmd);q.add_argument("directory");q.add_argument("fbank");q.add_argument("output")
        if cmd=="run":
            q.add_argument("profile",choices=("serial","overlap"));q.add_argument("enc_threads",type=int);q.add_argument("down_threads",type=int)
    a=vars(p.parse_args());cmd=a.pop("command")
    (run if cmd=="run" else compare)(**(a if cmd=="run" else {"directory":a["directory"],"fbank":a["fbank"],"out":a["output"]}))
