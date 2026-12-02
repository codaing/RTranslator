"""Causal pause/EOS reset experiment. Persistent model sessions, original cadence.
No dataset boundaries enter the runtime. Full contiguous fbank coverage;
no approximate cache reuse and no time-limit-forced reset.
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
from causal_boundary_policy import can_reset,quiet_tail

def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def load_models(directory):
    directory=Path(directory)
    meta=json.loads((directory/"tokenizer.json").read_text())
    layout=json.loads((directory/"decoder.incremental.meta.json").read_text())
    def session(name):
        o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
        o.add_session_config_entry("session.intra_op.allow_spinning","0")
        o.add_session_config_entry("session.inter_op.allow_spinning","0")
        return ort.InferenceSession(str(directory/name),o,providers=["CPUExecutionProvider"])
    t=time.perf_counter()
    sessions=[session(n) for n in ("encoder.int8.onnx","decoder.source-projections.onnx",
                                   "decoder.cached-step.onnx","units.onnx","vocoder.onnx")]
    return meta,layout,sessions,time.perf_counter()-t

def run_context(loaded,features,source_pcm,source_start,end,mode):
    enc_threads=down_threads=4
    if not 0<=source_start<end<=len(features) or source_start%2 or end%2:
        raise ValueError("invalid source frame interval")
    if end-source_start<2:raise ValueError("insufficient remaining frames")
    meta,layout,(enc,proj,dec,unit,voc),load=loaded
    profile=mode
    proj_names=[x.name for x in proj.get_outputs()]
    def produce(count):
        if not source_start<count<=end or (count-source_start)%2:
            raise RuntimeError("invalid stride-two encoder prefix")
        t=time.perf_counter()
        encoded=enc.run(["encoded"],{"fbank":features[None,source_start:count,:]})[0]
        enc_s=time.perf_counter()-t;t=time.perf_counter()
        projected=dict(zip(proj_names,proj.run(proj_names,{"encoded":encoded})))
        return encoded,projected,enc_s,time.perf_counter()-t
    tokens=list(meta["prefix"]);cursor=0;waves=[];updates=[]
    totals={k:0.0 for k in ("encoder","projection","decoder","units","vocoder","consumer_wait")}
    first_audio=None;final_eos=False
    start=time.perf_counter()
    count=min(end,source_start+192)
    while True:
        t=time.perf_counter()
        encoded,projected,e,p=produce(count)
        wait=time.perf_counter()-t
        totals["encoder"]+=e;totals["projection"]+=p;totals["consumer_wait"]+=wait
        finished=count==end;old=len(tokens)
        reset=False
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
        # Only samples through the current frame hop are visible. Never
        # consult the next utterance, dataset labels, or future silence.
        quiet=quiet_tail(source_pcm,count*160,source_start*160)
        reset=mode=="causal" and can_reset(finished,count-source_start,len(tokens)-len(meta["prefix"]),
                                          first_audio is not None,tok==meta["eos"],prob,quiet)
        finished=finished or reset
        if finished:final_eos=tok==meta["eos"]
        row={"frames":count,"encoded_sha256":digest(encoded),"decisions":decisions,
             "tokens":len(tokens),"audio_samples":0,"unit_sha256":None,
             "p_choose":float(prob),"quiet":quiet,"reset":reset}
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
            unit_offset=int(d[:cursor].sum())
            if int(d.sum())-unit_offset>=(1 if finished else 50):
                ids=logits[0,unit_offset:].argmax(-1)
                ids=(np.where((ids==1)|(ids==2),5,ids)-4).astype(np.int64)
                if np.any(ids<0) or np.any(ids>=10000):raise RuntimeError("invalid acoustic unit")
                t=time.perf_counter();pcm=voc.run(["waveform"],{"units":ids[None,:]})[0].reshape(-1)
                totals["vocoder"]+=time.perf_counter()-t
                if not len(pcm) or not np.isfinite(pcm).all():raise RuntimeError("invalid waveform")
                waves.append(pcm);cursor=max(0,len(d)-1)
                row.update(audio_samples=len(pcm),unit_sha256=digest(ids))
                if first_audio is None:first_audio={"source_seconds":count/100,"compute_wall_seconds":time.perf_counter()-start,"before_eof":count<end}
        updates.append(row)
        del state,rows,encoded,projected
        if finished:break
        count=min(end,count+64)
    elapsed=time.perf_counter()-start
    pcm=np.concatenate(waves) if waves else np.empty(0,np.float32)
    success=bool(final_eos and len(pcm)>=8000 and np.isfinite(pcm).all() and np.sqrt(np.mean(pcm**2))>1e-5 and first_audio)
    report={"pass":success,"profile":profile,"threads":[enc_threads,down_threads],"cpu_affinity":len(os.sched_getaffinity(0)),
            "scope":"held-out preloaded-file screen; no live capture timing","input_seconds":(count-source_start)/100,"start_frame":source_start,"end_frame":count,"reset":reset,
            "fbank_sha256":digest(features[source_start:count]),"processing_seconds":elapsed,"processing_rtf":elapsed/((count-source_start)/100),
            "load_seconds":load,"stage_seconds":totals,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            "first_audio":first_audio,"update_count":len(updates),"final_eos":final_eos,"token_ids":tokens,"samples":len(pcm),"updates":updates}
    return report,pcm


def run(loaded,fbank,source_pcm,output,mode):
    if mode not in ("baseline","causal"):raise ValueError("unknown mode")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    features=np.fromfile(fbank,dtype="<f4").reshape(-1,80)
    raw=np.fromfile(source_pcm,dtype="<i2")
    end=len(features)&~1
    if end<192:raise ValueError("fixture too short")
    start=time.perf_counter()
    offset=0;segments=[];waves=[]
    while offset<end:
        report,wave=run_context(loaded,features,raw,offset,end,mode)
        if report["start_frame"]!=offset or not offset<report["end_frame"]<=end or report["end_frame"]%2:
            raise RuntimeError("noncontiguous source accounting")
        offset=report["end_frame"]
        segments.append(report);waves.append(wave)
    elapsed=time.perf_counter()-start
    result={"mode":mode,"pass":all(r["pass"] for r in segments),"input_seconds":end/100,
            "processed_frames":offset,"discarded_odd_eof_frames":len(features)-end,"fbank_sha256":digest(features),
            "processing_seconds":elapsed,"processing_rtf":elapsed/(end/100),
            "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            "reset_frames":[r["end_frame"] for r in segments if r["reset"]],"segments":segments}
    if sum(r["end_frame"]-r["start_frame"] for r in segments)!=end:
        raise RuntimeError("source coverage mismatch")
    pcm=np.concatenate(waves)
    result["waveform_sha256"]=digest(pcm)
    np.save(output/"waveform.npy",pcm)
    (output/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
