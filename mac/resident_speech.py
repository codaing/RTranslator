"""Whole-speech resident sessions: A/B/A, no reuse of utterance state."""
import argparse
import json
from pathlib import Path
import time
import wave
import numpy as np
import benchmark as b

def fixture(source,dest):
    pcm,_=b.read_wav(source)
    # A different source segment and length, not zero-padding the same input.
    start=len(pcm)//3
    with wave.open(str(dest),"wb") as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(b.RATE)
        w.writeframes(pcm[start:].astype("<i2").tobytes())

def run(model,a,c,out,provider):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    resident={}
    try:
        for i,wav in enumerate((a,c,a)):
            dest=out/str(i+1)
            args=b.parser().parse_args(["--model",str(model),"--wav",str(wav),"--output",str(dest),
                                       "--provider",provider,"--lifecycle","persistent","--threads","4","--schedule","0"])
            if b.run(args,resident)!=0:raise RuntimeError(f"Utterance {i+1} failed")
    finally:
        if "sessions" in resident:
            t=time.perf_counter();resident["sessions"].close_all()
            print("Final resident session release seconds",time.perf_counter()-t,flush=True)

def compare(out):
    out=Path(out)
    reports={p:[json.loads((out/p/str(i)/"report.json").read_text()) for i in (1,2,3)] for p in ("cpu","mlx-text")}
    keys=("model_manifest_sha256","pcm_sha256","ort","architecture","platform","threads","lifecycle",
          "schedule_frames","token_sha256","unit_sha256","waveform_samples","final_eos")
    def match(a,c):return all(a[k]==c[k] for k in keys)
    rows=[]
    for i,(a,c) in enumerate(zip(reports["cpu"],reports["mlx-text"]),1):
        x,y=(np.load(out/p/str(i)/"waveform.npy",allow_pickle=False).astype(np.float64) for p in ("cpu","mlx-text"))
        nrms=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12)) if x.shape==y.shape and x.size else None
        placed={m for m,v in c["registered_providers"].items() if "MLXExecutionProvider" in v}
        ok=(match(a,c) and a["status"]==c["status"]=="PASS" and a["final_eos"] and c["final_eos"]
            and a["requested_provider"]=="cpu" and c["requested_provider"]=="mlx-text"
            and placed=={b.PROJ,b.DEC} and nrms is not None and np.isfinite(nrms) and nrms<=.02
            and a["resident_sessions_reused"]==c["resident_sessions_reused"]==(i>1))
        rows.append({"utterance":i,"pass":bool(ok),"nrms":nrms,"cpu_rtf":a["processing_rtf"],"mlx_rtf":c["processing_rtf"],
                     "cpu_stage_seconds":a["stage_seconds"],"mlx_stage_seconds":c["stage_seconds"],
                     "input_seconds":a["input_seconds"],"cpu_rss_mib":a["peak_process_rss_mib"],"mlx_rss_mib":c["peak_process_rss_mib"]})
    repeats={p:match(r[0],r[2]) and r[0]["waveform_sha256"]==r[2]["waveform_sha256"] for p,r in reports.items()}
    novel=all(r[0]["pcm_sha256"]!=r[1]["pcm_sha256"] and r[0]["input_seconds"]!=r[1]["input_seconds"] for r in reports.values())
    ok=all(r["pass"] for r in rows) and all(repeats.values()) and novel
    result={"pass":ok,"scope":"Hosted EOF speech, resident sessions; registration only; no physical or streaming speed claim",
            "novel_input_length":novel,"repeat_exact":repeats,"utterances":rows}
    (out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
    if not ok:raise RuntimeError("Resident speech parity or setup failed")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    f=s.add_parser("fixture");f.add_argument("source");f.add_argument("dest")
    r=s.add_parser("run");r.add_argument("model");r.add_argument("a");r.add_argument("b");r.add_argument("out");r.add_argument("provider",choices=("cpu","mlx-text"))
    c=s.add_parser("compare");c.add_argument("out")
    args=p.parse_args()
    if args.cmd=="fixture":fixture(args.source,args.dest)
    elif args.cmd=="run":run(args.model,args.a,args.b,args.out,args.provider)
    else:compare(args.out)
