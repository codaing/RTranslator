"""Complete S2ST A/B/A on one ARM64 runner, isolated persistent sessions.
Identical original model, inputs and cadence. Candidate replaces all 24 FFNs.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import onnxruntime as ort

def run(models,fixtures,out,library,mode):
    from boundary_mobile_runtime import load_models,run as translate
    models,fixtures,out=map(Path,(models,fixtures,out));out.mkdir(parents=True,exist_ok=True)
    real=ort.InferenceSession;loaded_decoder=0
    def session(path,*args,**kwargs):
        nonlocal loaded_decoder
        if Path(path).name=="decoder.cached-step.onnx":
            loaded_decoder+=1
            # Same no-retention decoder options in both profiles, matching
            # the direction of the best verified Pixel CPU configuration.
            o=args[0] if args else kwargs.get("sess_options")
            if o is None:raise ValueError("missing session options")
            o.enable_cpu_mem_arena=False;o.enable_mem_pattern=False
            o.add_session_config_entry("session.disable_prepacking","1")
            if mode=="native":
                o.register_custom_ops_library(str(Path(library).resolve()))
                path=str(models/"decoder.neon-ffn.onnx")
        return real(path,*args,**kwargs)
    ort.InferenceSession=session
    try:loaded=load_models(models)
    finally:ort.InferenceSession=real
    if loaded_decoder!=1:raise ValueError("decoder session not intercepted")
    manifest=json.loads((fixtures/"manifest.json").read_text())
    report={"mode":mode,"rows":[]}
    for c in manifest["cases"]:
        label=c["case"]
        if hashlib.sha256((fixtures/(label+".pcm")).read_bytes()).hexdigest()!=c["pcm_sha256"]:raise ValueError("PCM identity mismatch")
        data=translate(loaded,fixtures/(label+".fbank"),out/label)
        report["rows"].append({"case":label,"report":data})
        (out/"screen.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({"case":label,"mode":mode,"pass":data["pass"],"rtf":data["processing_rtf"]}),flush=True)

def compare(models,fixtures,out,library):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    runs={}
    for tag,mode in (("baseline-a","baseline"),("native","native"),("baseline-b","baseline")):
        d=out/tag;d.mkdir(exist_ok=True)
        with (d/"run.log").open("w") as log:
            p=subprocess.run([sys.executable,"-u",__file__,"run",str(models),str(fixtures),str(d),str(library),mode],stdout=log,stderr=subprocess.STDOUT,timeout=2400)
        f=d/"screen.json"
        runs[tag]={"exit":p.returncode,**(json.loads(f.read_text()) if f.exists() else {})}
    base=runs["baseline-a"];second=runs["baseline-b"];candidate=runs["native"]
    result={"scope":"ARM64 host full S2ST, no physical phone or accelerator placement claim","runs":{},"comparisons":[],"screen_pass":False}
    for tag,r in runs.items():
        rows=r.get("rows",[])
        result["runs"][tag]={"exit":r["exit"],"completed":sum(x["report"]["pass"] for x in rows),
             "processing_seconds":sum(x["report"]["processing_seconds"] for x in rows),
             "source_seconds":sum(x["report"]["input_seconds"] for x in rows),
             "decoder_seconds":sum(x["report"]["stage_seconds"]["decoder"] for x in rows),
             "peak_rss_mib":max((x["report"]["peak_rss_mib"] for x in rows),default=0)}
    if all(r["exit"]==0 and len(r.get("rows",[]))==6 for r in runs.values()):
        for a,b,c in zip(base["rows"],second["rows"],candidate["rows"]):
            if len({a["case"],b["case"],c["case"]})!=1:raise ValueError("case ordering differs")
            label=a["case"];rr=[x["report"] for x in (a,b,c)]
            waves=[np.load(out/tag/label/"waveform.npy",allow_pickle=False) for tag in ("baseline-a","baseline-b","native")]
            def signature(r):
                return [(u["frames"],u["decisions"],u["audio_samples"],u["unit_sha256"]) for u in r["updates"]]
            def error(x,y):
                if x.shape!=y.shape:return None
                return float(np.linalg.norm(x.astype(np.float64)-y.astype(np.float64))/max(np.linalg.norm(x.astype(np.float64)),1e-12))
            row={"case":label,"baseline_replay":rr[0]["token_ids"]==rr[1]["token_ids"] and signature(rr[0])==signature(rr[1]) and error(waves[0],waves[1])==0,
                 "tokens_exact":rr[0]["token_ids"]==rr[2]["token_ids"],"decisions_units_exact":signature(rr[0])==signature(rr[2]),
                 "waveform_nrms":error(waves[0],waves[2]),"all_complete":all(r["pass"] and r["final_eos"] for r in rr),
                 "input_exact":len({r["fbank_sha256"] for r in rr})==1,
                 "first_audio_exact":all(r["first_audio"] for r in rr) and len({(r["first_audio"]["source_seconds"],r["first_audio"]["before_eof"]) for r in rr})==1}
            result["comparisons"].append(row)
        a,b,c=[result["runs"][x] for x in ("baseline-a","baseline-b","native")]
        base_time=(a["processing_seconds"]+b["processing_seconds"])/2
        result["processing_ratio"]=c["processing_seconds"]/base_time
        result["decoder_ratio"]=c["decoder_seconds"]/((a["decoder_seconds"]+b["decoder_seconds"])/2)
        result["baseline_time_ratio"]=max(a["processing_seconds"],b["processing_seconds"])/min(a["processing_seconds"],b["processing_seconds"])
        result["screen_pass"]=bool(result["processing_ratio"]<=.75 and result["baseline_time_ratio"]<=1.15
             and c["peak_rss_mib"]<=max(a["peak_rss_mib"],b["peak_rss_mib"])*1.1
             and all(all(r[k] for k in ("baseline_replay","tokens_exact","decisions_units_exact","all_complete","input_exact","first_audio_exact"))
                     and r["waveform_nrms"] is not None and r["waveform_nrms"]<=.02 for r in result["comparisons"]))
    (out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
    if not result["screen_pass"]:raise RuntimeError("native FFN pipeline did not clear parity and speed gates")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("run","compare"))
    for k in ("models","fixtures","out","library"):p.add_argument(k)
    p.add_argument("mode",nargs="?",choices=("baseline","native"));a=p.parse_args()
    if a.phase=="run":run(a.models,a.fixtures,a.out,a.library,a.mode)
    else:compare(a.models,a.fixtures,a.out,a.library)
