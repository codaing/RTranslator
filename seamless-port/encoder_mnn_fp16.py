"""Whole dynamic-shape floating-point encoder backend feasibility.
FP16 MNN weight storage is not proof of native half arithmetic. No Android
changes, no TFLite staging, no additional INT8 quantization. Real speech only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
import numpy as np

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def nrms(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid encoder output")
    a,b=a.astype(np.float64),b.astype(np.float64)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))

def ort_session(path):
    import onnxruntime as ort
    o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
    o.add_session_config_entry("session.intra_op.allow_spinning","0")
    return ort.InferenceSession(str(path),o,providers=["CPUExecutionProvider"])

def prepare(fp32,capture,out):
    out.mkdir(parents=True,exist_ok=True)
    source=json.loads((capture/"capture.json").read_text())
    session=ort_session(fp32)
    rows=[]
    for case in source["cases"]:
        label=case["case"]
        with np.load(capture/(label+".npz"),allow_pickle=False) as z:
            java=z["java"]
            for row in case["prefixes"]:
                n=row["frames"]
                f=np.ascontiguousarray(java[None,:n,:],np.float32)
                old=z["enc_"+str(n)]
                if digest(old)!=row["encoded_sha256"]:raise ValueError("capture hash mismatch")
                y=session.run(["encoded"],{"fbank":f})[0]
                error=nrms(old,y)
                name=label+"-"+str(n)+".npz"
                np.savez_compressed(out/name,fbank=f,fp32=y,mobile=old)
                rows.append({"case":label,"frames":n,"file":name,"mobile_vs_fp32_nrms":error})
                print(json.dumps(rows[-1]),flush=True)
    (out/"fixtures.json").write_text(json.dumps({"cases":rows},indent=2)+"\n")

def measure(mode,model,fixtures,out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((fixtures/"fixtures.json").read_text())["cases"]
    start=time.perf_counter()
    if mode=="int8":
        session=ort_session(model)
        def infer(x):return session.run(["encoded"],{"fbank":x})[0]
    else:
        import MNN.nn as nn
        import MNN.expr as expr
        rt=nn.create_runtime_manager(({"backend":0,"numThread":4,"precision":mode},))
        module=nn.load_module_from_file(str(model),["fbank"],["encoded"],runtime_manager=rt)
        def infer(x):
            v=expr.const(np.ascontiguousarray(x,np.float32),list(x.shape),expr.NCHW,expr.float)
            y=module.onForward([v])
            if len(y)!=1:raise ValueError("unexpected MNN output count")
            return np.array(y[0].read(),copy=True)
    report={"mode":mode,"scope":"persistent whole encoder, host only; precision request is not placement evidence",
            "load_seconds":time.perf_counter()-start,"cases":[]}
    marker=out/(mode+".json")
    def save():marker.write_text(json.dumps(report,indent=2)+"\n")
    save()
    for row in manifest:
        with np.load(fixtures/row["file"],allow_pickle=False) as z:
            x,ref,old=z["fbank"],z["fp32"],z["mobile"]
            start=time.perf_counter();y=infer(x);first=time.perf_counter()-start
            initial_error=nrms(y,ref)
            times=[]
            for _ in range(3):
                start=time.perf_counter();y=infer(x);times.append(time.perf_counter()-start)
            error=nrms(y,ref)
            capture_error=nrms(y,old)
            if mode=="int8" and capture_error>1e-5:raise ValueError("INT8 replay differs from archived capture")
            item={**row,"first_shape_seconds":first,"warm_seconds":statistics.median(times),
                  "warm_samples":times,"fp32_nrms":error,"first_fp32_nrms":initial_error,
                  "mobile_nrms":capture_error,"encoded_sha256":digest(y)}
            np.save(out/(mode+"-"+row["file"].replace(".npz",".npy")),y)
            report["cases"].append(item);save()
            print(json.dumps(item),flush=True)
    report["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    report["complete"]=True
    save()

def summarize(models,fixtures,out):
    rows=json.loads((fixtures/"fixtures.json").read_text())["cases"]
    results={}
    for mode in ("int8","high","low"):
        model=models/"encoder.int8.onnx" if mode=="int8" else models/"encoder.fp16.mnn"
        with (out/(mode+".log")).open("w") as log:
            p=subprocess.run([sys.executable,"-u",__file__,"measure",mode,str(model),str(fixtures),str(out)],
                             stdout=log,stderr=subprocess.STDOUT,timeout=1500)
        marker=out/(mode+".json")
        r=json.loads(marker.read_text()) if marker.exists() else {}
        results[mode]={"exit":p.returncode,**r}
    base=results["int8"]
    if not base.get("complete") or base["exit"]:raise RuntimeError("baseline failed")
    for mode in ("high","low"):
        r=results[mode]
        if not r.get("complete") or r["exit"] or len(r["cases"])!=len(rows):
            r["screen_pass"]=False;continue
        r["warm_ratio"]=sum(x["warm_seconds"] for x in r["cases"])/sum(x["warm_seconds"] for x in base["cases"])
        r["first_shape_ratio"]=sum(x["first_shape_seconds"] for x in r["cases"])/sum(x["first_shape_seconds"] for x in base["cases"])
        r["max_fp32_nrms"]=max(max(x["fp32_nrms"],x["first_fp32_nrms"]) for x in r["cases"])
        r["screen_pass"]=bool(r["max_fp32_nrms"]<=.01 and r["warm_ratio"]<=.70 and r["first_shape_ratio"]<=.85)
    summary={"scope":"ARM64 host whole dynamic encoder; no Pixel, TPU, actual FP16 instruction or end-to-end speed claim",
             "results":results}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:{n:v for n,v in r.items() if n!="cases"} for k,r in results.items()}),flush=True)
    if not any(results[m].get("screen_pass") for m in ("high","low")):
        raise RuntimeError("no candidate passed numerical and stage speed gates")

if __name__=="__main__":
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest="phase",required=True)
    a=sp.add_parser("prepare")
    for k in ("fp32","capture","out"):a.add_argument(k,type=Path)
    a=sp.add_parser("measure");a.add_argument("mode",choices=("int8","high","low"))
    for k in ("model","fixtures","out"):a.add_argument(k,type=Path)
    a=sp.add_parser("screen")
    for k in ("models","fixtures","out"):a.add_argument(k,type=Path)
    a=p.parse_args()
    if a.phase=="prepare":prepare(a.fp32,a.capture,a.out)
    elif a.phase=="measure":measure(a.mode,a.model,a.fixtures,a.out)
    else:
        a.out.mkdir(parents=True,exist_ok=True);summarize(a.models,a.fixtures,a.out)
