"""Pack original real decoder FFN into direct NNAPI dense layout.

Use the recorded source graph and captured activations, not synthetic weights.
Only accept a single sequential MatMul/Add/ReLU/MatMul/Add dependency (optional
floating casts). Compare the resulting FP32 computation with all retained
original FP16 outputs before publishing any hardware fixture.
"""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
import shutil

def pack(source,out):
    out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((source/"plan.json").read_text())
    with np.load(source/"weights.npz",allow_pickle=False) as f:
        const={n:f[k] for n,k in plan["constants"].items()}
    current=plan["input"];ops=[];weights=[];biases=[]
    for step in plan["steps"]:
        op=step["op"];args=step["inputs"]
        if op in ("Cast","Identity"):
            if args!=[current]:raise ValueError("unexpected cast dependency")
        elif op=="MatMul":
            if len(args)!=2 or args[0]!=current or args[1] not in const:raise ValueError("unexpected matmul")
            weights.append(const[args[1]]);ops.append(op)
        elif op=="Add":
            if len(args)!=2 or current not in args:raise ValueError("unexpected add")
            other=args[1] if args[0]==current else args[0]
            biases.append(const[other].reshape(-1));ops.append(op)
        elif op=="Relu":
            if args!=[current]:raise ValueError("unexpected relu")
            ops.append(op)
        else:raise ValueError("unhandled original op "+op)
        current=step["output"]
    if current!=plan["output"] or ops!=["MatMul","Add","Relu","MatMul","Add"]:
        raise ValueError("FFN structure does not match two biased dense layers with ReLU: "+repr(ops))
    w1,w2=weights;b1,b2=biases
    if (w1.shape,w2.shape,b1.shape,b2.shape)!=((1024,8192),(8192,1024),(8192,),(1024,)):
        raise ValueError("unexpected weight shapes")
    # NNAPI FULLY_CONNECTED uses [output,input] weights.
    with (out/"ffn.weights.bin").open("wb") as f:
        f.write(struct.pack("<4sII",b"FFW1",1024,8192))
        for v in (w1.T,b1,w2.T,b2):
            a=np.ascontiguousarray(v,dtype="<f2")
            if not np.isfinite(a).all():raise ValueError("FP16 weight overflow")
            f.write(a.tobytes())
    report=[]
    for m in (1,32):
        group=[c for c in plan["cases"] if c["rows"]==m]
        if not group:raise ValueError("missing real shape "+str(m))
        # At most 24 real calls per shape, spread over the whole recording.
        group=[group[i] for i in np.unique(np.linspace(0,len(group)-1,min(len(group),24),dtype=int))]
        xs=[];ys=[];errors=[]
        for c in group:
            with np.load(source/c["file"],allow_pickle=False) as f:x,y=f["x"],f["y"]
            if x.shape!=(m,1024) or y.shape!=x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("invalid source case")
            a=x.astype(np.float16)
            if not np.isfinite(a).all():raise ValueError("input FP16 overflow")
            pred=np.maximum(a.astype(np.float32)@w1+b1,0)@w2+b2
            nrms=float(np.linalg.norm(pred.astype(np.float64)-y)/max(np.linalg.norm(y.astype(np.float64)),1e-12))
            errors.append(nrms)
            if not np.isfinite(nrms) or nrms>.05:raise ValueError("real FFN lowering failed: "+str(nrms))
            xs.append(a);ys.append(y)
        with (out/f"ffn-m{m}.cases.bin").open("wb") as f:
            f.write(struct.pack("<4sII",b"FFC1",m,len(xs)))
            f.write(np.asarray(xs,dtype="<f2").tobytes())
            f.write(np.asarray(ys,dtype="<f4").tobytes())
        report.append({"rows":m,"cases":[c["file"] for c in group],"host_fp32_vs_original_nrms_max":max(errors)})
    (out/"manifest.json").write_text(json.dumps({"source_graph_sha256":plan["source_graph_sha256"],"original_steps":plan["steps"],
        "cases":report,"scope":"real layer-0 FFN; one recording; no full decoder or device performance claim"},indent=2)+"\n")
    shutil.copyfile(source/"MODEL-LICENSE.txt",out/"MODEL-LICENSE.txt")
    print(json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();pack(a.source,a.output)
