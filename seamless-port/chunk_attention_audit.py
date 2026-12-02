"""Check actual completed-chunk drift on the changed encoder, not a cache.
Global dynamic activation quantization and the unmodified adaptor may still
invalidate reuse even with causal inner attention.
"""
import argparse
import json
import gc
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from encoder_cache_audit import attention_plan,expose,drift,future_mass

def run(model,fixtures,out,chunk):
    model,fixtures,out=Path(model),Path(fixtures),Path(out)
    m=onnx.load(str(model),load_external_data=False)
    plan=attention_plan(m,allow_chunk_mask=bool(chunk))
    selected=[plan[i] for i in (0,11,23)]
    temp=model.with_name(model.stem+".audit.onnx")
    onnx.save_model(expose(m,selected),str(temp))
    result={"scope":"instrumented CPU outputs; no cache execution or speed claim",
            "chunk_inner_frames":chunk,"cases":[]}
    try:
        o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
        manifest=json.loads((fixtures/"manifest.json").read_text())
        refs={}
        baseline=ort.InferenceSession(str(model),o,providers=["CPUExecutionProvider"])
        for case in manifest["cases"]:
            f=np.fromfile(fixtures/(case["case"]+".fbank"),dtype="<f4").reshape(-1,80)
            for n in (256,320,512,576):
                if n>len(f):raise ValueError("fixture shorter than audit prefix")
                refs[case["case"],n]=baseline.run(["encoded"],{"fbank":f[None,:n,:]})[0]
        del baseline;gc.collect()
        s=ort.InferenceSession(str(temp),o,providers=["CPUExecutionProvider"])
        names=["encoded"]+[l[k] for l in selected for k in ("q","kt","v","prob","context")]
        for case in manifest["cases"]:
            f=np.fromfile(fixtures/(case["case"]+".fbank"),dtype="<f4").reshape(-1,80)
            for before,after in ((256,320),(512,576)):
                if after>len(f):raise ValueError("fixture shorter than audit prefix")
                values=[]
                for n in (before,after):
                    value=dict(zip(names,s.run(names,{"fbank":f[None,:n,:]})))
                    ref=refs[case["case"],n]
                    if value["encoded"].shape!=ref.shape or not np.allclose(value["encoded"],ref,rtol=1e-4,atol=1e-5):
                        raise ValueError("instrumentation perturbed encoder output")
                    if not all(np.isfinite(v).all() for v in value.values()):raise ValueError("nonfinite output")
                    values.append(value)
                a,b=values;rows=[]
                for l in selected:
                    q0,q1=a[l["q"]],b[l["q"]]
                    if q0.shape[2]*2!=before or q1.shape[2]*2!=after:
                        raise ValueError("unexpected inner stride")
                    stable=(q0.shape[2]//chunk)*chunk if chunk else q0.shape[2]
                    if stable<=0:raise ValueError("no completed chunk")
                    row={"layer":l["layer"],"completed_rows":stable,
                         "future_mass":future_mass(b[l["prob"]],stable)}
                    for k,axis in (("q",2),("kt",3),("v",2),("context",2)):
                        sl=[slice(None)]*4;sl[axis]=slice(0,stable)
                        row[k]=drift(a[l[k]][tuple(sl)],b[l[k]],axis)
                    if chunk and row["future_mass"]["max_mass"]!=0.:
                        raise ValueError("masked attention leaks future keys")
                    rows.append(row)
                result["cases"].append({"case":case["case"],"before":before,"after":after,
                      "encoded":drift(a["encoded"],b["encoded"],1),"layers":rows})
                out.write_text(json.dumps(result,indent=2)+"\n")
                print(json.dumps({"case":case["case"],"before":before,"after":after,
                      "layer_context_nrms":[x["context"]["nrms"] for x in rows],
                      "layer_k_nrms":[x["kt"]["nrms"] for x in rows],
                      "encoded_nrms":result["cases"][-1]["encoded"]["nrms"]}),flush=True)
        result["max_completed_context_nrms"]=max(l["context"]["nrms"] for c in result["cases"] for l in c["layers"])
        result["max_completed_kv_nrms"]=max(l[k]["nrms"] for c in result["cases"] for l in c["layers"] for k in ("kt","v"))
        result["stable_screen"]=bool(chunk and max(result["max_completed_context_nrms"],result["max_completed_kv_nrms"])<=1e-4)
        out.write_text(json.dumps(result,indent=2)+"\n")
    finally:temp.unlink(missing_ok=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("model","fixtures","out"):p.add_argument(k)
    p.add_argument("--chunk",type=int,default=0);run(**vars(p.parse_args()))
