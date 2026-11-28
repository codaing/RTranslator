"""Static full-encoder TFLite conversion input and host numerical screen.

This is a feasibility test, NOT a streaming model or a TPU placement result.
Input is the original fbank layout, not a padded or cropped version of the
user's recording. The public fixture is a separate recording. Fixed shapes
are deliberate; never substitute this graph for arbitrary-length encoding.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import time
import numpy as np

def prepare(features, out, frames):
    out.mkdir(parents=True, exist_ok=True)
    raw=np.fromfile(features,dtype="<f4").reshape(-1,80)
    if frames<192 or frames%2 or len(raw)<frames+2 or not np.isfinite(raw).all():
        raise ValueError("need finite real speech with more than the requested even frame count")
    # Distinct, overlapping windows; not independent held-out speech.
    starts=np.unique(np.linspace(0,len(raw)-frames,9,dtype=int))
    if len(starts)<3: raise ValueError("insufficient distinct calibration windows")
    np.save(out/"calibration.npy",np.stack([raw[i:i+frames] for i in starts[:-1]]).astype(np.float32))
    np.save(out/"test.npy",raw[None,starts[-1]:starts[-1]+frames,:].astype(np.float32))
    print("calibration starts:",starts[:-1].tolist(),"test start:",int(starts[-1]),flush=True)

def reference(onnx_path, out):
    import onnxruntime as ort
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
    s=ort.InferenceSession(str(onnx_path),opt,providers=["CPUExecutionProvider"])
    x=np.load(out/"test.npy")
    start=time.perf_counter()
    y=s.run(["encoded"],{"fbank":x})[0]
    if not np.isfinite(y).all():raise ValueError("nonfinite encoder reference")
    np.save(out/"reference.npy",y)
    print("FP32 reference",x.shape,y.shape,"seconds",time.perf_counter()-start,flush=True)

def screen(directory, out):
    import tensorflow as tf
    x=np.load(out/"test.npy");ref=np.load(out/"reference.npy")
    reports=[]
    for model in sorted(directory.glob("*.tflite")):
        if "integer" not in model.name and "int8" not in model.name:continue
        row={"file":model.name,"bytes":model.stat().st_size}
        try:
            it=tf.lite.Interpreter(model_path=str(model),num_threads=4,
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            it.allocate_tensors()
            inputs=it.get_input_details();outputs=it.get_output_details()
            if len(inputs)!=1 or len(outputs)!=1:raise ValueError("unexpected input/output count")
            a,b=inputs[0],outputs[0]
            row.update(input_shape=a["shape"].tolist(),output_shape=b["shape"].tolist(),
                       input_dtype=str(a["dtype"]),output_dtype=str(b["dtype"]))
            ops=collections.Counter(n["op_name"] for n in it._get_ops_details())
            row["operators"]=dict(ops)
            if any(n.startswith("Flex") or n=="CUSTOM" for n in ops):raise ValueError("requires nonbuiltin ops")
            if tuple(a["shape"])!=x.shape or tuple(b["shape"])!=ref.shape:raise ValueError("input/output layout mismatch")
            if a["dtype"]!=np.int8 or b["dtype"]!=np.int8:raise ValueError("not signed INT8 I/O")
            si,zi=a["quantization"];so,zo=b["quantization"]
            if si<=0 or so<=0:raise ValueError("invalid quantization scales")
            unbounded=np.rint(x/si)+zi
            q=np.clip(unbounded,-128,127).astype(np.int8)
            row["input_saturation_fraction"]=float(np.mean((unbounded< -128)|(unbounded>127)))
            it.set_tensor(a["index"],q);it.invoke()
            start=time.perf_counter();it.invoke();row["host_cpu_seconds"]=time.perf_counter()-start
            raw=it.get_tensor(b["index"])
            got=(raw.astype(np.float32)-zo)*so
            d=got.astype(np.float64)-ref.astype(np.float64)
            row["nrms"]=float(np.linalg.norm(d)/max(np.linalg.norm(ref.astype(np.float64)),1e-12))
            row["max_abs"]=float(np.max(np.abs(d)))
            row["input_quantization"]=[float(si),int(zi)]
            row["output_quantization"]=[float(so),int(zo)]
            row["host_screen_pass"]=bool(np.isfinite(got).all() and row["nrms"]<=0.05)
            if row["host_screen_pass"]:
                # Only passed variants get actual device fixtures. Raw parity
                # and full hardware delegation must be checked on the phone.
                stem=model.stem
                (out/(stem+".input.bin")).write_bytes(q.tobytes())
                (out/(stem+".cpu-output.bin")).write_bytes(raw.tobytes())
                import shutil
                shutil.copyfile(model,out/model.name)
                digest=hashlib.sha256()
                with (out/model.name).open("rb") as stream:
                    for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
                row["sha256"]=digest.hexdigest()
        except Exception as e:
            row["error"]=repr(e);row["host_screen_pass"]=False
        reports.append(row);print(json.dumps(row),flush=True)
    (out/"encoder-tflite-report.json").write_text(json.dumps({"scope":"overlapping public fixture; FP32 ONNX reference; no TPU or translation parity claim","variants":reports},indent=2)+"\n")
    if not any(r["host_screen_pass"] for r in reports):raise RuntimeError("No full encoder TFLite candidate passed host screen")

if __name__=="__main__":
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("prepare");a.add_argument("features",type=Path);a.add_argument("out",type=Path);a.add_argument("--frames",type=int,default=1332)
    a=s.add_parser("reference");a.add_argument("onnx",type=Path);a.add_argument("out",type=Path)
    a=s.add_parser("screen");a.add_argument("directory",type=Path);a.add_argument("out",type=Path)
    a=p.parse_args()
    if a.cmd=="prepare":prepare(a.features,a.out,a.frames)
    elif a.cmd=="reference":reference(a.onnx,a.out)
    else:screen(a.directory,a.out)
