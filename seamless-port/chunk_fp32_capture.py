"""FP32 control for rejected untrained chunk masks.
Same exported original checkpoint, same Java fbank, no model quantization.
Capture full prefix outputs for a separate native decoder process.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

def counts(n):
    end=n&~1
    if end<192:raise ValueError("short fixture")
    return list(range(192,end,64))+[end]

def capture(model,fixtures,out,chunk):
    model,fixtures,out=map(Path,(model,fixtures,out));out.mkdir(parents=True,exist_ok=True)
    o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
    o.add_session_config_entry("session.intra_op.allow_spinning","0")
    s=ort.InferenceSession(str(model),o,providers=["CPUExecutionProvider"])
    manifest=json.loads((fixtures/"manifest.json").read_text())
    report={"scope":"FP32 ONNX original export, full prefix; no performance claim","chunk":chunk,"cases":[]}
    for c in manifest["cases"]:
        label=c["case"]
        if hashlib.sha256((fixtures/(label+".pcm")).read_bytes()).hexdigest()!=c["pcm_sha256"]:
            raise ValueError("PCM identity mismatch")
        f=np.fromfile(fixtures/(label+".fbank"),dtype="<f4").reshape(-1,80)
        arrays={};lengths=counts(len(f))
        for n in lengths:
            x=s.run(["encoded"],{"fbank":f[None,:n,:]})[0]
            if x.ndim!=3 or x.shape[0]!=1 or not np.isfinite(x).all():raise ValueError("invalid encoded output")
            arrays[str(n)]=x
        np.savez_compressed(out/(label+".npz"),**arrays)
        report["cases"].append({"case":label,"reference":c["reference"],"prefixes":lengths,
          "fbank_sha256":hashlib.sha256(f.tobytes()).hexdigest()})
        (out/"capture.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({"case":label,"chunk":chunk,"prefixes":lengths}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("model","fixtures","out"):p.add_argument(k)
    p.add_argument("--chunk",type=int,required=True);capture(**vars(p.parse_args()))
