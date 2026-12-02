"""Full S2ST regression on the archived third speaker set.
Each profile retains its own original persistent model sessions. Full prefixes
are still recomputed; timing is diagnostic only, not a cache speed claim.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
import onnxruntime as ort
from boundary_mobile_runtime import load_models,run as translate

def run(models,fixtures,out,chunk):
    models,fixtures,out=Path(models),Path(fixtures),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    meta,layout,sessions,load=load_models(models)
    if chunk:
        del sessions[0];gc.collect()
        o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
        o.add_session_config_entry("session.intra_op.allow_spinning","0")
        o.add_session_config_entry("session.inter_op.allow_spinning","0")
        t=time.perf_counter()
        sessions.insert(0,ort.InferenceSession(str(models/f"encoder.chunk{chunk}.onnx"),o,providers=["CPUExecutionProvider"]))
        load+=time.perf_counter()-t
    loaded=(meta,layout,sessions,load)
    manifest=json.loads((fixtures/"manifest.json").read_text())
    report={"chunk":chunk,"scope":"full-prefix S2ST with changed attention; no incremental cache","rows":[]}
    for c in manifest["cases"]:
        label=c["case"]
        if hashlib.sha256((fixtures/(label+".pcm")).read_bytes()).hexdigest()!=c["pcm_sha256"]:
            raise ValueError("PCM identity mismatch")
        d=translate(loaded,fixtures/(label+".fbank"),out/label)
        report["rows"].append({"case":label,"report":d})
        (out/"screen.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({"case":label,"pass":d["pass"],"rtf":d["processing_rtf"]}),flush=True)
    if not all(x["report"]["pass"] for x in report["rows"]):raise RuntimeError("incomplete translation")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("models","fixtures","out"):p.add_argument(k)
    p.add_argument("--chunk",type=int,default=0);run(**vars(p.parse_args()))
