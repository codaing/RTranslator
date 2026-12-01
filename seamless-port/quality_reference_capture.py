"""Capture real-speech boundaries of the unchanged validated mobile model.
No model packaging or speed comparison. Archived EOF tokens are reused.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def counts(n):
    n=n&~1
    if n<640:raise ValueError("fixture too short")
    return sorted(set((192,640,n)))

def main(models,fixtures,archive,out):
    import onnxruntime as ort
    from speech_smoke import IncrementalDecoder
    models,fixtures,archive,out=map(Path,(models,fixtures,archive,out))
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((fixtures/"manifest.json").read_text())
    if manifest!=json.loads((archive/"manifest.json").read_text()):
        raise ValueError("archive fixture manifest mismatch")
    old=json.loads((archive/"diagnostic.json").read_text())
    meta=json.loads((models/"tokenizer.json").read_text())
    layout=json.loads((models/"decoder.incremental.meta.json").read_text())
    def session(name):
        o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
        o.add_session_config_entry("session.intra_op.allow_spinning","0")
        return ort.InferenceSession(str(models/name),o,providers=["CPUExecutionProvider"])
    enc=session("encoder.int8.onnx")
    cases=[]
    for case in manifest["cases"]:
        label=case["case"]
        raw=np.fromfile(fixtures/(label+".pcm"),dtype="<i2")
        java=np.fromfile(fixtures/(label+".fbank"),dtype="<f4").reshape(-1,80)
        data=next(r["data"] for r in old["rows"] if r["case"]==label and r["mode"]=="eof")
        if not data.get("pass") or not data.get("final_eos"):
            raise ValueError("archived EOF did not complete: "+label)
        if digest(raw)!=case["pcm_sha256"] or digest(java)!=data["fbank_sha256"]:
            raise ValueError("archive input digest mismatch: "+label)
        ids=data["token_ids"]
        if ids[:len(meta["prefix"])]!=meta["prefix"]:raise ValueError("prefix mismatch")
        arrays={"pcm":raw,"java":java}
        rows=[]
        for count in counts(len(java)):
            x=enc.run(["encoded"],{"fbank":java[None,:count,:]})[0]
            if not np.isfinite(x).all():raise ValueError("nonfinite encoder")
            arrays["enc_"+str(count)]=x
            rows.append({"frames":count,"encoded_shape":list(x.shape),"encoded_sha256":digest(x)})
        np.savez_compressed(out/(label+".npz"),**arrays)
        cases.append({"case":label,"reference":case["reference"],"source":case["source"],
                      "archived_eof_tokens":ids,"prefixes":rows})
    del enc
    # Fresh decoder state for initial READ/WRITE prediction at selected real
    # source prefixes; no repeated autoregressive EOF inference.
    proj=session("decoder.source-projections.onnx")
    dec=session("decoder.cached-step.onnx")
    names=[o.name for o in proj.get_outputs()]
    for case in cases:
        with np.load(out/(case["case"]+".npz"),allow_pickle=False) as z:
            for row in case["prefixes"]:
                x=z["enc_"+str(row["frames"])]
                projected=dict(zip(names,proj.run(names,{"encoded":x})))
                state=IncrementalDecoder(dec,layout,x,projected)
                token,prob,feat=state.run(meta["prefix"],0)
                row.update(port_top_token=token,port_p_choose=prob)
                del state,projected
        if case["prefixes"][-1]["port_top_token"]!=case["archived_eof_tokens"][len(meta["prefix"])]:
            raise ValueError("archived EOF initial token mismatch: "+case["case"])
    report={"scope":"unchanged mobile INT8 encoder and projected FP16 decoder; selected prefixes, no speed claim",
            "prefix":meta["prefix"],"eos":meta["eos"],"cases":cases}
    (out/"capture.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("models","fixtures","archive","out"):p.add_argument(k)
    main(**vars(p.parse_args()))
