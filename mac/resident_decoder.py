"""Resident-session text-only diagnostic. Not a speech or live streaming benchmark."""
import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np
import benchmark as b

def run(args):
    model=Path(args.model).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    verified=b.verify_model(model)
    pcm,pcm_hash=b.read_wav(args.wav)
    meta=json.loads((model/"tokenizer.json").read_text())
    dm=json.loads((model/"decoder.incremental.meta.json").read_text())
    features=b.filterbank(pcm)
    stage={"session_load":0.0,"session_release":0.0}
    # Use the same global pool / session options as the physical benchmark.
    args.lifecycle="persistent";args.threads=4;args.quiet=False
    args.trace=False;args.trace_models=();args.trace_first_calls=0
    args.compute_units="ALL"
    sessions=b.Sessions(model,args,out,stage)
    rows=[];token_hash=None
    try:
        enc,proj,dec=(sessions.open(n) for n in (b.ENC,b.PROJ,b.DEC))
        t=time.perf_counter()
        encoded=enc.run(["encoded"],{"fbank":features[None,:,:]})[0]
        encoder_seconds=time.perf_counter()-t;b.finite(encoded)
        names=[o.name for o in proj.get_outputs()]
        for repeat in range(3):
            t=time.perf_counter()
            projected=dict(zip(names,proj.run(names,{"encoded":encoded})))
            projection_seconds=time.perf_counter()-t
            tokens=list(meta["prefix"]);d=b.Decoder(dec,dm,encoded,projected)
            t=time.perf_counter();tok,prob=d.step(tokens,0);prefill=time.perf_counter()-t
            steps=[]
            for _ in range(101):
                if tok==meta["eos"]:break
                if len(tokens)-len(meta["prefix"])>=100:raise RuntimeError("Context limit")
                tokens.append(tok);t=time.perf_counter()
                tok,prob=d.step([tok],len(tokens)-1);steps.append(time.perf_counter()-t)
            if tok!=meta["eos"]:raise RuntimeError("No final EOS")
            h=b.token_hash(tokens)
            if token_hash is not None and h!=token_hash:raise RuntimeError("Resident replay token mismatch")
            token_hash=h
            row={"iteration":repeat+1,"projection_seconds":projection_seconds,"prefill_seconds":prefill,
                 "cached_step_seconds":sum(steps),"cached_step_median_seconds":statistics.median(steps),
                 "first_cached_step_seconds":steps[0],"cached_steps":len(steps),"token_sha256":h,
                 "peak_process_rss_mib":b.rss_peak()}
            rows.append(row);print(json.dumps(row),flush=True)
            del d,projected
        report={"scope":"Same encoded public fixture, fresh decoder state per repeat, resident sessions, text only, not RTF.",
                "provider":args.provider,"ort":b.ort.__version__,"model_manifest_sha256":verified,"pcm_sha256":pcm_hash,
                "threads":4,"token_sha256":token_hash,"encoder_seconds":encoder_seconds,
                "load_by_model":sessions.load_log,"registered_providers":sessions.placement,"iterations":rows}
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    finally:
        sessions.close_all()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True);p.add_argument("--wav",required=True);p.add_argument("--output",required=True)
    p.add_argument("--provider",choices=("mlx-text","mlx-decoder"),required=True)
    run(p.parse_args())
