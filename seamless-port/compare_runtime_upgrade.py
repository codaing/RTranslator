"""Same-machine ABBA runtime comparison, unchanged projected model.

No Android dependency change. Strict streaming output and completion gates.
Encoder hashes are reported separately because new kernels can change
intermediate rounding without changing accepted tokens or acoustic units.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import numpy as np

def parity(a,b,x,y):
    def decisions(d):
        return [{k:v for k,v in row.items() if k!="encoded_sha256"} for row in d["updates"]]
    nrms=None
    if x.shape==y.shape and x.size and np.isfinite(x).all() and np.isfinite(y).all():
        x=x.astype(np.float64);y=y.astype(np.float64)
        nrms=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12))
    result={"same_input":a["fbank_sha256"]==b["fbank_sha256"],
            "exact_tokens":a["token_ids"]==b["token_ids"],
            "exact_decisions_units_and_samples":decisions(a)==decisions(b),
            "exact_encoder_hashes":[r["encoded_sha256"] for r in a["updates"]]==[r["encoded_sha256"] for r in b["updates"]],
            "exact_sample_count":a["samples"]==b["samples"],
            "both_complete":bool(a["pass"] and b["pass"] and a["final_eos"] and b["final_eos"] and a["first_audio"]["before_eof"] and b["first_audio"]["before_eof"]),
            "waveform_nrms":nrms}
    result["pass"]=all(result[k] for k in ("same_input","exact_tokens","exact_decisions_units_and_samples","exact_sample_count","both_complete")) and nrms is not None and nrms<=.02
    return result

def main(directory,fbank,output,old_python,new_python):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    runners={"1.30.0":old_python,"1.32.0":new_python}
    reports=[];raw=[]
    for i,version in enumerate(("1.30.0","1.32.0","1.32.0","1.30.0")):
        exe=runners[version];folder=out/f"{i}-{version}";folder.mkdir(exist_ok=True)
        actual=subprocess.check_output([exe,"-c","import onnxruntime as o;print(o.__version__)"],text=True).strip()
        if actual!=version:raise RuntimeError(f"expected {version}, got {actual}")
        with (folder/"run.log").open("w") as log:
            p=subprocess.run([exe,"-u",str(Path(__file__).with_name("overlap_streaming.py")),"run",str(directory),str(fbank),str(folder),"serial","4","4"],stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        path=folder/"report.json"
        d=json.loads(path.read_text()) if path.exists() else {}
        reports.append({"version":version,"exit":p.returncode,**{k:v for k,v in d.items() if k not in ("token_ids","updates")}})
        raw.append((d,np.load(folder/"waveform.npy") if (folder/"waveform.npy").exists() else None))
        print(json.dumps(reports[-1]),flush=True)
    result={"runs":reports,"eligible":False}
    if all(r["exit"]==0 and r.get("pass") for r in reports):
        result["parity"]=[parity(raw[0][0],d,raw[0][1],x) for d,x in raw[1:]]
        median=lambda version,key:statistics.median(r[key] for r in reports if r["version"]==version)
        result["median_processing_rtf"]={v:median(v,"processing_rtf") for v in runners}
        result["median_peak_rss_mib"]={v:median(v,"peak_rss_mib") for v in runners}
        result["rtf_ratio"]=median("1.32.0","processing_rtf")/median("1.30.0","processing_rtf")
        result["rss_ratio"]=median("1.32.0","peak_rss_mib")/median("1.30.0","peak_rss_mib")
        result["eligible"]=bool(all(x["pass"] for x in result["parity"]) and result["rtf_ratio"]<=.90 and result["rss_ratio"]<=1.10)
    (out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
    if not result["eligible"]:raise RuntimeError("runtime upgrade did not pass promotion screen")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("directory","fbank","output","old_python","new_python"):p.add_argument(name)
    main(**vars(p.parse_args()))
