"""Persistent mobile S2ST processing comparison; no live timing or reset policy."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import traceback

def plan(case,index):
    whole=[case["case"]]
    split=[p["label"] for p in case["parts"]]
    return [("continuous",whole),("oracle",split)] if index%2==0 else [("oracle",split),("continuous",whole)]

def run(models,fixtures,out):
    from boundary_mobile_runtime import load_models,run as translate
    fixtures,out=Path(fixtures),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((fixtures/"manifest.json").read_text())
    loaded=load_models(models)
    report={"scope":"fresh test speakers; persistent mobile S2ST sessions, original cadence; oracle utterance boundaries only",
            "load_seconds":loaded[-1],"rows":[]}
    marker=out/"mobile.json"
    for i,case in enumerate(manifest["cases"]):
        for label,items in plan(case,i):
            row={"case":case["case"],"mode":label,"segments":[]}
            for item in items:
                meta=case if item==case["case"] else next(p for p in case["parts"] if p["label"]==item)
                raw=(fixtures/(item+".pcm")).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=meta["pcm_sha256"]:raise ValueError("PCM hash mismatch")
                try:
                    data=translate(loaded,fixtures/(item+".fbank"),out/item)
                    row["segments"].append({"label":item,"reference":meta["reference"],"report":data})
                except Exception:
                    row["segments"].append({"label":item,"reference":meta["reference"],"error":traceback.format_exc()})
            report["rows"].append(row)
            report["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
            marker.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
            print(json.dumps({"case":row["case"],"mode":label,
                              "segments":[{"label":s["label"],"pass":s.get("report",{}).get("pass"),
                                           "rtf":s.get("report",{}).get("processing_rtf"),"error":s.get("error")} for s in row["segments"]]}),flush=True)
    if any(not s.get("report",{}).get("pass") for r in report["rows"] for s in r["segments"]):
        raise RuntimeError("one or more mobile segments incomplete")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("models","fixtures","out"):p.add_argument(k)
    run(**vars(p.parse_args()))
