"""Compare baseline and causal policy on fresh speaker pairs and isolated clips."""
import argparse
import hashlib
import json
from pathlib import Path
import traceback

def run(models,fixtures,out):
    from causal_boundary_runtime import load_models,run as translate
    fixtures,out=Path(fixtures),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((fixtures/"manifest.json").read_text())
    loaded=load_models(models)
    report={"scope":"fresh third speaker set, original 640ms cadence; only causal information used; no phone timing",
            "load_seconds":loaded[-1],"rows":[]}
    for i,c in enumerate(manifest["cases"]):
        # Individual clips are negative controls for intra-utterance resets.
        for item in [c]+c["parts"]:
            label=item.get("case",item.get("label"))
            raw=fixtures/(label+".pcm")
            if hashlib.sha256(raw.read_bytes()).hexdigest()!=item["pcm_sha256"]:raise ValueError("PCM hash mismatch")
            for mode in (("baseline","causal") if i%2==0 else ("causal","baseline")):
                row={"case":c["case"],"label":label,"kind":"pair" if item is c else "single",
                     "reference":item["reference"],"mode":mode}
                try:row["report"]=translate(loaded,fixtures/(label+".fbank"),raw,out/label/mode,mode)
                except Exception:row["error"]=traceback.format_exc()
                report["rows"].append(row)
                (out/"screen.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
                r=row.get("report",{})
                print(json.dumps({"label":label,"mode":mode,"pass":r.get("pass"),"rtf":r.get("processing_rtf"),
                                  "resets":r.get("reset_frames"),"error":row.get("error")}),flush=True)
    if any("report" not in r for r in report["rows"]):raise RuntimeError("one or more inference runs failed")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("models","fixtures","out"):p.add_argument(k)
    run(**vars(p.parse_args()))
