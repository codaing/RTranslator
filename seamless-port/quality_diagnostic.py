"""Compare diagnostic outputs against the archived baseline, not a speed trial."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from sacrebleu.metrics import BLEU, CHRF

def main(models,fixtures,prior,out,asr_model):
    fixtures,prior,out,asr_model=map(Path,(fixtures,prior,out,asr_model))
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((fixtures/"manifest.json").read_text())
    old=json.loads((prior/"fixture-manifest.json").read_text())
    if old!=manifest:raise ValueError("fixture manifest mismatch")
    previous=json.loads((prior/"comparison.json").read_text())
    rows=[]
    for case in manifest["cases"]:
        label=case["case"]
        oldrow=next(r for r in previous["rows"] if r["case"]==label and r["mode"]=="baseline")
        data=json.loads((prior/label/"baseline"/"report.json").read_text())
        rows.append({"case":label,"mode":"baseline","reference":case["reference"],
                     "hypothesis":oldrow["hypothesis"],"data":data,"exit":0})
        for mode in ("rollback","eof"):
            folder=out/label/mode
            folder.mkdir(parents=True,exist_ok=True)
            with (folder/"run.log").open("w") as log:
                result=subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("quality_diagnostic_runtime.py")),
                    models,str(fixtures/(label+".fbank")),str(folder),mode],stdout=log,stderr=subprocess.STDOUT,timeout=1200)
            p=folder/"report.json"
            d=json.loads(p.read_text()) if p.exists() else {}
            if d and d["fbank_sha256"]!=data["fbank_sha256"]:raise ValueError("filterbank mismatch "+label)
            rows.append({"case":label,"mode":mode,"reference":case["reference"],"data":d,"exit":result.returncode})
            (out/"progress.json").write_text(json.dumps(rows,indent=2)+"\n")
    import sherpa_onnx
    files={k:asr_model/v for k,v in {"encoder":"tiny.en-encoder.onnx","decoder":"tiny.en-decoder.onnx","tokens":"tiny.en-tokens.txt"}.items()}
    rec=sherpa_onnx.OfflineRecognizer.from_whisper(**{k:str(v) for k,v in files.items()},num_threads=4,provider="cpu")
    chrf=CHRF();bleu=BLEU(effective_order=True)
    for r in rows:
        if r["mode"]!="baseline":
            p=out/r["case"]/r["mode"]/"waveform.npy"
            r["hypothesis"]=""
            if p.is_file() and not r["exit"] and r["data"].get("pass"):
                pcm=np.load(p).astype(np.float32)
                if 0<len(pcm)<=29*16000:
                    stream=rec.create_stream()
                    stream.accept_waveform(16000,np.clip(pcm,-1,1))
                    rec.decode_stream(stream)
                    r["hypothesis"]=stream.result.text.strip()
                else:r["asr_error"]="outside single-window ASR limit"
        r["sentence_chrf"]=chrf.sentence_score(r["hypothesis"],[r["reference"]]).score
        r["rolled_back"]=sum(u.get("rolled_back",0) for u in r["data"].get("updates",[]))
    metrics={}
    for mode in ("baseline","rollback","eof"):
        rr=[r for r in rows if r["mode"]==mode]
        hyp=[r["hypothesis"] for r in rr];refs=[[r["reference"] for r in rr]]
        metrics[mode]={"asr_chrf":chrf.corpus_score(hyp,refs).score,"asr_bleu":bleu.corpus_score(hyp,refs).score,
                       "completed":sum(bool(r["hypothesis"]) for r in rr),"rolled_back":sum(r["rolled_back"] for r in rr)}
    report={"scope":"same previously inspected six contexts; diagnosis only, no speed comparison across runners, EOF not streaming",
            "metrics":metrics,"rows":rows}
    (out/"diagnostic.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"metrics":metrics,"cases":[{k:r[k] for k in ("case","mode","hypothesis","sentence_chrf","rolled_back")} for r in rows]},ensure_ascii=False),flush=True)
    if any(m["completed"]!=len(manifest["cases"]) for m in metrics.values()):raise RuntimeError("incomplete diagnostic")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("models","fixtures","prior","out","asr_model"):p.add_argument(k)
    main(**vars(p.parse_args()))
