"""Run all cases in alternating order, then score generated speech via local ASR.

ASR-BLEU/chrF are noisy proxies. Never promote from this small exploratory
screen, even if the reference-relative speed/quality thresholds pass.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from sacrebleu.metrics import BLEU,CHRF

def main(models,fixtures,output,asr_model,candidate="adaptive"):
    fixtures,output,asr_model=map(Path,(fixtures,output,asr_model))
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((fixtures/"manifest.json").read_text())
    (output/"fixture-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    rows=[]
    for i,case in enumerate(manifest["cases"]):
        for mode in (("baseline",candidate) if i%2==0 else (candidate,"baseline")):
            folder=output/case["case"]/mode;folder.mkdir(parents=True,exist_ok=True)
            with (folder/"run.log").open("w") as log:
                result=subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("quality_schedule.py")),
                    str(models),str(fixtures/(case["case"]+".fbank")),str(folder),mode],stdout=log,stderr=subprocess.STDOUT,timeout=1200)
            p=folder/"report.json"
            data=json.loads(p.read_text()) if p.exists() else {}
            rows.append({"case":case["case"],"mode":mode,"exit":result.returncode,
                         "data":{k:v for k,v in data.items() if k not in ("updates","token_ids")}})
            (output/"progress.json").write_text(json.dumps(rows,indent=2)+"\n")
    # ASR happens after all timed translator subprocesses have exited.
    import sherpa_onnx
    files={k:asr_model/v for k,v in {"encoder":"tiny.en-encoder.onnx","decoder":"tiny.en-decoder.onnx","tokens":"tiny.en-tokens.txt"}.items()}
    recognizer=sherpa_onnx.OfflineRecognizer.from_whisper(**{k:str(v) for k,v in files.items()},num_threads=4,provider="cpu")
    chrf=CHRF();bleu=BLEU(effective_order=True)
    for row in rows:
        case=next(c for c in manifest["cases"] if c["case"]==row["case"])
        row["reference"]=case["reference"]
        folder=output/row["case"]/row["mode"]
        p=folder/"waveform.npy"
        if row["exit"] or not row["data"].get("pass") or not p.exists():
            row["hypothesis"]="";row["completed"]=False;continue
        pcm=np.load(p).astype(np.float32)
        if not 0<len(pcm)<=29*16000:raise RuntimeError("ASR fixture exceeds single-window budget")
        stream=recognizer.create_stream();stream.accept_waveform(16000,np.clip(pcm,-1,1))
        recognizer.decode_stream(stream)
        row["hypothesis"]=stream.result.text.strip()
        row["completed"]=bool(row["hypothesis"])
        row["sentence_chrf"]=chrf.sentence_score(row["hypothesis"],[row["reference"]]).score
    metrics={}
    for mode in ("baseline",candidate):
        rr=sorted((r for r in rows if r["mode"]==mode),key=lambda r:r["case"])
        hyp=[r["hypothesis"] for r in rr];ref=[r["reference"] for r in rr]
        metrics[mode]={"asr_chrf":chrf.corpus_score(hyp,[ref]).score,
            "asr_bleu":bleu.corpus_score(hyp,[ref]).score,
            "complete":sum(r["completed"] for r in rr),
            "before_eof":sum(bool((r["data"].get("first_audio") or {}).get("before_eof")) for r in rr),
            "processing_seconds":sum(r["data"].get("processing_seconds",0) for r in rr),
            "input_seconds":sum(r["data"].get("input_seconds",0) for r in rr),
            "max_peak_rss_mib":max(r["data"].get("peak_rss_mib",0) for r in rr)}
        m=metrics[mode];m["processing_rtf"]=m["processing_seconds"]/m["input_seconds"] if m["input_seconds"] else None
    a,b=metrics["baseline"],metrics[candidate]
    n=len(manifest["cases"])
    paired=[(next(r for r in rows if r["case"]==c["case"] and r["mode"]=="baseline"),
             next(r for r in rows if r["case"]==c["case"] and r["mode"]==candidate)) for c in manifest["cases"]]
    complete=a["complete"]==b["complete"]==n
    first_delay_ok=complete and all(
        (x["data"]["first_audio"]["source_seconds"]+1.28>=y["data"]["first_audio"]["source_seconds"])
        and (not x["data"]["first_audio"]["before_eof"] or y["data"]["first_audio"]["before_eof"]) for x,y in paired)
    worst_delta=min((y["sentence_chrf"]-x["sentence_chrf"] for x,y in paired),default=-100) if complete else None
    rtf_ratio=b["processing_rtf"]/a["processing_rtf"] if complete and a["processing_rtf"] else None
    screen=bool(complete and first_delay_ok and worst_delta>=-10 and b["asr_chrf"]>=a["asr_chrf"]-2
                and b["asr_bleu"]>=a["asr_bleu"]-2 and rtf_ratio<=.75
                and b["max_peak_rss_mib"]<=1.10*a["max_peak_rss_mib"])
    case_deltas=[]
    for x,y in paired:
        first_x=x["data"].get("first_audio") or {}
        first_y=y["data"].get("first_audio") or {}
        delay=(first_y["source_seconds"]-first_x["source_seconds"]
               if "source_seconds" in first_x and "source_seconds" in first_y else None)
        case_deltas.append({"case":x["case"],"source_first_audio_delta_seconds":delay,
            "sentence_chrf_delta":(y["sentence_chrf"]-x["sentence_chrf"] if x["completed"] and y["completed"] else None),
            "baseline_rtf":x["data"].get("processing_rtf"),"candidate_rtf":y["data"].get("processing_rtf"),
            "baseline_updates":x["data"].get("update_count"),"candidate_updates":y["data"].get("update_count"),
            "baseline_hypothesis":x["hypothesis"],"candidate_hypothesis":y["hypothesis"],"reference":x["reference"]})
    scope=("six previously inspected CoVoST2 paired contexts; regression, not independent hold-out"
           if candidate=="guarded" else "six CoVoST2 paired-utterance contexts")
    report={"scope":scope+"; ASR-based proxy, not lecture quality or device speed; no promotion",
        "candidate":candidate,"case_deltas":case_deltas,
        "metrics":metrics,"rows":rows,"rtf_ratio":rtf_ratio,"first_delay_ok":first_delay_ok,
        "worst_sentence_chrf_delta":worst_delta,"screen_pass":screen,
        "asr_model_sha256":{k:hashlib.file_digest(v.open("rb"),"sha256").hexdigest() for k,v in files.items()},
        "sacrebleu_signatures":{"BLEU":str(bleu.get_signature()),"chrF":str(chrf.get_signature())}}
    (output/"comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)
    if not screen:raise RuntimeError("candidate failed exploratory quality/latency/speed screen")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("models","fixtures","output","asr_model"):p.add_argument(k)
    p.add_argument("--candidate",choices=("adaptive","guarded"),default="adaptive")
    main(**vars(p.parse_args()))
