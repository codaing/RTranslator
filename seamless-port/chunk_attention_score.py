"""Chunk attention quality and stable-state feasibility; no promotion."""
import argparse
import json
from pathlib import Path
from sacrebleu.metrics import CHRF,BLEU
from review_translations import decode_tokens

def run(fixtures,root,out):
    from seamless_communication.models.unity import load_unity_text_tokenizer
    tok=load_unity_text_tokenizer("seamless_streaming_unity")
    cases=json.loads(Path(fixtures).read_text())["cases"]
    chrf=CHRF();bleu=BLEU(effective_order=True)
    root=Path(root);results={}
    for chunk in (0,32,64):
        p=root/f"chunk-{chunk}"
        data=json.loads((p/"screen.json").read_text())
        audit=json.loads((p/"audit.json").read_text())
        if data["chunk"]!=chunk or len(data["rows"])!=len(cases) or len(audit["cases"])!=2*len(cases):
            raise ValueError("incomplete candidate")
        rows=[]
        for c in cases:
            d=next(x["report"] for x in data["rows"] if x["case"]==c["case"])
            text=decode_tokens(d["token_ids"],tok)
            rows.append({"case":c["case"],"text":text,"reference":c["reference"],"complete":d["pass"],
                         "chrf":chrf.sentence_score(text,[c["reference"]]).score,"first_audio":d["first_audio"],
                         "processing_seconds":d["processing_seconds"]})
        hyp=[r["text"] for r in rows];ref=[[r["reference"] for r in rows]]
        results[str(chunk)]={"chrf":chrf.corpus_score(hyp,ref).score,"bleu":bleu.corpus_score(hyp,ref).score,
                            "complete":sum(r["complete"] for r in rows),"rows":rows,
                            "max_completed_context_nrms":audit["max_completed_context_nrms"],
                            "max_completed_kv_nrms":audit["max_completed_kv_nrms"],"stable_screen":audit["stable_screen"]}
    base=results["0"]
    for c in ("32","64"):
        r=results[c];deltas=[]
        for a,b in zip(base["rows"],r["rows"]):
            f,g=a["first_audio"],b["first_audio"]
            deltas.append({"case":a["case"],"chrf_delta":b["chrf"]-a["chrf"],
                           "first_audio_delta":g["source_seconds"]-f["source_seconds"] if f and g else None,
                           "pre_eof_preserved":not (f or {}).get("before_eof") or bool((g or {}).get("before_eof"))})
        r["deltas"]=deltas
        r["quality_screen"]=bool(base["complete"]==len(cases) and r["complete"]==len(cases)
          and r["chrf"]>=base["chrf"]-2 and r["bleu"]>=base["bleu"]-2
          and all(d["chrf_delta"]>=-10 and d["first_audio_delta"] is not None and d["first_audio_delta"]<=1.28
                  and d["pre_eof_preserved"] for d in deltas))
        r["eligible_for_cache_prototype"]=r["quality_screen"] and r["stable_screen"]
    result={"scope":"archived regression set, full recomputation, not fresh or device performance; no cache or training",
            "results":results}
    Path(out).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
    if not any(results[c]["eligible_for_cache_prototype"] for c in ("32","64")):
        raise RuntimeError("no profile cleared both quality and inner state stability screens")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("fixtures","root","out"):p.add_argument(k)
    run(**vars(p.parse_args()))
