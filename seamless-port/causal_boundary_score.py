"""Score committed text and reset accounting; no acoustic or lecture-quality claim."""
import argparse
import json
from pathlib import Path
from sacrebleu.metrics import CHRF,BLEU
from review_translations import decode_tokens

def run(manifest,screen,out):
    from seamless_communication.models.unity import load_unity_text_tokenizer
    tokenizer=load_unity_text_tokenizer("seamless_streaming_unity")
    cases={x["case"]:x for x in json.loads(Path(manifest).read_text())["cases"]}
    data=json.loads(Path(screen).read_text());rows=[]
    expected={(label,mode) for c in cases.values() for label in [c["case"]]+[p["label"] for p in c["parts"]] for mode in ("baseline","causal")}
    actual=[(r["label"],r["mode"]) for r in data["rows"]]
    errors=[{k:r.get(k) for k in ("label","mode","error")} for r in data["rows"] if "report" not in r]
    if set(actual)!=expected or len(actual)!=len(expected) or errors:
        invalid={"status":"INVALID_INFERENCE","screen_pass":False,"expected_runs":len(expected),
                 "actual_runs":len(actual),"errors":errors,"missing":[list(x) for x in sorted(expected-set(actual))]}
        Path(out).write_text(json.dumps(invalid,indent=2)+"\n")
        print(json.dumps(invalid),flush=True)
        raise RuntimeError("incomplete inference; no valid comparative metrics")
    chrf=CHRF();bleu=BLEU(effective_order=True)
    for r in data["rows"]:
        d=r.get("report",{})
        texts=[decode_tokens(s["token_ids"],tokenizer) for s in d.get("segments",[])]
        text=" ".join(texts)
        reset=[x/100 for x in d.get("reset_frames",[])]
        # Offline annotation only: boundary lies anywhere in inserted gap,
        # with 640ms detection tolerance; not supplied to candidate.
        c=cases[r["case"]];boundary=c["parts"][0]["input_seconds"]
        near=[t for t in reset if boundary-.64<=t<=boundary+.3+.64] if r["kind"]=="pair" else []
        rows.append({k:v for k,v in r.items() if k!="report"}|{"text":text,"segment_texts":texts,
                    "chrf":chrf.sentence_score(text,[r["reference"]]).score,"complete":d.get("pass",False),
                    "reset_seconds":reset,"near_oracle_resets":near,"source_seconds":d.get("input_seconds"),
                    "processing_seconds":d.get("processing_seconds"),"peak_rss_mib":d.get("peak_rss_mib"),"waveform_sha256":d.get("waveform_sha256"),
                    "first_audio":next((s["first_audio"] for s in d.get("segments",[]) if s["first_audio"]),None)})
    summary={}
    for kind in ("pair","single"):
        for mode in ("baseline","causal"):
            rr=[r for r in rows if r["kind"]==kind and r["mode"]==mode]
            hyp=[r["text"] for r in rr];refs=[[r["reference"] for r in rr]]
            total=sum(r["processing_seconds"] or 0 for r in rr)
            duration=sum(r["source_seconds"] or 0 for r in rr)
            summary[kind+"_"+mode]={"chrf":chrf.corpus_score(hyp,refs).score,"bleu":bleu.corpus_score(hyp,refs).score,
                     "completed":sum(r["complete"] for r in rr),"count":len(rr),"processing_seconds":total,
                     "rtf":total/duration if duration else None,"reset_count":sum(len(r["reset_seconds"]) for r in rr),
                     "near_oracle_reset_count":sum(len(r["near_oracle_resets"]) for r in rr),
                     "peak_rss_mib":max((r["peak_rss_mib"] or 0 for r in rr),default=0)}
    pairs=[r for r in rows if r["kind"]=="pair" and r["mode"]=="causal"]
    base=summary["pair_baseline"];cand=summary["pair_causal"]
    deltas=[]
    for r in pairs:
        b=next(x for x in rows if x["label"]==r["label"] and x["mode"]=="baseline")
        f,g=b["first_audio"],r["first_audio"]
        deltas.append({"case":r["case"],"chrf_delta":r["chrf"]-b["chrf"],
                       "first_audio_delta":g["source_seconds"]-f["source_seconds"] if f and g else None})
    ratio=cand["rtf"]/base["rtf"] if cand["rtf"] and base["rtf"] else None
    gate=bool(ratio is not None and ratio<=.75 and all(m["completed"]==m["count"] for m in summary.values())
              and cand["chrf"]>=base["chrf"]-2 and cand["bleu"]>=base["bleu"]-2
              and all(not (next(x for x in rows if x["label"]==r["label"] and x["mode"]=="baseline")["first_audio"] or {}).get("before_eof") or (r["first_audio"] or {}).get("before_eof") for r in pairs)
              and all(d["chrf_delta"]>=-10 and d["first_audio_delta"] is not None and d["first_audio_delta"]<=1.28 for d in deltas)
              and cand["peak_rss_mib"]<=base["peak_rss_mib"]*1.1
              and summary["single_causal"]["reset_count"]==0
              and all(r["waveform_sha256"]==next(x for x in rows if x["label"]==r["label"] and x["mode"]=="baseline")["waveform_sha256"] for r in rows if r["kind"]=="single" and r["mode"]=="causal")
              and cand["reset_count"]==cand["near_oracle_reset_count"]
              and all(len(r["near_oracle_resets"])<=1 for r in pairs))
    result={"scope":"fresh third disjoint-speaker paired regression, synthetic gap, decoded text only; no promotion",
            "summary":summary,"pair_rtf_ratio":ratio,"case_deltas":deltas,"screen_pass":gate,"rows":rows}
    Path(out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if not gate:raise RuntimeError("causal screen failed")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("manifest","screen","out"):p.add_argument(k)
    run(**vars(p.parse_args()))
