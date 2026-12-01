"""Reference-relative fresh boundary screen; no deployable segmentation claim."""
import argparse
import json
from pathlib import Path
from sacrebleu.metrics import CHRF,BLEU
from review_translations import decode_tokens

def run(fixtures,mobile,native,out):
    from seamless_communication.models.unity import load_unity_text_tokenizer
    manifest=json.loads(Path(fixtures).read_text())["cases"]
    mobile=json.loads(Path(mobile).read_text())
    native=json.loads(Path(native).read_text())
    tokenizer=load_unity_text_tokenizer("seamless_streaming_unity")
    chrf=CHRF();bleu=BLEU(effective_order=True)
    rows=[]
    for case in manifest:
        label=case["case"]
        for engine,data in (("mobile",mobile),("native",native)):
            for mode in ("continuous","oracle"):
                r=next(x for x in data["rows"] if x["case"]==label and x["mode"]==mode)
                parts=[]
                for seg in r["segments"]:
                    if engine=="mobile":
                        d=seg.get("report",{})
                        text=decode_tokens(d["token_ids"],tokenizer) if d.get("token_ids") else ""
                        parts.append({"label":seg["label"],"reference":seg["reference"],"text":text,
                                      "complete":d.get("pass",False),"first_audio":d.get("first_audio"),
                                      "processing_seconds":d.get("processing_seconds"),"samples":d.get("samples")})
                    else:
                        parts.append({"label":seg["label"],"reference":seg["reference"],"text":seg["text"],
                                      "complete":seg["finished"],"first_text":seg["first_text"]})
                text=" ".join(p["text"] for p in parts).strip()
                for p in parts:p["chrf"]=chrf.sentence_score(p["text"],[p["reference"]]).score
                row={"case":label,"engine":engine,"mode":mode,"reference":case["reference"],"text":text,
                     "sentence_chrf":chrf.sentence_score(text,[case["reference"]]).score,"parts":parts,
                     "complete":all(p["complete"] for p in parts),"source_seconds":case["input_seconds"]}
                if engine=="mobile":
                    row["processing_seconds"]=sum(p["processing_seconds"] or 0 for p in parts)
                    row["processing_rtf"]=row["processing_seconds"]/row["source_seconds"]
                rows.append(row)
    summary={}
    for engine in ("mobile","native"):
        for mode in ("continuous","oracle"):
            rr=[r for r in rows if r["engine"]==engine and r["mode"]==mode]
            hyp=[r["text"] for r in rr];refs=[[r["reference"] for r in rr]]
            m={"chrf":chrf.corpus_score(hyp,refs).score,"bleu":bleu.corpus_score(hyp,refs).score,
               "complete":sum(r["complete"] for r in rr)}
            if engine=="mobile":
                m["processing_seconds"]=sum(r["processing_seconds"] for r in rr)
                m["processing_rtf"]=m["processing_seconds"]/sum(r["source_seconds"] for r in rr)
                m["pre_segment_eof_audio"]=sum(bool((p["first_audio"] or {}).get("before_eof")) for r in rr for p in r["parts"])
            summary[engine+"_"+mode]=m
    result={"scope":"fresh disjoint CoVoST2 speakers, synthetic concatenation; oracle boundary only; decoder text not ASR quality; native text agent not speed baseline",
            "metrics":summary,"mobile_peak_rss_mib":mobile["peak_rss_mib"],"rows":rows}
    Path(out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if any(m["complete"]!=len(manifest) for m in summary.values()):raise RuntimeError("incomplete comparisons")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("fixtures","mobile","native","out"):p.add_argument(k)
    run(**vars(p.parse_args()))
