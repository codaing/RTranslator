"""Native FP32 monotonic decoder on captured FP32 encoder prefixes.
Same port-like greedy text commitment policy, not actual full SimulEval
agent or speech synthesis. No cross-mode cache or timing comparison.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sacrebleu.metrics import CHRF,BLEU
from review_translations import decode_tokens

def stream(prefixes,encoded,prefix,eos,predict,bag_factory):
    ids=list(prefix);first=None;events=[];finished_eos=False
    for n in prefixes:
        eof=n==prefixes[-1];bag=bag_factory();chunk=list(ids);written=[]
        for _ in range(101 if eof else 50):
            tok,p=predict(encoded(str(n)),chunk,bag)
            if tok==eos or (not eof and p<.5):break
            if len(ids)-len(prefix)>=100:raise RuntimeError("100-token context limit")
            bag.increment_step_nr(len(chunk));ids.append(tok);written.append(tok);chunk=[tok]
            if first is None:first={"source_seconds":n/100,"before_eof":not eof}
        events.append({"frames":n,"written":written,"stop_token":tok,"probability":p,"eof":eof})
        if eof:finished_eos=tok==eos
    return {"token_ids":ids,"eos":finished_eos,"first_text":first,"events":events}

def decode(root,out):
    import torch
    from fairseq2.nn.incremental_state import IncrementalStateBag
    from seamless_communication.models.monotonic_decoder import load_monotonic_decoder_model
    from seamless_communication.models.unity import load_unity_text_tokenizer
    torch.set_num_threads(4)
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True)
    tokenizer=load_unity_text_tokenizer("seamless_streaming_unity")
    prefix=tokenizer.create_encoder(lang="eng",mode="target").prefix_indices.tolist()
    eos=tokenizer.vocab_info.eos_idx
    model=load_monotonic_decoder_model("seamless_streaming_monotonic_decoder",device=torch.device("cpu"),dtype=torch.float32).eval()
    @torch.inference_mode()
    def predict(x,chunk,bag):
        features,_,choose=model.decode(torch.tensor([chunk],dtype=torch.long),None,x,None,state_bag=bag)
        logits=model.project(features[:,-1:,:])
        if not torch.isfinite(logits).all() or not torch.isfinite(choose).all():raise ValueError("nonfinite decoder")
        return int(logits[0,-1].argmax()),float(choose[...,-1,-1].min())
    chrf=CHRF();bleu=BLEU(effective_order=True);results={}
    for chunk in (0,32,64):
        p=root/f"chunk-{chunk}"
        capture=json.loads((p/"capture.json").read_text());audit=json.loads((p/"audit.json").read_text())
        if capture["chunk"]!=chunk or len(capture["cases"])!=6 or len(audit["cases"])!=12:raise ValueError("incomplete capture")
        if chunk and [(c["case"],c["prefixes"],c["fbank_sha256"]) for c in capture["cases"]]!=identity:
            raise ValueError("input identity differs")
        if not chunk:identity=[(c["case"],c["prefixes"],c["fbank_sha256"]) for c in capture["cases"]]
        rows=[]
        for c in capture["cases"]:
            with np.load(p/(c["case"]+".npz"),allow_pickle=False) as z:
                tensors={k:torch.from_numpy(z[k]) for k in z.files}
                for mode,ns in (("stream",c["prefixes"]),("eof",c["prefixes"][-1:])):
                    r=stream(ns,tensors.__getitem__,prefix,eos,predict,lambda:IncrementalStateBag(4096))
                    r.update(case=c["case"],mode=mode,reference=c["reference"],text=decode_tokens(r["token_ids"],tokenizer))
                    r["chrf"]=chrf.sentence_score(r["text"],[r["reference"]]).score
                    rows.append(r)
                    print(json.dumps({"chunk":chunk,**{k:v for k,v in r.items() if k!="events"}},ensure_ascii=False),flush=True)
        metrics={}
        for mode in ("stream","eof"):
            rr=[r for r in rows if r["mode"]==mode]
            hyp=[r["text"] for r in rr];refs=[[r["reference"] for r in rr]]
            metrics[mode]={"chrf":chrf.corpus_score(hyp,refs).score,"bleu":bleu.corpus_score(hyp,refs).score,
                "eos":sum(r["eos"] for r in rr),"pre_eof_text":sum(bool((r["first_text"] or {}).get("before_eof")) for r in rr)}
        layers={}
        for layer in (0,11,23):
            ll=[l for c in audit["cases"] for l in c["layers"] if l["layer"]==layer]
            layers[str(layer)]={k:max(l[k]["nrms"] for l in ll) for k in ("q","kt","v","context")}
        results[str(chunk)]={"metrics":metrics,"layer_drift":layers,"stable_screen":audit["stable_screen"],"rows":rows}
        if chunk:
            b=results["0"];r=results[str(chunk)]
            deltas=[]
            for a,v in zip(b["rows"],rows):
                if a["mode"]!="stream":continue
                f,g=a["first_text"],v["first_text"]
                deltas.append({"case":a["case"],"chrf_delta":v["chrf"]-a["chrf"],
                               "first_text_delta":g["source_seconds"]-f["source_seconds"] if f and g else None,
                               "pre_eof_preserved":not (f or {}).get("before_eof") or bool((g or {}).get("before_eof"))})
            r["stream_deltas"]=deltas
            a,v=b["metrics"]["stream"],metrics["stream"]
            r["quality_screen"]=bool(a["eos"]==v["eos"]==6 and v["chrf"]>=a["chrf"]-2 and v["bleu"]>=a["bleu"]-2
                 and all(d["chrf_delta"]>=-10 and d["first_text_delta"] is not None and d["first_text_delta"]<=1.28 and d["pre_eof_preserved"] for d in deltas))
        result={"scope":"FP32 encoder/decoder, same regression cases; text-only; no real-time or promotion claim","results":results}
        (out/"fp32-comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"results":{k:{n:v for n,v in r.items() if n!="rows"} for k,r in results.items()}},ensure_ascii=False),flush=True)
    if not any(results[k]["quality_screen"] and results[k]["stable_screen"] for k in ("32","64")):
        raise RuntimeError("neither FP32 mask clears the diagnostic gates")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root");p.add_argument("out");decode(**vars(p.parse_args()))
