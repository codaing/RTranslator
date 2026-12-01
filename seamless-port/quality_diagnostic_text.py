"""Decode actual committed text using the pinned upstream tokenizer, then compare ASR."""
import argparse
import json
from pathlib import Path
from review_translations import decode_tokens

def main(source,output):
    from seamless_communication.models.unity import load_unity_text_tokenizer
    from sacrebleu.metrics import BLEU, CHRF
    tokenizer=load_unity_text_tokenizer("seamless_streaming_unity")
    d=json.loads(Path(source).read_text())
    chrf=CHRF();bleu=BLEU(effective_order=True)
    rows=[]
    for r in d["rows"]:
        ids=r["data"].get("token_ids")
        text=decode_tokens(ids,tokenizer) if ids else ""
        rows.append({"case":r["case"],"mode":r["mode"],"reference":r["reference"],
                     "decoder_text":text,"speech_asr":r["hypothesis"],"rolled_back":r["rolled_back"],
                     "text_chrf":chrf.sentence_score(text,[r["reference"]]).score,
                     "asr_chrf":r["sentence_chrf"]})
    scores={}
    for mode in ("baseline","rollback","eof"):
        rr=[r for r in rows if r["mode"]==mode]
        hyp=[r["decoder_text"] for r in rr];refs=[[r["reference"] for r in rr]]
        scores[mode]={"text_chrf":chrf.corpus_score(hyp,refs).score,"text_bleu":bleu.corpus_score(hyp,refs).score,
                      "asr_chrf":d["metrics"][mode]["asr_chrf"],"asr_bleu":d["metrics"][mode]["asr_bleu"]}
    report={"scope":"text vs ASR diagnostic; ASR differences alone cannot identify synthesis errors","scores":scores,"rows":rows}
    Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("output");main(**vars(p.parse_args()))
