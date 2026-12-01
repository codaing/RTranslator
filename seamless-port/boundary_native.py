"""Run the pinned Meta SimulEval S2TT pipeline, not an imitation of its policy.
Text-only diagnostic, not a new app or a speed comparison to S2ST.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from boundary_screen import plan

def run(fixtures,out):
    from argparse import Namespace
    import torch
    from simuleval.data.segments import SpeechSegment
    from seamless_communication.streaming.agents.seamless_streaming_s2t import SeamlessStreamingS2TAgent
    torch.set_num_threads(4)
    config=Namespace(task="s2tt",device="cpu",dtype="fp32",fp16=False,
        unity_model_name="seamless_streaming_unity",monotonic_decoder_model_name="seamless_streaming_monotonic_decoder",
        sample_rate=16000,tgt_lang="eng",shift_size=10,window_size=25,feature_dim=80,denormalize=True,
        min_starting_wait_w2vbert=192,min_starting_wait=1,decision_threshold=.5,decision_method="min",
        p_choose_start_layer=0,block_ngrams=False,no_early_stop=True,max_len_a=0,max_len_b=100,
        max_consecutive_write=50)
    agent=SeamlessStreamingS2TAgent(config)
    fixtures,out=Path(fixtures),Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((fixtures/"manifest.json").read_text())
    report={"scope":"actual native FP32 Meta S2TT agent, 320ms transport; not S2ST or matched phone latency","rows":[]}
    def translate(path):
        agent.reset()
        pcm=np.fromfile(path,dtype="<i2").astype(np.float32)/32768
        pieces=[];first=None;events=[]
        def consume(result,consumed,eof):
            nonlocal first
            if not result.is_empty:
                if not isinstance(result.content,str):raise TypeError("unexpected S2TT content")
                chunk=result.content.replace(" ","")
                if chunk:
                    pieces.append(chunk)
                    if first is None:first={"source_seconds":consumed/16000,"before_eof":not eof}
                    events.append({"source_seconds":consumed/16000,"pieces":chunk,"eof":eof})
        for start in range(0,len(pcm),5120):
            end=min(len(pcm),start+5120)
            eof=end==len(pcm)
            result=agent.pushpop(SpeechSegment(content=pcm[start:end].tolist(),sample_rate=16000,tgt_lang="eng",finished=eof))
            consume(result,end,eof)
        for _ in range(256):
            if result.finished:break
            result=agent.pop()
            consume(result,len(pcm),True)
        else:raise RuntimeError("upstream did not finish")
        text="".join(pieces).replace("▁"," ").strip()
        return {"text":text,"first_text":first,"events":events,"finished":bool(result.finished)}
    for i,case in enumerate(manifest["cases"]):
        for mode,items in plan(case,i):
            row={"case":case["case"],"mode":mode,"segments":[]}
            for item in items:
                meta=case if item==case["case"] else next(p for p in case["parts"] if p["label"]==item)
                path=fixtures/(item+".pcm")
                if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["pcm_sha256"]:raise ValueError("PCM hash mismatch")
                result=translate(path)
                row["segments"].append({"label":item,"reference":meta["reference"],**result})
            report["rows"].append(row)
            (out/"native.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
            print(json.dumps(row,ensure_ascii=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("fixtures");p.add_argument("out");run(**vars(p.parse_args()))
