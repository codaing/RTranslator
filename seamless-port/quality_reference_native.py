"""FP32 upstream checkpoint controls, staged encoder then decoder.
Same real speech and prefix lengths as the Android-format pack. EOF text
only is not streaming; differences are not phone performance measurements.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def nrms(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    if a.shape!=b.shape:raise ValueError("shape mismatch")
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("nonfinite comparison")
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))

def first_difference(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return min(len(a),len(b)) if len(a)!=len(b) else None

def read_capture(root):
    return json.loads((root/"capture.json").read_text())

def encode(root,out):
    import torch
    from fairseq2.assets import asset_store
    from fairseq2.data.audio import WaveformToFbankConverter
    from seamless_communication.models.unity import load_unity_config,load_unity_model
    torch.set_num_threads(4)
    name="seamless_streaming_unity"
    config=load_unity_config(name)
    config.use_text_decoder=False
    config.use_text_encoder=False
    config.t2u_config=None
    card=asset_store.retrieve_card(name)
    card.field("model_config").set(config)
    model=load_unity_model(card,device=torch.device("cpu"),dtype=torch.float32).eval()
    converter=WaveformToFbankConverter(num_mel_bins=80,waveform_scale=32768,standardize=False,
                                      device=torch.device("cpu"),dtype=torch.float32)
    report=read_capture(root)
    for case in report["cases"]:
        label=case["case"]
        arrays={}
        with np.load(root/(label+".npz"),allow_pickle=False) as z,torch.inference_mode():
            java=z["java"]
            pcm=torch.from_numpy(z["pcm"].astype(np.float32)/32768).unsqueeze(0)
            fair=converter({"waveform":pcm,"sample_rate":16000})["fbank"].numpy()
            if java.shape!=fair.shape:raise ValueError("frontend frame shape mismatch: "+label)
            error=np.abs(java-fair)
            case["frontend"]={"mae":float(error.mean()),"p99_absolute":float(np.percentile(error,99)),
                              "max_absolute":float(error.max())}
            for row in case["prefixes"]:
                n=row["frames"];key=str(n)
                mobile=z["enc_"+key]
                j,_=model.encode_speech(torch.from_numpy(java[None,:n,:]),None)
                f,_=model.encode_speech(torch.from_numpy(fair[None,:n,:]),None)
                j=j.numpy();f=f.numpy()
                row["int8_vs_fp32_same_java_nrms"]=nrms(mobile,j)
                row["java_vs_fairseq_fp32_encoder_nrms"]=nrms(j,f)
                arrays["mobile_"+key]=mobile
                arrays["native_java_"+key]=j
                arrays["native_fairseq_"+key]=f
        np.savez_compressed(out/(label+".npz"),**arrays)
        print(json.dumps(case,ensure_ascii=False),flush=True)
    (out/"encoder.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")

def decode(root,out):
    import torch
    from fairseq2.nn.incremental_state import IncrementalStateBag
    from seamless_communication.models.monotonic_decoder import load_monotonic_decoder_model
    from seamless_communication.models.unity import load_unity_text_tokenizer
    from review_translations import decode_tokens
    from sacrebleu.metrics import BLEU,CHRF
    torch.set_num_threads(4)
    report=json.loads((root/"encoder.json").read_text())
    tokenizer=load_unity_text_tokenizer("seamless_streaming_unity")
    prefix=tokenizer.create_encoder(lang="eng",mode="target").prefix_indices.tolist()
    eos=tokenizer.vocab_info.eos_idx
    if prefix!=report["prefix"] or eos!=report["eos"]:raise ValueError("tokenizer identity mismatch")
    model=load_monotonic_decoder_model("seamless_streaming_monotonic_decoder",
        device=torch.device("cpu"),dtype=torch.float32).eval()

    @torch.inference_mode()
    def predict(encoded,ids,bag):
        chunk=torch.tensor([ids],dtype=torch.long)
        features,_,choose=model.decode(chunk,None,encoded,None,state_bag=bag)
        logits=model.project(features[:,-1:,:])
        if not torch.isfinite(logits).all() or not torch.isfinite(choose).all():
            raise ValueError("nonfinite decoder")
        return int(logits[0,-1].argmax().item()),float(choose[...,-1,-1].min().item())

    @torch.inference_mode()
    def greedy(encoded):
        bag=IncrementalStateBag(4096)
        ids=list(prefix)
        chunk=list(prefix)
        while True:
            tok,prob=predict(encoded,chunk,bag)
            if tok==eos:return ids,True
            if len(ids)-len(prefix)>=100:return ids,False
            bag.increment_step_nr(len(chunk))
            ids.append(tok)
            chunk=[tok]

    rows=[]
    modes=("mobile","native_java","native_fairseq")
    for case in report["cases"]:
        label=case["case"]
        old=case["archived_eof_tokens"]
        rows.append({"case":label,"mode":"port_eof","reference":case["reference"],
                     "tokens":old,"text":decode_tokens(old,tokenizer),"eos":True})
        with np.load(root/(label+".npz"),allow_pickle=False) as z:
            for row in case["prefixes"]:
                n=row["frames"]
                row["fp32_decoder_prefill"]={}
                for mode in modes:
                    x=torch.from_numpy(z[mode+"_"+str(n)])
                    token,prob=predict(x,prefix,IncrementalStateBag(4096))
                    row["fp32_decoder_prefill"][mode]={"token":token,"p_choose":prob,
                        "port_token_agrees":token==row["port_top_token"],
                        "port_read_write_agrees":(prob>=.5)==(row["port_p_choose"]>=.5)}
            n=case["prefixes"][-1]["frames"]
            for mode in modes:
                x=torch.from_numpy(z[mode+"_"+str(n)])
                ids,finished=greedy(x)
                rows.append({"case":label,"mode":mode,"reference":case["reference"],"tokens":ids,
                             "text":decode_tokens(ids,tokenizer),"eos":finished,
                             "first_token_difference_vs_port":first_difference(old,ids)})
        print(json.dumps({"case":label,"rows":[r for r in rows if r["case"]==label]},ensure_ascii=False),flush=True)
    chrf=CHRF();bleu=BLEU(effective_order=True)
    scores={}
    for mode in ("port_eof",)+modes:
        rr=[r for r in rows if r["mode"]==mode]
        hyp=[r["text"] for r in rr];refs=[[r["reference"] for r in rr]]
        scores[mode]={"chrf":chrf.corpus_score(hyp,refs).score,"bleu":bleu.corpus_score(hyp,refs).score,
                      "eos":sum(r["eos"] for r in rr)}
    report.update(scope="six prior paired contexts; upstream FP32 components, not full upstream agent or live streaming; no promotion",
                  scores=scores,rows=rows)
    (out/"reference-comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"scores":scores,"cases":report["cases"],"rows":rows},ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("encode","decode"));p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    (encode if a.phase=="encode" else decode)(a.root,a.out)
