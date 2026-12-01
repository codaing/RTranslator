"""Fresh disjoint-speaker paired fixtures with dataset utterance boundaries.
Oracle boundaries are diagnostic only, never a streaming segmentation rule.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import wave

DATASET="aiai-laboratory/feasibility-cn-en"
REVISION="e271559"
COUNT=6

def pcm16(raw):
    with wave.open(io.BytesIO(raw),"rb") as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getcomptype())!=(1,2,16000,"NONE"):
            raise ValueError("unexpected dataset audio format")
        return w.readframes(w.getnframes())

def main(out,archives):
    from huggingface_hub import HfApi,hf_hub_download
    import pyarrow.parquet as pq
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    api=HfApi();info=api.dataset_info(DATASET,revision=REVISION);revision=info.sha
    files=sorted(f.rfilename for f in info.siblings if f.rfilename.startswith("data/test-") and f.rfilename.endswith(".parquet"))
    if not files:raise RuntimeError("test parquet missing at pinned revision "+revision+"; available files: "+str([f.rfilename for f in info.siblings]))
    print("resolved dataset revision",revision,"test shards",files,flush=True)
    old=[]
    for archive in archives:
        a=json.loads(Path(archive).read_text())
        if a["dataset"]!=DATASET or a["revision"]!=revision or len(a["cases"])!=COUNT:raise ValueError("archived selection identity mismatch")
        old.extend(a["cases"])
    if len(old)!=2*COUNT:raise ValueError("require both previous manifests")
    pending={};used_speakers=set();seen=set();cases=[];skipped=0
    for name in files:
        path=hf_hub_download(DATASET,name,repo_type="dataset",revision=revision)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64,columns=["id","chinese","english","audio","client_id"]):
            for row in batch.to_pylist():
                uid,speaker=row["id"],row["client_id"]
                if not uid or not speaker or uid in seen or speaker in used_speakers or not (row["english"] or "").strip() or not (row["chinese"] or "").strip():continue
                seen.add(uid)
                raw=pcm16(row["audio"]["bytes"])
                if not 4*32000<=len(raw)<=9*32000:continue
                item={"id":uid,"chinese":row["chinese"],"english":row["english"],"pcm":raw}
                if speaker not in pending:
                    pending[speaker]=item;continue
                first=pending.pop(speaker)
                if first["chinese"]==item["chinese"]:
                    pending[speaker]=first;continue
                used_speakers.add(speaker)
                if skipped<len(old):
                    if [first["id"],uid]!=old[skipped]["ids"]:raise ValueError("original selection order mismatch")
                    skipped+=1;continue
                combined=first["pcm"]+bytes(9600)+item["pcm"]
                label=f"causal-{len(cases):02d}"
                (out/(label+".pcm")).write_bytes(combined)
                parts=[]
                for i,clip in enumerate((first,item)):
                    part=f"{label}-part{i+1}"
                    (out/(part+".pcm")).write_bytes(clip["pcm"])
                    parts.append({"label":part,"id":clip["id"],"source":clip["chinese"],"reference":clip["english"],
                                  "input_seconds":len(clip["pcm"])/32000,"pcm_sha256":hashlib.sha256(clip["pcm"]).hexdigest()})
                cases.append({"case":label,"ids":[first["id"],uid],
                    "source":first["chinese"]+" "+item["chinese"],"reference":first["english"]+" "+item["english"],
                    "parts":parts,"silence_seconds":0.3,"input_seconds":len(combined)/32000,"pcm_sha256":hashlib.sha256(combined).hexdigest()})
                if len(cases)==COUNT:break
            if len(cases)==COUNT:break
        if len(cases)==COUNT:break
    if skipped!=len(old) or len(cases)!=COUNT:raise RuntimeError("not enough distinct same-speaker pairs")
    (out/"manifest.json").write_text(json.dumps({"dataset":DATASET,"revision":revision,"split":"test","cases":cases},ensure_ascii=False,indent=2)+"\n")
    print("prepared",len(cases),"continuous fixtures",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out");p.add_argument("archives",nargs=2);a=p.parse_args();main(a.out,a.archives)
