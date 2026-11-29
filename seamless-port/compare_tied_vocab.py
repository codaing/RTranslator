"""Isolated full-vocabulary tied INT8 candidate comparison."""
import json,subprocess,sys
from pathlib import Path
import wave
import numpy as np

def main(source,candidate,fbank,output,source_projections=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reports={}
    for label,folder in (("full",Path(source)),("tied8",Path(candidate))):
        p=folder/"speech-smoke.json";p.unlink(missing_ok=True)
        with (output/(label+".log")).open("w") as log:
            command=[sys.executable,"-u",str(Path(__file__).with_name("speech_smoke.py")),
                str(folder),fbank,str(output/(label+".wav"))]
            if source_projections:command.append("--source-projections")
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        data=json.loads(p.read_text()) if p.exists() else {}
        if data:(output/(label+".json")).write_text(json.dumps(data,indent=2)+"\n")
        reports[label]={"exit":result.returncode,"data":data}
    a,b=(reports[k]["data"] for k in ("full","tied8"))
    retained=set(range(len(json.loads((Path(candidate)/"tokenizer.json").read_text())["table"])))
    result={"full_pass":reports["full"]["exit"]==0 and a.get("result")=="PASS",
        "tied8_pass":reports["tied8"]["exit"]==0 and b.get("result")=="PASS",
        "reference_tokens_covered":bool(a and set(a["token_ids"]).issubset(retained)),
        "token_match":bool(a and b and a["token_ids"]==b["token_ids"]),
        "duration_match":bool(a and b and a["output_seconds"]==b["output_seconds"]),
        "decision_match":False,"waveform_nrms":None}
    if a and b:
        x,y=a["prefill_decisions"],b["prefill_decisions"]
        result["decision_match"]=len(x)==len(y) and all(
            i["token"]==j["token"] and (i["p_choose"]>=.5)==(j["p_choose"]>=.5)
            for i,j in zip(x,y))
    if result["duration_match"]:
        with wave.open(str(output/"full.wav"),"rb") as w:x=np.frombuffer(w.readframes(w.getnframes()),"<i2").astype(np.float64)
        with wave.open(str(output/"tied8.wav"),"rb") as w:y=np.frombuffer(w.readframes(w.getnframes()),"<i2").astype(np.float64)
        if x.shape==y.shape and x.size:result["waveform_nrms"]=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1))
    result["parity"]="PASS" if all(result[k] for k in ("full_pass","tied8_pass","reference_tokens_covered","token_match","duration_match","decision_match")) and result["waveform_nrms"] is not None and result["waveform_nrms"]<=.02 else "FAIL"
    if a and b and a.get("stage_seconds") and b.get("stage_seconds"):
        baseline_decoder=a["stage_seconds"].get("decoder_seconds",0)
        candidate_decoder=b["stage_seconds"].get("decoder_seconds",0)
        result["decoder_time_ratio"]=candidate_decoder/baseline_decoder if baseline_decoder>0 else None
        result["overall_rtf_ratio"]=b.get("processing_real_time_factor",0)/max(a.get("processing_real_time_factor",0),1e-12)
    for label,d in (("full",a),("tied8",b)):
        result[label]={k:d.get(k) for k in ("real_time_factor","max_rss_mib","stage_seconds","first_audio")}
    (output/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
    if result["parity"]!="PASS":raise RuntimeError("tied INT8 candidate did not preserve baseline speech behavior")
    (Path(candidate)/"tied8.validated.json").write_text(json.dumps(result,indent=2)+"\n")
    import hashlib
    def digest(path):
        h=hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
        return h.hexdigest()
    files=sorted(p for p in Path(candidate).iterdir() if p.is_file() and p.name!="sha256.json")
    (Path(candidate)/"sha256.json").write_text(json.dumps({p.name:digest(p) for p in files},indent=2)+"\n")

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("source");p.add_argument("candidate");p.add_argument("fbank");p.add_argument("output")
    p.add_argument("--source-projections",action="store_true")
    a=p.parse_args()
    main(a.source,a.candidate,a.fbank,a.output,a.source_projections)
