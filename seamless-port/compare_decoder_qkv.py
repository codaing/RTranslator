"""Full speech parity and throughput screen, using unmodified smoke runner."""
import argparse
import json
import subprocess
import sys
import wave
from pathlib import Path
import numpy as np

def main(base,candidate,features,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    reports={}
    for label,folder in (("baseline",Path(base)),("fused",Path(candidate))):
        report=folder/"speech-smoke.json";report.unlink(missing_ok=True)
        with (out/(label+".log")).open("w") as log:
            run=subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("speech_smoke.py")),str(folder),str(features),str(out/(label+".wav")),"--source-projections","--threads","4"],stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        data=json.loads(report.read_text()) if report.exists() else {}
        (out/(label+".json")).write_text(json.dumps(data,indent=2)+"\n")
        reports[label]=(run.returncode,data)
    ca,a=reports["baseline"];cb,b=reports["fused"]
    r={"baseline_exit":ca,"candidate_exit":cb,"token_match":False,"decision_match":False,"duration_match":False,"waveform_nrms":None,"eligible":False}
    if ca==cb==0 and a.get("result")==b.get("result")=="PASS":
        r["token_match"]=a["token_ids"]==b["token_ids"]
        r["duration_match"]=a["output_seconds"]==b["output_seconds"]
        x,y=a["prefill_decisions"],b["prefill_decisions"]
        r["decision_match"]=len(x)==len(y) and all(i["token"]==j["token"] and (i["p_choose"]>=.5)==(j["p_choose"]>=.5) for i,j in zip(x,y))
        if r["duration_match"]:
            def pcm(label):
                with wave.open(str(out/(label+".wav")),"rb") as f:return np.frombuffer(f.readframes(f.getnframes()),"<i2").astype(np.float64)
            x,y=pcm("baseline"),pcm("fused")
            if x.shape==y.shape and x.size:r["waveform_nrms"]=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1))
        r["decoder_ratio"]=b["stage_seconds"]["decoder_seconds"]/a["stage_seconds"]["decoder_seconds"]
        r["processing_rtf_ratio"]=b["processing_real_time_factor"]/a["processing_real_time_factor"]
        r["eligible"]=bool(r["token_match"] and r["decision_match"] and r["duration_match"] and r["waveform_nrms"] is not None and r["waveform_nrms"]<=.02 and r["decoder_ratio"]<=.95 and r["processing_rtf_ratio"]<1)
    for label,(_,d) in reports.items():
        r[label]={k:d.get(k) for k in ("stage_seconds","processing_real_time_factor","max_rss_mib","first_audio")}
    (out/"comparison.json").write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r),flush=True)
    if not r["eligible"]:raise RuntimeError("QKV fusion failed strict speech parity or speed gate")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("base");p.add_argument("candidate");p.add_argument("features");p.add_argument("out")
    main(*vars(p.parse_args()).values())
