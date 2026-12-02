"""Compare actual offline prefix update output, not a live latency claim."""
import json
from pathlib import Path
import sys
import numpy as np
import benchmark as b

def compare(root):
    root=Path(root)
    a,c=[json.loads((root/p/"report.json").read_text()) for p in ("cpu","mlx-text")]
    keys=("model_manifest_sha256","pcm_sha256","input_seconds","ort","architecture","platform",
          "threads","schedule_frames","lifecycle","thread_pool_mode","token_sha256","unit_sha256","waveform_samples",\n          "committed_acoustic_units","acoustic_units")
    fields=("source_samples","frames","finished","new_audio_samples","new_token_ids","new_unit_ids","new_vocoder_unit_ids")
    def signature(r):
        return [[u[k] for k in fields] for u in r["prefix_timeline"]["updates"]]
    def complete(r):
        t=r["prefix_timeline"]["updates"]
        predicted=[x for u in t for x in u["new_unit_ids"]]
        vocoded=[x for u in t for x in u["new_vocoder_unit_ids"]]
        unit_hash=b.hashlib.sha256(np.asarray(predicted,dtype="<i8").tobytes()).hexdigest()
        return bool(t and t[-1]["finished"] and sum(u["new_audio_samples"] for u in t)==r["waveform_samples"]
                    and len(predicted)==r["predicted_acoustic_units"] and unit_hash==r["unit_sha256"]
                    and len(vocoded)==r["acoustic_units"]
                    and sum(len(u["new_token_ids"]) for u in t)==r["target_tokens"])
    x,y=[np.load(root/p/"waveform.npy",allow_pickle=False).astype(np.float64) for p in ("cpu","mlx-text")]
    nrms=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12)) if x.shape==y.shape and x.size else None
    matched=all(a[k]==c[k] for k in keys)
    update_match=signature(a)==signature(c)
    placement={m for m,v in c["registered_providers"].items() if "MLXExecutionProvider" in v}
    ok=(matched and update_match and all(complete(r) and r["status"]=="PASS" and r["final_eos"] and not r["trace"] for r in (a,c))
        and a["requested_provider"]=="cpu" and c["requested_provider"]=="mlx-text" and a["schedule_frames"]==256
        and placement=={b.PROJ,b.DEC} and nrms is not None and np.isfinite(nrms) and nrms<=.02)
    def summary(r):
        t=r["prefix_timeline"]
        return {"processing_rtf":r["processing_rtf"],"encoder_calls":r["encoder_calls"],"stage_seconds":r["stage_seconds"],
                "committed_acoustic_units":r["committed_acoustic_units"],"vocoder_acoustic_units":r["acoustic_units"],
                "first_audio":r["first_audio"],"peak_process_rss_mib":r["peak_process_rss_mib"],
                **{k:v for k,v in t.items() if k!="updates"},
                "update_timings":[{k:v for k,v in u.items() if k not in ("new_unit_ids","new_vocoder_unit_ids","new_token_ids")} for u in t["updates"]]}
    result={"pass":bool(ok),"matched":matched,"exact_update_outputs":update_match,"waveform_nrms":nrms,
            "scope":"Offline serial replay; estimated paced arrivals, not live output. Provider registration only.",
            "cpu":summary(a),"mlx":summary(c)}
    (root/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    if not ok:raise RuntimeError("Prefix completion, setup or speech parity failed")

if __name__=="__main__":compare(sys.argv[1])
