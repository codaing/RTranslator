"""Compare actual offline prefix update output, not a live latency claim."""
import json
from pathlib import Path
import sys
import numpy as np
import benchmark as b

def prefix_boundary_diagnostic(cpu_path,mlx_path):
    with np.load(cpu_path,allow_pickle=False) as a, np.load(mlx_path,allow_pickle=False) as b:
        x=a["features"].astype(np.float64);y=b["features"].astype(np.float64)
        ids_a=a["unit_ids"];ids_b=b["unit_ids"]
        row_nrms=(np.linalg.norm(x[0]-y[0],axis=-1)/
                  np.maximum(np.linalg.norm(x[0],axis=-1),1e-12)) if x.shape==y.shape else None
        mismatch=np.flatnonzero(ids_a!=ids_b) if ids_a.shape==ids_b.shape else np.array([],dtype=np.int64)
        details=[]
        def feature_row(data,index):
            if row_nrms is None:return None,None,None
            durations=np.asarray(data["durations"]).reshape(-1)
            char_lens=np.asarray(data["char_lens"]).reshape(-1)
            offset=int(data["duration_offset"])
            char_index=int(np.searchsorted(np.cumsum(durations),offset+int(index),side="right"))
            row=int(np.searchsorted(np.cumsum(char_lens),char_index,side="right"))
            return char_index,row,(float(row_nrms[row]) if row<len(row_nrms) else None)
        for i in mismatch:
            cpu_char,cpu_row,cpu_row_error=feature_row(a,i)
            mlx_char,mlx_row,mlx_row_error=feature_row(b,i)
            details.append({"index":int(i),"cpu_unit":int(ids_a[i]),"mlx_unit":int(ids_b[i]),
                            "cpu_top1_id":int(a["top1_ids"][i]),"mlx_top1_id":int(b["top1_ids"][i]),
                            "cpu_top1_value":float(a["top1_values"][i]),"cpu_top2_id":int(a["top2_ids"][i]),
                            "cpu_top2_value":float(a["top2_values"][i]),
                            "mlx_top1_value":float(b["top1_values"][i]),"mlx_top2_id":int(b["top2_ids"][i]),
                            "mlx_top2_value":float(b["top2_values"][i]),
                            "cpu_margin":float(a["top1_values"][i]-a["top2_values"][i]),
                            "mlx_margin":float(b["top1_values"][i]-b["top2_values"][i]),
                            "cpu_character_index":cpu_char,"mlx_character_index":mlx_char,\n                            "cpu_feature_row":cpu_row,"mlx_feature_row":mlx_row,
                            "feature_row_nrms_cpu_mapping":cpu_row_error,
                            "feature_row_nrms_mlx_mapping":mlx_row_error})
        nrms=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12)) if x.shape==y.shape and x.size else None
        return {"feature_shape_cpu":list(x.shape),"feature_shape_mlx":list(y.shape),
                "feature_nrms":nrms,"feature_max_abs":float(np.max(np.abs(x-y))) if x.shape==y.shape and x.size else None,
                "feature_row_nrms_max":float(np.max(row_nrms)) if row_nrms is not None and row_nrms.size else None,
                "chars_exact":bool(np.array_equal(a["chars"],b["chars"])),
                "char_lens_exact":bool(np.array_equal(a["char_lens"],b["char_lens"])),
                "durations_exact":bool(np.array_equal(a["durations"],b["durations"])),
                "unit_ids_exact":bool(np.array_equal(ids_a,ids_b)),
                "unit_id_mismatches":details}

def compare(root):
    root=Path(root)
    a,c=[json.loads((root/p/"report.json").read_text()) for p in ("cpu","mlx-text")]
    keys=("model_manifest_sha256","pcm_sha256","input_seconds","ort","architecture","platform",
          "threads","schedule_frames","lifecycle","thread_pool_mode","token_sha256","unit_sha256","waveform_samples",
          "committed_acoustic_units","acoustic_units")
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
    boundary=prefix_boundary_diagnostic(root/"cpu"/"prefix-fixture.npz",root/"mlx-text"/"prefix-fixture.npz")
    result={"pass":bool(ok),"matched":matched,"exact_update_outputs":update_match,"waveform_nrms":nrms,
            "final_prefix_unit_boundary":boundary,
            "scope":"Offline serial replay; estimated paced arrivals, not live output. Provider registration only.",
            "cpu":summary(a),"mlx":summary(c)}
    (root/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    if not ok:raise RuntimeError("Prefix completion, setup or speech parity failed")

if __name__=="__main__":compare(sys.argv[1])
