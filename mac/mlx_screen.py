"""CI-only MLX EP preflight and strict matched-speech comparison."""
import argparse
import json
from pathlib import Path
import numpy as np

def preflight(out):
    import onnx
    from onnx import helper as h, TensorProto as T, numpy_helper as nh
    import onnxruntime as ort
    import onnxruntime_ep_mlx as mlx
    out.mkdir(parents=True,exist_ok=True)
    mlx.register_execution_provider_library()
    # A real FP16 MatMul, with CPU graph fallback prohibited.
    rng=np.random.default_rng(123)
    x=rng.normal(0,.1,(1,1024)).astype(np.float16)
    w=rng.normal(0,.1,(1024,8192)).astype(np.float16)
    model=h.make_model(h.make_graph([h.make_node("MatMul",["x","w"],["y"],name="probe_matmul")],
        "mlx-fp16-probe",[h.make_tensor_value_info("x",T.FLOAT16,[1,1024])],
        [h.make_tensor_value_info("y",T.FLOAT16,[1,8192])],[nh.from_array(w,"w")]),
        opset_imports=[h.make_opsetid("",17)],ir_version=9)
    opts=ort.SessionOptions()
    opts.enable_profiling=True
    opts.profile_file_prefix=str(out/"probe")
    opts.add_session_config_entry("session.disable_cpu_ep_fallback","1")
    sess=ort.InferenceSession(model.SerializeToString(),opts,providers=["MLXExecutionProvider"])
    sess.disable_fallback()
    if "MLXExecutionProvider" not in sess.get_providers():
        raise RuntimeError("MLX provider not registered; no acceleration result")
    actual=sess.run(["y"],{"x":x})[0]
    expected=x.astype(np.float32)@w.astype(np.float32)
    nrms=float(np.linalg.norm(actual.astype(np.float32)-expected)/np.linalg.norm(expected))
    events=json.loads(Path(sess.end_profiling()).read_text())
    count=sum(e.get("cat")=="Node" and e.get("args",{}).get("provider")=="MLXExecutionProvider"
              and e.get("name","").endswith("_kernel_time") for e in events)
    row={"ort":ort.__version__,"registered":sess.get_providers(),"mlx_node_events":count,
         "nrms":nrms,"pass":bool(count>0 and np.isfinite(nrms) and nrms<=.002)}
    (out/"preflight.json").write_text(json.dumps(row,indent=2)+"\n")
    print(json.dumps(row),flush=True)
    if not row["pass"]:raise RuntimeError("MLX FP16 execution/numeric preflight failed")

def compare(cpu,candidate,out):
    a=json.loads((cpu/"report.json").read_text())
    b=json.loads((candidate/"report.json").read_text())
    same=("ort","model_manifest_sha256","pcm_sha256","input_seconds","schedule_frames","threads",
          "lifecycle","trace_models","trace_first_calls","experimental_model_patches")
    keys=("token_ids","token_sha256","final_eos","acoustic_units","unit_sha256","waveform_samples")
    matching={k:a.get(k)==b.get(k) for k in (*same,*keys)}
    x=np.load(cpu/"waveform.npy",allow_pickle=False);y=np.load(candidate/"waveform.npy",allow_pickle=False)
    nrms=None if x.shape!=y.shape or not x.size else float(np.linalg.norm(x.astype(np.float64)-y.astype(np.float64))/max(np.linalg.norm(x.astype(np.float64)),1e-12))
    events=b.get("mlx_decoder_node_events",0)
    ratio=b["processing_rtf"]/a["processing_rtf"]
    assigned=(events>0 and "MLXExecutionProvider" in b["registered_providers"].get("decoder.cached-step.onnx",[]))
    eligible=(a["status"]==b["status"]=="PASS" and a["final_eos"] and b["final_eos"]
              and a["requested_provider"]=="cpu" and b["requested_provider"]=="mlx-decoder"
              and all(matching.values()) and nrms is not None and np.isfinite(nrms) and nrms<=.02
              and assigned and ratio<=.90)
    result={"eligible":bool(eligible),"matching":matching,"nrms":nrms,"mlx_node_events":events,
            "placement_verified":assigned,"cpu_rtf":a["processing_rtf"],"mlx_rtf":b["processing_rtf"],
            "rtf_ratio":ratio,"cpu_stages":a["stage_seconds"],"mlx_stages":b["stage_seconds"],
            "cpu_rss_mib":a["peak_process_rss_mib"],"mlx_rss_mib":b["peak_process_rss_mib"],
            "scope":"hosted ARM64, not physical M1; profiling first two decoder calls"}
    out.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
    if not eligible:raise RuntimeError("MLX failed placement, speech parity or 10% processing speed gate")

def compare_unit_boundaries(cpu,candidate):
    """Compare captured synthesis inputs; diagnostic, not a new acceptance gate."""
    with np.load(cpu/"unit-fixture.npz",allow_pickle=False) as a, np.load(candidate/"unit-fixture.npz",allow_pickle=False) as b:
        x=a["features"].astype(np.float64);y=b["features"].astype(np.float64)
        ids=a["unit_ids"];other=b["unit_ids"]
        return {"cpu_feature_shape":list(x.shape),"candidate_feature_shape":list(y.shape),
                "feature_nrms":float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12)) if x.shape==y.shape else None,
                "features_exact":bool(np.array_equal(x,y)),
                "chars_exact":bool(np.array_equal(a["chars"],b["chars"])),
                "char_lens_exact":bool(np.array_equal(a["char_lens"],b["char_lens"])),
                "durations_exact":bool(np.array_equal(a["durations"],b["durations"])),
                "unit_ids_exact":bool(np.array_equal(ids,other)),
                "mismatched_units":int(np.count_nonzero(ids!=other)) if ids.shape==other.shape else None}

def compare_floating(cpu,candidate,placement,out,profile="mlx-floating",package_smoke=False):
    """Time without profiling; separately verify the same candidate really used MLX."""
    a,b,c=[json.loads((p/"report.json").read_text()) for p in (cpu,candidate,placement)]
    identity=("ort","architecture","platform","model_manifest_sha256","pcm_sha256","input_seconds",
              "schedule_frames","threads","lifecycle","thread_pool_mode","quiet","experimental_model_patches")
    speech=("token_ids","token_sha256","final_eos","acoustic_units","unit_sha256","waveform_samples")
    matching={k:a.get(k)==b.get(k)==c.get(k) for k in (*identity,*speech)}
    def nrms(p):
        x=np.load(cpu/"waveform.npy",allow_pickle=False).astype(np.float64)
        y=np.load(p/"waveform.npy",allow_pickle=False).astype(np.float64)
        if x.shape!=y.shape or not x.size:return None
        return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12))
    errors=[nrms(candidate),nrms(placement)]
    targets={"decoder.source-projections.onnx","decoder.cached-step.onnx"}
    if profile=="mlx-floating":targets.update(("units.onnx","vocoder.onnx"))
    elif profile!="mlx-text":raise ValueError("Unknown comparison profile")
    registered=lambda r: {m for m,v in r["registered_providers"].items() if "MLXExecutionProvider" in v}==targets
    events=c.get("mlx_node_events_by_model",{})
    verified=(registered(b) and registered(c) and set(b.get("mlx_target_models",[]))==targets
              and set(c.get("mlx_target_models",[]))==targets and set(c["trace_models"])==targets
              and c["trace_first_calls"]==2 and all(events.get(m,0)>0 for m in targets))
    parity=(all(matching.values()) and all(r["status"]=="PASS" and r["final_eos"] for r in (a,b,c))
            and all(e is not None and np.isfinite(e) and e<=.02 for e in errors))
    ratio=b["processing_rtf"]/a["processing_rtf"]
    setup=(a["requested_provider"]=="cpu" and b["requested_provider"]==c["requested_provider"]==profile
           and not a["trace"] and not b["trace"] and c["trace"])
    eligible=bool(setup and parity and verified and (package_smoke or ratio<=.90))
    result={"eligible":eligible,"package_smoke":package_smoke,"speed_gate_pass":ratio<=.90,"setup_verified":setup,"matching":matching,"speech_parity":bool(parity),
            "nrms_untraced":errors[0],"nrms_traced":errors[1],"placement_verified":verified,"mlx_events":events,
            "cpu_rtf":a["processing_rtf"],"mlx_rtf":b["processing_rtf"],"rtf_ratio":ratio,
            "cpu_stages":a["stage_seconds"],"mlx_stages":b["stage_seconds"],
            "cpu_rss_mib":a["peak_process_rss_mib"],"mlx_rss_mib":b["peak_process_rss_mib"],
            "scope":"hosted ARM64; timed runs unprofiled; placement established in separate matching run; RSS excludes some device allocations"}
    if (cpu/"unit-fixture.npz").is_file() and (candidate/"unit-fixture.npz").is_file():
        result["unit_boundary"]=compare_unit_boundaries(cpu,candidate)
    out.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
    if not eligible:raise RuntimeError(f"{profile} failed setup, placement, speech parity or 10% processing speed gate")

def unit_probe(model,fixture,out):
    """Replay precisely the CPU decoder features into both UnitY2 providers."""
    import time
    import onnxruntime as ort
    import onnxruntime_ep_mlx as mlx
    mlx.register_execution_provider_library()
    with np.load(fixture,allow_pickle=False) as data:
        feeds={k:data[k] for k in ("features","chars","char_lens")}
        expected_ids=data["unit_ids"];expected_durations=data["durations"]
    rows={};values={}
    for provider in ("CPUExecutionProvider","MLXExecutionProvider"):
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
        opts.enable_profiling=True;opts.profile_file_prefix=str(out.parent/("unit-"+provider))
        providers=[provider] if provider=="CPUExecutionProvider" else [provider,"CPUExecutionProvider"]
        sess=ort.InferenceSession(str(model/"units.onnx"),opts,providers=providers)
        sess.disable_fallback()
        t=time.perf_counter()
        logits,durations=sess.run(["logits","durations"],feeds)
        elapsed=time.perf_counter()-t
        if not np.isfinite(logits).all() or not np.isfinite(durations).all():
            raise ValueError("Non-finite UnitY2 results")
        ids=logits[0].argmax(-1)
        ids=(np.where((ids==1)|(ids==2),5,ids)-4).astype(np.int64)
        events=json.loads(Path(sess.end_profiling()).read_text())
        placed=sum(e.get("cat")=="Node" and e.get("name","").endswith("_kernel_time")
                   and e.get("args",{}).get("provider")==provider for e in events)
        rows[provider]={"seconds_profiled":elapsed,"provider_events":placed,
                        "registered":sess.get_providers(),"units":int(ids.size),
                        "same_ids_as_reference":bool(np.array_equal(ids,expected_ids)),
                        "same_durations_as_reference":bool(np.array_equal(durations[0],expected_durations)),
                        "mismatched_ids":int(np.count_nonzero(ids!=expected_ids)) if ids.shape==expected_ids.shape else None}
        values[provider]=logits
        del sess,logits,events
    x,y=(values[k].astype(np.float64) for k in ("CPUExecutionProvider","MLXExecutionProvider"))
    rows["logit_nrms"]=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12)) if x.shape==y.shape else None
    rows["scope"]="fixed CPU decoder tensors; diagnostic only; profiled timings not used for speed gate"
    out.write_text(json.dumps(rows,indent=2)+"\n");print(json.dumps(rows,indent=2))
    if not rows["CPUExecutionProvider"]["same_ids_as_reference"] or not rows["CPUExecutionProvider"]["same_durations_as_reference"]:
        raise RuntimeError("CPU UnitY2 replay did not reproduce captured reference")
    if not rows["MLXExecutionProvider"]["provider_events"]:
        raise RuntimeError("No actual MLX UnitY2 placement")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    x=sub.add_parser("preflight");x.add_argument("output",type=Path)
    x=sub.add_parser("compare");x.add_argument("cpu",type=Path);x.add_argument("candidate",type=Path);x.add_argument("output",type=Path)
    x=sub.add_parser("compare-floating");x.add_argument("cpu",type=Path);x.add_argument("candidate",type=Path);x.add_argument("placement",type=Path);x.add_argument("output",type=Path)
    x.add_argument("--profile",choices=("mlx-floating","mlx-text"),default="mlx-floating")
    x.add_argument("--package-smoke",action="store_true",help="Require packaged parity and placement; report speed without gating on variable VM timing")
    x=sub.add_parser("unit-probe");x.add_argument("model",type=Path);x.add_argument("fixture",type=Path);x.add_argument("output",type=Path)
    a=p.parse_args()
    if a.command=="preflight":preflight(a.output)
    elif a.command=="compare":compare(a.cpu,a.candidate,a.output)
    elif a.command=="unit-probe":unit_probe(a.model,a.fixture,a.output)
    else:compare_floating(a.cpu,a.candidate,a.placement,a.output,a.profile,a.package_smoke)
