#!/usr/bin/env python3
"""Matched CPU/Core ML output gate for the exact same speech fixture."""
import argparse
import json
from pathlib import Path
import numpy as np

def load(path):
    path=Path(path)
    report=json.loads(path.read_text())
    return path.parent,report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cpu",required=True)
    p.add_argument("--candidate",required=True)
    p.add_argument("--max-nrms",type=float,default=0.02)
    a=p.parse_args()
    cpu_dir,cpu=load(a.cpu)
    candidate_dir,candidate=load(a.candidate)
    assert cpu["status"]=="PASS" and candidate["status"]=="PASS","both complete translations must pass"
    assert cpu["requested_provider"]=="cpu","reference report is not CPU"
    expected_targets={
        "coreml-decoder":["decoder.cached-step.onnx"],
        "coreml-synthesis":["units.onnx","vocoder.onnx"]
    }
    profile=candidate["requested_provider"]
    assert profile in expected_targets,f"unsupported Core ML candidate profile: {profile}"
    targets=candidate["coreml_target_models"]
    assert targets==expected_targets[profile],f"unexpected Core ML targets: {targets}"
    for key in ("model_manifest_sha256","pcm_sha256","input_seconds"):
        assert cpu[key]==candidate[key],f"mismatched {key}"
    if candidate["requested_provider"]=="coreml-decoder":
        assert cpu.get("experimental_model_patches")==candidate.get("experimental_model_patches"),"CPU/Core ML decoder patch mismatch"
        assert candidate.get("experimental_model_patches",{}).get("folded_nodes")==24,"missing exact p_choose Pow fold"
    for key in ("token_ids","token_sha256","final_eos","acoustic_units","unit_sha256","waveform_samples"):
        assert cpu[key]==candidate[key],f"speech parity mismatch: {key}"
    x=np.load(cpu_dir/"waveform.npy",allow_pickle=False)
    y=np.load(candidate_dir/"waveform.npy",allow_pickle=False)
    assert x.dtype==np.float32 and y.dtype==np.float32 and x.shape==y.shape,"waveform shape/dtype mismatch"
    nrms=float(np.sqrt(np.mean((x-y)**2))/max(np.sqrt(np.mean(x**2)),1e-12))
    assert nrms<=a.max_nrms,f"waveform NRMS {nrms:.6f} exceeds {a.max_nrms:.6f}"
    summary={
        "status":"PASS","token_exact":True,"unit_exact":True,"waveform_nrms":nrms,
        "cpu_processing_rtf":cpu["processing_rtf"],
        "coreml_processing_rtf":candidate["processing_rtf"],
        "coreml_speedup":cpu["processing_rtf"]/candidate["processing_rtf"],
        "coreml_node_events_by_model":candidate["coreml_node_events_by_model"],
        "coreml_node_time_ms_by_model":candidate["coreml_node_time_ms_by_model"],
        "coreml_session_errors":candidate["coreml_session_errors"],
        "coreml_provider_options":{name:candidate["provider_options"].get(name,{}) for name in targets},
        "coreml_placement_valid":candidate["coreml_placement_valid"]
    }
    print(json.dumps(summary,indent=2))
    if not candidate["coreml_placement_valid"]:
        raise SystemExit("Speech parity completed, but Core ML did not execute nodes in every targeted synthesis graph")
if __name__=="__main__":main()
