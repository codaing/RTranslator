"""Same-run real-speech comparison for the fused final projection argmax kernel."""
import json
from pathlib import Path
import subprocess
import sys
import wave
import numpy as np


def run_one(directory, features, wav, output_dir, library=None):
    report = Path(directory) / "speech-smoke.json"
    report.unlink(missing_ok=True)
    args = [sys.executable, "-u", str(Path(__file__).with_name("speech_smoke.py")),
            str(directory), str(features), str(wav),
            "--source-projections", "--update-frames", "0", "--threads", "4"]
    if library:
        args += ["--custom-ops-library", str(library)]
    with (output_dir / (Path(wav).stem + ".log")).open("w") as log:
        code = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
    data = json.loads(report.read_text()) if report.exists() else {}
    if data:
        (output_dir / (Path(wav).stem + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    return code, data


def main(baseline_dir, candidate_dir, features, library, output):
    baseline_dir, candidate_dir = Path(baseline_dir), Path(candidate_dir)
    features, library, output = Path(features), Path(library), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    code_a, a = run_one(baseline_dir, features, output / "baseline.wav", output)
    code_b, b = run_one(candidate_dir, features, output / "candidate.wav", output, library)
    result = {"baseline_exit": code_a, "candidate_exit": code_b,
              "baseline_result": a.get("result"), "candidate_result": b.get("result"),
              "architecture": a.get("architecture"), "ort_version": a.get("ort_version"),
              "baseline_decoder_seconds": a.get("stage_seconds", {}).get("decoder_seconds"),
              "candidate_decoder_seconds": b.get("stage_seconds", {}).get("decoder_seconds"),
              "baseline_processing_rtf": a.get("processing_real_time_factor"),
              "candidate_processing_rtf": b.get("processing_real_time_factor"),
              "baseline_max_rss_mib": a.get("max_rss_mib"),
              "candidate_max_rss_mib": b.get("max_rss_mib")}
    if a and b:
        result["token_match"] = a.get("token_ids") == b.get("token_ids")
        result["duration_match"] = a.get("output_seconds") == b.get("output_seconds")
        da, db = a.get("prefill_decisions", []), b.get("prefill_decisions", [])
        result["decision_match"] = len(da) == len(db) and all(
            x["token"] == y["token"] and (x["p_choose"] >= .5) == (y["p_choose"] >= .5)
            for x, y in zip(da, db))
        result["waveform_nrms"] = None
        if result["duration_match"] and code_a == 0 and code_b == 0:
            with wave.open(str(output / "baseline.wav"), "rb") as stream:
                x = np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype(np.float64)
            with wave.open(str(output / "candidate.wav"), "rb") as stream:
                y = np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype(np.float64)
            if x.shape == y.shape and x.size:
                result["waveform_nrms"] = float(np.linalg.norm(x-y) / max(np.linalg.norm(x), 1.0))
        da = result["baseline_decoder_seconds"] or 0
        db = result["candidate_decoder_seconds"] or 0
        result["decoder_time_ratio"] = db / da if da else None
        result["eligible"] = bool(
            code_a == 0 and code_b == 0 and a.get("result") == "PASS" and b.get("result") == "PASS"
            and result.get("token_match") and result.get("duration_match") and result.get("decision_match")
            and result["waveform_nrms"] is not None and result["waveform_nrms"] <= .02
            and da > 0 and db <= da * .95
            and (b.get("processing_real_time_factor") or float("inf")) <
                (a.get("processing_real_time_factor") or float("inf")))
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if not result.get("eligible"):
        raise RuntimeError("fused final projection failed parity or 5% decoder speed gate")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_directory")
    parser.add_argument("candidate_directory")
    parser.add_argument("features")
    parser.add_argument("custom_ops_library")
    parser.add_argument("output")
    args = parser.parse_args()
    main(*vars(args).values())
