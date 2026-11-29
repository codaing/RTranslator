# Standalone WAV RTF benchmark

This is a separate Android application (package: nie.translator.seamless), not the RTranslator app. It exists to compare the experimental Seamless model and runtime changes on the same Pixel 9a and the same input recording.

## Phone workflow

1. Install the Seamless WAV RTF Benchmark APK.
2. Tap Import model package (.zip) once and select the verified model-pack ZIP. The app verifies the package SHA-256 manifest before activation.
3. Tap Choose WAV file and select the fixture.
4. Tap Run CPU RTF benchmark.
5. Tap Copy report and save/send the report.

## WAV fixture requirements

- RIFF/WAVE
- Uncompressed PCM
- Mono
- 16,000 Hz
- Signed 16-bit little-endian samples
- 1–30 seconds

No resampling, channel mixing, microphone capture, playback, network or TTS is involved. Convert a source recording on a computer if necessary:

    ffmpeg -i source-audio -ac 1 -ar 16000 -c:a pcm_s16le fixture.wav

## How to compare runs

Use the same WAV and model package. Reports include the PCM SHA-256 and model-manifest SHA-256 so that mismatched inputs are visible.

PROCESSING RTF is the primary metric. It is the summed wall time of the model engine's source-frame push calls, including the final flush, divided by source audio duration. Model/session loading, PSS sampling, progress reporting and session close are excluded. This aligns with the live prototype's processing RTF definition.

The report also includes a secondary harness wall RTF, model load and session-close time, first generated audio, output duration, sampled peak PSS, target-token count, token fingerprint and per-stage timings.

RTF below 1.0 means the measured model pipeline processes faster than the duration of the input audio. This is a throughput measurement, not proof of semantic translation accuracy, live microphone latency, stable long-form streaming or production readiness.

## Baseline settings

- CPU execution provider
- ONNX Runtime Android 1.30.0
- 4 intra-op threads
- 1 inter-op thread
- 320 ms source input frames
- Adaptive context rollover disabled

## Pixel 9a baseline and fast schedules (2026-11-28)
Input 1.wav PCM SHA-256 c97190975ee8d73932af558bbcaf7e827dcbca39cf65acbb295a06993eef26c8, incremental FP16 manifest 7e5236511f351567afe4fb9bcf1f8a0b1484879999bbd1e40b3c513da05cb61a. 13.34 s input, 405.541 s processing (RTF 30.396), 8.40 s generated, 47 tokens, peak sampled PSS 3659 MiB. Encoder 183.464 s/19 calls; prefill 117.274 s/19 calls; token steps 44.077 s; units 47.401 s. Target 0.8 requires roughly 38x improvement. Baseline mode remains unchanged. Fast mode uses 256 feature frames between updates; EOF-only mode accumulates the same 320 ms input frames but calls the encoder and synthesis only at final flush. EOF-only is a throughput diagnostic, not streaming. No model weights changed. The independent quiet CPU checkbox disables idle ORT spinning (also sets vocoder to four threads, unlike original default); timings and generated tokens can differ. Reports include schedule, quiet mode and final EOS/nonempty audio screen. Do not promote a mode that loses speech. Test projected FP16 with same input, then EOF-only and fast schedules; compare actual generated audio and token fingerprint before interpreting speed. Model weights remain noncommercial under CC BY-NC 4.0.

## Hardware-first stage coverage
The WAV app exposes CPU, NNAPI all, NNAPI encoder, NNAPI decoder/projections, and NNAPI acoustic-unit/vocoder profiles. Each selected ONNX session uses NNAPI CPU_DISABLED; unsupported nodes can still run in ORT's CPU provider. NNAPI may choose a GPU or NPU and this is not proof of google-edgetpu. Optional provider tracing reports observed ORT node kernel events per provider and model, with cumulative event time, not wall time. Trace runs are diagnostic only; repeat without profiling for latency. Existing model ZIPs work unchanged. Use the same 1.wav and projected model; choose EOF-only first to bound total cost, then compare fast streaming cadence. Require nonempty audio and EOS; token hash and listening quality must be compared before promotion. Next hardware-specific target: fixed-shape calibrated INT8 TFLite encoder blocks/whole encoder, then source projections, decoder prefill/FFNs and acoustic units. Avoid small device partitions and repeated transfers. Full TPU offload remains unverified; no model conversion is included in this commit. Earlier v0.3 build was blocked by a missing ArrayAdapter import; corrected here.

## Pixel 9a projected single-pass measurements (2026-11-29)
Same 1.wav PCM hash c97190975ee8d73932af558bbcaf7e827dcbca39cf65acbb295a06993eef26c8; projected manifest 155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107. EOF-only, quiet CPU off, tracing off. CPU: RTF 1.714, 22.874 s, encoder 5.633 s (1332 frames), decoder prefill 1.019 s, token steps 9.238 s (44), comma 0.301 s, units 3.704 s, vocoder 1.940 s, projections 0.894 s. NNAPI all failed ORT_EP_FAIL (google-edgetpu target device). Decoder/projection NNAPI 1.773; synthesis NNAPI 2.204. All successful runs: EOS, 44 tokens, same token hash f73e7b07c17786a921f097ddbab2fd8afdb15ce8156bfdb60160544882cd4aba, 6.94 s generated, RMS 0.083354. These are not waveform parity or semantic checks. No provider trace supplied, no TPU claim. 17.7x relative to old streaming + nonprojected baseline combines different schedules and model packs; not a streaming speedup. Target 10.67 s needs another 2.14x even at EOF-only. Do not use rejected NNAPI all profile as deployment path. Next experiment converts full original FP32 encoder to static calibrated INT8 TFLite at 1332 frames, screens output shape and NRMS <=5% against original FP32 ONNX on overlapping public speech windows, not user WAV or independent quality data. A passing candidate requires physical full delegation, latency, actual output parity and complete speech pipeline validation before integration; arbitrary length support not implied. Existing package and app unchanged.

### Full encoder converter failure and corrective attempt
Run 46202347761 completed reference export and calibration but failed at onnx2tf: protobuf serialization >2 GB during automatic naming/simplification and int32/int64 mismatch at frontend feature_extractor/Mul. No device candidate. Next attempt fixes the exact input/output dimensions in ONNX before conversion, folds static shape arithmetic with ORT BASIC (external weight serialization), checks the reloaded graph against the original FP32 output (NRMS <=1e-4), and disables onnx2tf's own simplification and automatic renaming. A small external-data graph tests the shape-folding path before real export. This is a conversion repair, not proof that the full TFLite encoder fits, quantizes accurately, or delegates to TPU. If the monolithic graph remains blocked, partition at actual encoder layer boundaries with host parity checks rather than repeatedly retrying unchanged conversion.

### Direct TensorFlow partition conversion
Run 46203010324: static specialization PASS, exact FP32 output (NRMS 0.0 in-memory and reloaded), 824 external initializers; input [1,1332,80], output [1,84,1024]. The automatic converter then failed at frontend LayerNormalization, attempting to initialize 666 elements from a 160-element vector. Stop using its layout inference. Direct TensorFlow lowering covers the 14 observed static operator types, preserving ONNX layouts and explicit normalization axes. Partition by live tensor frontier and estimated weight size; carry all dependencies, without splitting audio or resetting context. Calibrate each block using float intermediate activations and evaluate chained INT8 output (not independent layer errors). Require final FP32 NRMS <=1e-4 and chained INT8 <=5% before packaging. New small tests exercise 666x160 normalization, grouped convolution, GatherElements, live skip connections and integer signature mapping. Conversion remains unvalidated; even successful host conversion does not imply TPU delegation or acceptable translation quality.

### Full INT8 conversion result and mixed precision correction
Run 46203759714: all 17 TFLite blocks converted and executed on host, FP32 chain NRMS 2.9174e-6, chained full INT8 NRMS 0.358529 (rejected by 5% gate). No hardware placement established and no device candidate published. Direct lowering is successful; avoid repeating entire integer quantization unchanged. New linear-int8 profile retains float normalization, residual, attention products, nonlinear and layout operators, using TensorFlow selective quantization for dense and convolution ops. Measure local and chained error at each block, inventory actual integer linear op inputs/weights/outputs, require nonzero integer coverage and unchanged FP32/5% error gates. Mixed graph is not expected to be fully delegated; only physical execution can establish whether integer partitions justify transfers. New synthetic mixed dense+residual test gates real conversion. No model promotion, no training, no APK change.

### Floating-point and wider integer alternatives
After the full INT8 chain failed its numerical gate, preserve the original mixed-int8 workflow run (46205644953) and start independent FP32, FP16-weight and 16x8 precision candidates. FP32 TFLite is the direct control for exact vs relaxed NNAPI arithmetic; FP16 storage uses float I/O and is not proof of FP16 compute; compare NNAPI exact/relaxed with the explicit google-edgetpu target and GPU delegate where available. The experimental 16x8 profile allows unsupported operators to remain float, uses float boundaries, and requires actual int16 activation/int8 weight linear kernels before passing. Independent CI jobs avoid one failed profile blocking the others. Same 1332-frame graph and public calibration fixture. Strict FP32 gate 1e-4 NRMS; other candidates <=5%; report actual tensor/kernel dtypes and full-chain host output. Host fixtures record each block's typed raw inputs/outputs for the same chained run; this is not device-chain execution. No claim of TPU float support; no new APK or weights promoted. Once a candidate passes host validation, verify physical google-edgetpu delegation and chained latency/output, not only isolated kernel timing.

### Direct physical TPU capability gate
Prior documented device result (RADICAL-ACCELERATION.md): FP32 FULLY_CONNECTED rejected by google-edgetpu; true FP16 TFLite conversion required Flex and never reached driver. New tiny ARM64 NDK executable bypasses TFLite/ORT and queries, compiles and executes only on named google-edgetpu via ANeuralNetworksCompilation_createForDevices. Tests INT8 positive control, FP32, relaxed FP32->FP16, actual FP16 tensor operands, dense and 1x1 convolution at M32 and decoder-like M1; synthetic independent integer-derived reference validates every output and repeated synchronous latency. No model or APK required; shell may have different driver access than app, and operation support does not prove whole encoder support or native silicon arithmetic. INT16x8 remains a separate TFLite candidate, not a standard direct dense/Conv2D NNAPI claim. Use this capability gate before more float conversion work; if float is rejected, target proven INT8 shapes or GPU and end-to-end streaming schedule. No current device execution or build verification.

### Pixel 9a direct NNAPI precision probe: FP16 supported
User supplied NNAPI-FLOAT-PROBE.txt, physical device google-edgetpu v2.0, named-device-only compilation, 12 measured synchronous runs per supported case after 3 warmups. M32 K1024 N1024: INT8 conv median 0.821 ms, dense 0.412 ms (NRMS .015043273); native FP16 conv 1.300 ms, dense 1.176 ms; relaxed FP32 conv 1.652 ms, dense 1.697 ms. Strict FP32 unsupported for both. M1 K1024 N8192: relaxed conv 1.122 ms, dense 1.101 ms; native FP16 conv 1.179 ms, dense 1.184 ms; strict FP32 unsupported. All executed floating cases exact synthetic parity; inputs/weights are binary fractions, not real weights and activations. Compile time ~115-847 ms for supported floating cases, excluded from measured medians. No CPU speed control in probe; named driver execution does not establish silicon precision or full graph compatibility. First low-cost integration test: add explicit NNAPI USE_FP16 + CPU_DISABLED experimental profiles for decoder/projection, encoder, synthesis, all, keeping original CPU and strict profiles. No new model pack, no retraining. ORT CPU fallback permitted and profiled if requested, NNAPI itself disallows CPU. Benchmark EOF-only with unchanged projected model; start decoder profile and compare same-WAV CPU RTF 1.714, token fingerprint and output duration; trace only in separate run if successful. Full direct NNAPI real two-FC/ReLU FFN remains the next targeted path if ORT cannot fuse/delegate useful subgraphs. Real live streaming not yet established.

### Matched relaxed NNAPI benchmark and direct real FFN gate
Projected manifest 155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107, 13.34 s 1.wav, CPU EOF-only 21.970 s RTF 1.647 (encoder 6.891, token steps 9.211, prefill .726, source .769, units 2.528, vocoder 1.452); relaxed NNAPI decoder+projection 26.913 s RTF 2.017 (encoder 7.660, token steps 12.698, prefill .943, source .827, units 3.208, vocoder 1.192). Same 44 tokens, EOS, token SHA f73e7b07c17786a921f097ddbab2fd8afdb15ce8156bfdb60160544882cd4aba, 6.94s output and RMS .083354; waveform equality unverified. Provider trace off, CPU timings also vary. No useful acceleration from requested ORT provider; do not repeat profiles now. Direct named-device NNAPI two dependent FC operations, fused ReLU, real captured original layer-0 FFN weights and activations, M1/M32, native FP16 and relaxed FP32. Reuse still-valid capture artifact 46126098483 (expires 2026-11-29 08:33 UTC; if expired regenerate capture). Validate graph structure and real outputs on host, compile once per shape/precision, four measured passes through up to 24 distinct cases, worst per-call NRMS <=.05. No full decoder or TPU speedup claim, no model replacement. Stage target total <10.672s for single pass; real streaming additionally requires cadence and context work. Direct block is only an integration gate; measure all-layer/in-process RTF before shipping.
