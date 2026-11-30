# Physical device benchmarks — 2026-11-28

User-provided results from identical 13.34-second Mandarin WAV, incremental FP16 decoder and Android 17. All generated 8.40 s of waveform, 47 target tokens, first output before flush. This is one run per configuration; temperature, scheduling, memory pressure and load conditions are uncontrolled. Neither token IDs nor audio content were compared. Provider requested does not establish hardware assignment.

| Device | NNAPI requested | XNNPACK units requested | Load s | Processing s | RTF | First output s | PSS MiB | RMS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Pixel 9a | no | no | 15.76 | 164.91 | 12.360 | 12.45 | 3792 | 0.079179 |
| Pixel 9a | no | yes | 24.51 | 282.43 | 21.169 | 9.99 | 3603 | 0.078976 |
| Pixel 9a | yes | no | 42.71 | 452.37 | 33.906 | 36.60 | 3813 | 0.079179 |
| Pixel 9a | yes | yes | 20.89 | 263.01 | 19.713 | 11.71 | 3946 | 0.078976 |
| Pixel 7 | no | no | 71.39 | 158.14 | 11.853 | 30.72 | 3949 | 0.079179 |
| Pixel 7 | yes | yes | 16.07 | 155.04 | 11.620 | 6.68 | 3990 | 0.078976 |
| Pixel 7 | yes | no | 20.61 | 148.98 | 11.166 | 6.63 | 4506 | 0.079179 |
| Pixel 7 | no | yes | 20.02 | 160.39 | 12.022 | 6.41 | 3986 | 0.078976 |

First output at 2.88 s of source consumed in every run. Processing includes session close; excludes load. PSS sampled, not true peak RSS. CPU only remains default; NNAPI and XNNPACK are not promoted. The old XNNPACK label was inaccurate: vocoder used its own CPU session. Current diagnostics correct label and preserve provider behavior. No model changes.

New instrumentation times filterbank, full-prefix encoder, decoder prefill, incremental steps, synthesis comma, unit decoder and vocoder separately, with call and input item counts. Reports push, sampled PSS overhead and close time. Unit ORT results are released before vocoder inference. Quiet CPU option requests 4 intra-op/1 inter-op threads and disables idle spinning in all four CPU sessions (XNNPACK keeps its own pool); disabled by default. This is a combined thread-pool experiment, not isolated proof of spinning effect. Synthetic fixtures gate waveform output; no real-time claim. Compare just two CPU-only runs of the same recording, after cooling; no need to repeat eight provider tests. Existing model pack is unchanged.

## Profiled Pixel 9a follow-up

Same 13.34 s recording; providers off. Normal vs quiet CPU: load 13.91/15.63 s; processing 147.98/191.38 s; RTF 11.091/14.344; sampled PSS 3999/3969 MiB; first audio 8.55/7.78 s at source 2.88 s. Both 47 tokens, 8.40 s output, RMS 0.079179. One run each; not a controlled thermal experiment or proof of waveform equality.

| Stage | Normal s | Quiet s | Calls | Items |
|---|---:|---:|---:|---:|
| Filterbank | .139 | .187 | 43 | 213472 |
| Encoder | 63.412 | 79.884 | 19 | 15120 |
| Decoder prefill | 37.314 | 41.437 | 19 | 570 |
| Decoder token steps | 14.084 | 22.974 | 47 | 47 |
| Synthesis comma | 3.249 | 5.459 | 12 | 12 |
| Acoustic units | 20.756 | 29.829 | 12 | 1251 |
| Vocoder | 1.572 | 2.339 | 6 | 420 |
| PSS sampling | 5.799 | 7.170 | | |
| Close | 1.560 | 2.001 | | |

Quiet CPU remains off. Encoder + prefill 68.1% of normal wall time. Even removing their entire time would leave 47.25 s (RTF ~3.54), so caching alone cannot meet real time. Retry source projection partition (previous missing shape /text_decoder/layers.0/encoder_decoder_attn/Transpose_1_output_0) with small external shape tensors materialized in metadata copy and source-only symbolic inference fallback. Native ARM64 same-run comparison now requires identical accepted tokens, decisions, duration, waveform NRMS <=2%, and improved processing RTF. No Android integration before passing. No independent TTS, no fixed utterance cuts. Existing package unchanged.

## Native ARM64 projection cache (not a phone benchmark)

Run 46082615070, commit 47fe2eb: 144 source-only MatMul/Gemm operations, 72 projection boundaries. Processing RTF 3.228079 -> 2.918371 (9.6% lower); accepted tokens, prefill decisions, duration identical; PCM NRMS 0.0. One synthetic Mandarin speech fixture, one pair of measurements. Candidate peak RSS 4224.85 MiB. Do not infer Android speed or general translation quality. Optional Android projected model pack shares external decoder weights and keeps native projection results alive only within each source update; legacy packages remain supported. Android fixture and separate host-gated package must pass before physical device testing.

Second native ARM64 source projection run 46083582838 passed: processing RTF 3.122283 -> 2.919721 (6.5% lower); peak RSS 4443.30 -> 4201.98 MiB; exact token, decision, duration and PCM parity. Artifact 15238212593 (3.73 GB ZIP) and APK run 46083594265 artifact 15238586622 (all eight synthetic instrumentation tests passed). Physical-device speed is unverified.

Next encoder investigation: measure actual prefix drift and simulate aligned overlapping windows (3.84, 7.68, 11.52 seconds, 1.28 s guard), retaining old encoder states instead of discarding speech. This is an approximation diagnostic, not a true layer KV cache or a quality gate. No Android changes or candidate model packaging from this probe. Repeated pinned speech is not a mathematics lecture dataset.

Encoder-context run 46084414291: 30.08s repeated Mandarin, stride 16, 45 updates. 384/768/1152-frame windows: encoder time ratios 0.207/0.374/0.539; maximum feature NRMS 0.213/0.196/0.185; maximum latest-frame NRMS 0.290/0.219/0.225. At final update even excluding 16 recent encoder states, prior prefix drift was 4.39%. Not exact. Follow-up tests the original speech fixture end-to-end with the same validated source-projected decoder for every profile, reports token edit distance, decisions, PCM, speed and memory. No promotion from this diagnostic; irregular EOF uses full-prefix encoding. No forced cuts or independent utterances.

End-to-end encoder window run 46085455536: full-prefix processing RTF 2.8087; windows 1152/768/384 frames RTF 2.6714/2.3491/1.8416. First two exact final tokens, shortest 4 edits (8.7% baseline token error). All changed prefill decisions and output duration. No deployment; requires broader semantic/lecture evaluation. Next independent experiment extracts UnitY2 duration-only ancestors, skips full acoustic graph when unchanged duration cursor has fewer than 50 new frames (1 at EOF), otherwise runs full original graph and verifies durations. This duplicates frontend work on positive calls and adds a session, so it must demonstrate net speed gain and exact waveform/tokens/decisions before integration.

UnitY2 preflight run 46088930374: exact tokens, decisions and PCM; 11 -> 6 acoustic calls; acoustic+gate time 5.696 -> 4.483 s; processing RTF 2.9919 -> 2.9121; peak RSS 4131 -> 4465 MiB. User prioritizes speed over memory for now. Combined profiles test approximate stale target KV/feature reuse retaining a 1- or 4-token recompute tail, full recompute at EOF, no synthesis comma in saved state; with aligned overlapping source windows, coarser update cadence (not utterance cuts), and duration preflight. Explicitly experimental: token changes and PCM differences reported; no Android promotion. Baseline stays unchanged. The goal is substantial RTF gains, not micro-optimization.

Speed-first run 46092081720: same-run reference RTF 2.9368; full encoder + tail1 RTF 2.1634; 384-frame window + tail1 + 160-frame cadence RTF 0.8114 (3.62x throughput), but both tail1 candidates 16 token edits (34.8% relative to baseline). Not usable. Three tail4 profiles failed ORT self-attention Add broadcast (current token count 4 vs total 6) because original export supports empty-cache prefill or one token with nonempty cache only. Correct multi-token refresh via individual calls, not an unverified causal mask rewrite. Next sweep includes encoder/cadence alone without stale caches, tail4 and periodic full-prefix refresh. No model or Android changes. Separate checkpoint export run 46092081601 failed encoder quantization numerical gate (NRMS 0.455–0.485 vs 0.10); existing validated pack unaffected. No claim of Pixel RTF from server tests.

Corrected speed sweep 46093365449: all 8 profiles ran. Reference RTF 2.8639; 768 window/128 cadence full decoder 1.4957 (8 token edits), 768/160 1.3356 (14), 384/160 1.0573 (26), full encoder tail4 2.4184 (27), 768/128 tail4 1.3796 (8), 768/128 tail1 refresh2 1.3956 (8), 768/160 tail4 refresh3 1.2500 (10). No accuracy-preserving near-real-time candidate. Hardware acceleration now highest priority. Separate Android cross-build of pinned ORT v1.30.0 with native WebGPU/Dawn Vulkan, arm64, Java AAR; compile compatibility APK with explicit local AAR override, not distributed as a GPU-enabled APK. Source tag and build flag availability checked in CI; build-only success is not device availability, operator placement, or throughput evidence. Default Android Maven dependency unchanged. Native docs: https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html and https://onnxruntime.ai/docs/build/android.html. Next gate: actual provider registration, representative real-model operation coverage and physical Pixel benchmark. No precision or quality assumptions.

WebGPU cross-build attempts 46094497825 (SDK manager missing, fixed), 46094842496 (upstream clone authentication failure), 46095072763 (isolated checkout repository not found and tagged codeload archive 404). No compilation or provider performance evidence yet; exact source tag not independently retrieved. Avoid repetitive clone retries. New independent capability workflow inspects pinned Maven AAR Java interfaces and native advertised providers, runs a deterministic MatMul with CPU fallback disabled if WebGPU is advertised, records unavailable/error explicitly; emulator result is not Pixel GPU speed. Separate real model static operator and dtype inventory reads ONNX graph metadata without materializing external weights. No production APK changes. Plugin EP registration is another potential route but requires a genuine Android-compatible provider library, not a Linux desktop binary.

GPU capability run 46095405016 succeeded: bundled Maven ORT 1.30 Android advertises CPU, NNAPI, XNNPACK, WEBGPU; deterministic MatMul passed with session.disable_cpu_ep_fallback=1 on emulator. No custom runtime needed. Graph inventory: encoder 225 MatMulInteger, 50 MatMul, 74 Conv; decoder cached-step 409 MatMul; source projections 144 MatMul; UnitY2 86 MatMul and 14 Conv; vocoder 92 Conv plus 5 ConvTranspose. New offline benchmark-only selector requests WebGPU on decoder+projection, encoder, UnitY2, all FP16 stages, or all stages; CPU default/live path unchanged, disallows other optional EPs in GPU mode. CPU fallback remains allowed for real graphs and explicit in report; no claim of actual placement from request. Token SHA-256 permits direct same-WAV content comparison. Android synthetic projected chain parity instrumentation added; same existing real projected pack, no model conversion. Physical Pixel test needed to establish latency/RTF, not emulator timing.

Android GPU integration run 46096673403: compilation/signing/package pass, 8 existing tests pass, FP16 projected chain fails at Cast: "Program Cast requires f16 but the device does not support it." Emulator FP32 GPU previously passed; this is not evidence about Pixel physical shader-f16 support. Add packaged tiny FP32/FP16 Cast+MatMul capability probes with CPU fallback disabled and numerical assertions, accessible without model import. GPU benchmark preflights before loading weights; CPU and live defaults unchanged. CI explicitly logs FP16_CHAIN_NOT_TESTED only for exact known shader-f16 error in independent probe, otherwise fails unexpected errors and runs chain on supported devices. No claim of FP16 chain validation when not tested. Asset generation uses existing CI fixture step.

Physical Pixel 9a report from preflight APK (8d5ec17): default FP32 WebGPU graph fails during BufferManager::Download with "Failed to wait for the operation:2"; WGPUWaitStatus_TimedOut=2 per native WebGPU headers. FP16 not reached, no real model involved. Do not attempt full model. Add tiny direct Vulkan compute shader (host-visible coherent buffer, compute queue, shader-to-host barrier, bounded 5s fence, numeric readback and device identity), independent of ORT/Dawn; no speech inference or speed claim. Also diagnostic-only alternate ORT context deviceId=1, high-performance adapter preference, full validation and normal optimization after default fails, report elapsed times and exact exceptions. Alternate success not automatically applied to model runs. CI compiles NDK ARM64 JNI library and shader, existing CPU test gate unchanged; direct Vulkan test requires physical device, emulator may use software. No local builds. Reference provider options https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html and status enum https://webgpu-native.github.io/webgpu-headers/group__Enumerations.html.

Physical Pixel 9a Android 17 SDK 37 (ab46f2a): Mali-G715 vendor 0x13b5, driver 226504704, Vulkan 1.4.343, native compute/readback PASS 1333us. Default ORT WebGPU readback timeout after 4384ms; alternate nonzero context failed because it requires external WGPU instance/device, not a physical adapter index. FP16 unknown. Correct retry to context 0 + full validation + disabled buffer caches (diagnostic only). Native Vulkan now benchmarks synthetic representative decoder FFN 1x1024x8192 and 32x1024x8192 with FP16-packed weights, FP32 accumulation via unpackHalf2x16, tiled shader; no native half arithmetic requirement. 1 warmup + 5 measured submits, median and min queue/fence, setup excluded, all outputs finite and 64 CPU reference dot products per run. Not an optimized backend or real model throughput claim. No model data necessary. CI builds both shaders and APK. If successful, next gate a real-model linear projection prototype or another Vulkan runtime (MNN/ExecuTorch/ncnn) with parity, not another arbitrary stale-cache experiment.

Physical Pixel 9a result for 5ba4d08: direct tiny Vulkan 5928us; tiled FP16-storage FP32-accumulate 1x1024x8192 median 16.378ms/min 9.304ms (1.02438 GFLOP/s); 32x1024x8192 median 24.729ms/min 19.611ms (21.7102 GFLOP/s). Both verified numeric probes passed. WebGPU default and cache-disabled context 0 both readback timed out (5459/5521ms); FP16 WebGPU not tested. Deprioritize retries. New specialized native GEMV uses transposed packed half matrix, 32 reduction lanes x4 outputs, contiguous reads and parallel shared reduction rather than tiled GEMM with seven padded rows. Same deterministic weights/inputs and reference check, same-device old tiled comparison, single submission vs 8 sequential dispatches with compute WAW barrier to estimate amortized dispatch overhead (same warm weights, final output checked; not real model or sustained bandwidth). No native FP16 arithmetic assumption or translation change. New speed probe no longer repeats failed WebGPU runs, existing benchmark preflight preserved. Need meaningful physical speed gains before real graph kernel integration; investigate optimized established Vulkan runtimes in parallel rather than assume hand-written kernel alone sufficient.

Pixel 9a Mali-G715 results from cc976d0: tiled GEMV 1x1024x8192 8.283ms median (7.494 min); existing output-major GEMV 3.974ms (2.44 min), 2.08x single-dispatch improvement. Eight repeated dispatches/submit 12.272ms total, reported 1.534ms/dispatch (10.94 GFLOP/s) but not a fair single-vs-batch comparison: each mode used only one warmup and separate Vulkan device/pipeline creation; the eight-dispatch mode receives much more warm work before measured samples. WebGPU repeatedly times out, deferred. New fair kernel sweep: identical 32 warmup dispatches per mode and 11 measured submissions; Vulkan timestamp queries (GPU-only duration) plus queue+fence wall time, CPU reference checks only after all timing to avoid clock perturbation. Sweep repeated baseline GEMV dispatch counts 1/4/8/16/32 and fused 4/8/16 outputs per 32-lane workgroup; fused shader loads each activation pair once and reuses it across multiple output channels, preserving output-major FP16 weights and FP32 accumulation. Synthetic dimensions only, no inference claims. Timestamp query only if queue supports compute timestamps; otherwise reports unavailable. Next step use the winner in real-model weight packing and graph kernels only after parity and representative shape sweeps.


## Pixel 9a timestamped Vulkan sweep (user report, 2026-11-28)

Mali-G715 / Android 17. Tiled 1x1024x8192 GPU median 5.065ms; tiled 32x1024x8192 10.026ms; output-major GEMV 1x1024x8192 0.8395ms (19.98 GFLOP/s); repeated output-major dispatch totals: 4=2.779ms, 8=5.022ms, 16=9.168ms, 32=16.065ms; fused-4 0.962ms, fused-8 1.673ms, fused-16 1.110ms. Best single-dispatch candidate remains output-major GEMV. Fused variants are slower; do not promote. Repeated-dispatch per-dispatch values are not independent-token latency because the same input and output buffers are reused. Direct tiny compute probe failed its readback check. Code inspection found harness bug: the in-place multiply shader is submitted twice (one warmup + one measured run), so values are multiplied by four but assertion expects two. Fix tiny probe to submit once; matrix benchmarks remain valid because their output is overwritten each dispatch. Next step is not more synthetic microbenchmarks: integrate output-major kernel into one real model projection with actual weights/activation, compare full-precision CPU ORT output vs Vulkan output, measure packing/setup and GPU time, then only proceed to full graph if error tolerances and end-to-end stage latency justify it. Do not claim RTF improvement from this synthetic GEMV.

Follow-up kernel candidate: the output-major baseline uses shared-memory reduction and five workgroup barriers per dispatch. A subgroup-arithmetic variant is added conditionally for devices reporting compute-stage arithmetic support and subgroup size 16 or 32; otherwise it reports unsupported and keeps the baseline. One subgroup computes one output; four subgroups per workgroup. No subgroup-size assumption without querying physical-device properties. Compare with the baseline using identical timestamped warmups and samples. This is a benchmark candidate only; no production graph routing until correctness and measured gain are established.


## Pixel 9a fused-GEMV follow-up (user report, 2026-11-28)

Physical Pixel 9a / Android 17 / Mali-G715, Vulkan 1.4.343, subgroup size 16 with compute arithmetic. Direct synthetic compute/readback passed (1.365ms queue+fence). All matrix/GEMV modes passed. Tiled 1x1024x8192 5.079ms GPU; tiled 32x1024x8192 10.038ms. Output-major GEMV 0.946ms GPU (17.74 GFLOP/s); subgroup reduction 0.982ms (17.08 GFLOP/s); fused-4 0.481ms (34.91 GFLOP/s); fused-8 1.071ms (15.67 GFLOP/s); fused-16 0.933ms (17.97 GFLOP/s). Fused-4 is the best candidate in this run: ~1.97x the output-major baseline by GPU timestamp, 0.786ms queue+fence. Output-major repeated same-weight dispatch totals: 4=3.774ms, 8=7.365ms, 16=9.493ms, 32=16.143ms; these are repeated-buffer dispatches, not independent-token inference. No RTF or model-level claim. Measurements are one sequential sweep with uncontrolled thermal/clock conditions; previous run's fused-4 was 0.962ms while output-major was 0.840ms, so confirm the apparent gain with a cool, interleaved A/B or reversed-order repeat before treating it as stable. The earlier subgroup shader uses subgroup size 16 on this Mali; fused-4 uses a 32-invocation workgroup with shared reduction (two physical subgroups), not a single hardware subgroup. The native probe now prints the subgroup line with a real newline and checks every synthetic output against reference values after timing (rather than checking 64 sampled outputs plus finiteness). Next gate: test fused-4 with representative real-model activation/weight shapes and exact weight packing, include packing/setup and transfer costs, and compare every output against the CPU ORT reference. Do not route live inference or claim real-time translation until full projection and end-to-end parity/latency are demonstrated.


## Matrix validation correction (2026-11-28)

The first all-output checker in commit 6f7f561 incorrectly assumed the synthetic weight index repeated every four output columns. The generator is wi(k,n) = (13k + 7n + kn mod 19) mod 4, so the true period is lcm(4,19)=76. This caused false `matrix readback mismatch` failures in every matrix/GEMV mode after the timed submissions; those failed runs produced no reportable latency numbers and do not indicate a Vulkan regression. Direct Vulkan compute/readback passed independently. The checker now computes 76 exact CPU reference columns per row and compares every output, with row/column/got/expected in any future mismatch diagnostic. Re-run the full probe before accepting any kernel timing or correctness result.


## Corrected Pixel 9a Vulkan rerun (user report, 2026-11-28)

The 76-column exact reference checker is now passing across every matrix/GEMV mode on Pixel 9a / Mali-G715 / Android 17, Vulkan 1.4.343, subgroup size 16 with arithmetic support. Direct compute/readback PASS (1.734ms queue+fence). Tiled MatMul 1x1024x8192 4.677ms GPU; 32x1024x8192 10.061ms. Subgroup GEMV 0.517090ms (32.4455 GFLOP/s); output-major GEMV 0.631429ms (26.5702 GFLOP/s); fused-4 1.041952ms (16.1017 GFLOP/s); fused-8 1.781901ms (9.41535 GFLOP/s); fused-16 0.779867ms (21.5129 GFLOP/s). All reported modes passed the corrected all-output reference comparison. Repeated output-major same-buffer submissions: 4=3.606ms, 8=6.295ms, 16=12.307ms, 32=16.123ms; not independent-token throughput.

Do not promote subgroup reduction from one run. In the immediately preceding corrected run, subgroup was 0.982ms, output-major 0.946ms, fused-4 0.481ms, fused-8 1.071ms, fused-16 0.933ms. The ranking changed materially between runs. Both runs are sequential sweeps; GPU clocks, thermal state and load are uncontrolled. New UI action "Compare top Vulkan kernels (balanced A/B)" runs subgroup, output-major and fused-4 in a 3x3 Latin-square order (each kernel once per position), 3 independent native runs per kernel, same 32 warmups/11 measured submits, and reports median-of-three plus range. GPU timestamps exclude device/pipeline setup. This is still synthetic only.

The corrected APK workflow for commit 9941ef5 succeeded: build, packaging verification and Android emulator instrumentation all passed. Artifact: Seamless-streaming-integration-UNVALIDATED (run 46105058644, artifact 15247366224). This label is intentional; the APK is a benchmark/integration test build, not a validated translation release. Next milestone after a stable kernel ranking: extract one real decoder/source-projection weight matrix and a representative activation from the validated FP16 model, compare every Vulkan output with CPU ONNX Runtime, include packing/upload/setup cost, then measure physical-device end-to-end stage time. No production routing or RTF claim yet.


## Balanced Pixel 9a Vulkan A/B (user report, 2026-11-28)

Physical Pixel 9a / Mali-G715 / Android 17 SDK 37 / Vulkan 1.4.343 / subgroup 16 with compute arithmetic. Three kernels were run in a 3x3 Latin-square order, each once in every run position, with 32 warmups and 11 measured submissions per native invocation. Every invocation passed the exact synthetic output checker.

GPU timestamp medians across the three independent invocations: fused-4 0.583496ms (28.7529 GFLOP/s), output-major 0.954508ms (17.5768 GFLOP/s), subgroup reduction 1.003215ms (16.7235 GFLOP/s). Median queue+fence: fused-4 0.783366ms, output-major 1.24316ms, subgroup 1.39766ms. Fused-4's median GPU timestamp is 38.9% below output-major and 41.8% below subgroup; queue+fence median is 37.0% below output-major and 44.0% below subgroup.

Run-to-run spread remains too large for production promotion: fused-4 0.514404–1.544149ms (176.5% range/median), output-major 0.692464–1.593994ms (94.4%), subgroup 0.955119–1.663086ms (70.6%). Fused-4 is the clear median winner in this three-run sample, but one run was nearly 3x its fastest. The balanced order controls position bias, not thermal state, DVFS, background GPU contention, or other time-varying effects. Do not claim stable speedup or hard-code a universal winner from n=3.

Decision: advance fused-4 as the first candidate for the real-weight projection parity experiment; retain output-major as the baseline/fallback. Do not route production inference yet. Next gate is one real decoder projection with exact model weight packing and representative activation, all-output CPU ONNX Runtime parity, and end-to-end accounting of packing, upload, dispatch, readback and setup. Synthetic benchmark results are not model latency or RTF.

## Real-time performance gate — 2026-11-28

User priority: massive end-to-end throughput improvements toward offline continuous Mandarin-to-English speech, not isolated kernel wins. Historic Pixel 9a RTF 11.091 implies ~13.9x improvement to target RTF 0.8; current projected package needs fresh physical measurement. Real projection fixture 48x1024x1024 on Mali-G715: all four corrected kernels pass all 49152 outputs; CPU ORT median 1.149 ms; multirow-4 GPU/queue+fence 1.557/2.018 ms; subgroup16-rows4 1.426/1.850 ms; subgroup16-rows8 1.409/1.826 ms. Do not integrate slower Vulkan kernels. Subgroup rows8 is marginally faster than rows4, ranges overlap. No claim of end-to-end improvement.

Prioritize model-level acceleration: dynamic activation INT8 + per-output-channel symmetric INT8 weights for the 24 decoder FFN expansion and 24 contraction MatMuls, with FP32 rescaling and original output dtype; no vocabulary pruning, stale caches, cadence change or speech cuts. Compare all/expansion-only/contraction-only on same ARM64 runner with projected graph and complete speech pipeline. Require identical accepted tokens, read/write decisions, output duration, PCM NRMS <=2%, and at least 5% end-to-end speed gain. This is a screening gate, not real-time success or general lecture accuracy. No model package promotion. Previous native weight-only INT8 attempts are distinct from dynamic activation quantization; accuracy and actual operator throughput are unverified. Retain CPU live path. Next priority after reports: encoder layer-level cache or major accelerated runtime, and current physical stage timing. No synthetic microbenchmark should be mistaken for a speedup of the full pipeline.

## Dynamic INT8 result and encoder-cache investigation

Run 46120049243: native ARM64 full-speech baseline RTF 2.8838, encoder 24.608 s, decoder 10.760 s. All/expand/contract dynamic INT8 FFN candidates RTF 2.8138/2.8906/2.8541; each 13 token edits and mismatching decisions/durations. All rejected; full INT8 decoder stage fell to 7.576 s but total improvement only 2.43%. No promotion.

Next experiment inspects all 24 actual encoder Shaw attention layers on adjacent real-speech prefix updates. Reports exact and tolerance-stable prefixes of Q/K/V and attention contexts, appended-key attention mass on old queries, final encoder drift, uninstrumented encoder wall timings and ORT operator profile. This distinguishes structurally unsafe stale-state reuse from potentially cacheable prefix work; dynamic INT8 activation scales may themselves change as input grows. Requires instrumentation output parity and validated tensor layout. No cache is implemented or promoted by this audit; no approximation, model changes or APK. Prioritize multi-fold end-to-end gains and physical full-pipeline measurement.

## Encoder cache audit result and convolution acceleration

Run 46120660224 passed, all 24 layers instrumented with encoder output parity. Old encoded-state NRMS for adjacent 64-frame updates: 192->256 0.1211; 704->768 0.1106; 1408->1472 0.0621. No exactly stable K/V/context prefix in any layer at these updates; maximum appended-key mass >0.99 in some heads/queries. Exact append-only cache is not supported by this graph evidence. Do not freeze old states. ORT profile cumulative Conv 1.118 s, DynamicQuantizeMatMul 1.058 s, LayerNormalization 0.256 s across profiled calls, not phone latency. Prioritize broad kernel/runtime improvements instead of attention-only micro-optimization.

New calibrated INT8 Conv experiment preserves full-prefix encoder, existing dynamic INT8 MatMuls and all original decoder and acoustic graphs. Compare QDQ signed INT8 all Conv, QLinearConv unsigned activation/signed weight all Conv, and QLinearConv pointwise only. Per-channel signed weights, calibration on the same fixed Mandarin fixture (not held out; this only screens feasibility). Require real speech token/decision/duration parity, PCM NRMS <=2%, and >5% end-to-end gain. Native ARM64 results are not Pixel speed; do not publish models or change APK/live path. Aim for multi-fold full pipeline gain, not another isolated projection result.

## Fused final vocabulary projection argmax: rejected

Run 46240016685 evaluated a native ARM64 custom operator that fused the final FP16 vocabulary MatMul with argmax, using the same projected FP16 model manifest as the Pixel 9a report (`155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107`). The candidate read the original tied FP16 embedding initializer directly, removed the final-projection transpose/cast and logits output, and returned only a token ID. It did not quantize or prune weights.

Same-run EOF-only real-speech comparison on ARM64, ONNX Runtime 1.30.0, 4 intra-op threads:
- Baseline decoder 2.634 s, processing RTF 0.4521, peak RSS 4267 MiB.
- Fused candidate decoder 3.360 s (+27.5%), processing RTF 0.5000, peak RSS 4181 MiB.
- Decoder session-load RSS was 2637 MiB baseline versus 1995 MiB candidate (about 641 MiB lower), but peak process RSS improved by only about 86 MiB.
- Exact token parity FAILED; output duration differed (10.3 s vs 10.4 s). Waveform parity therefore not established.

Reject the fused kernel and do not package or promote it. The lower decoder-load RSS supports testing the existing CPU low-memory session option, which disables decoder/source-projection prepacking, CPU arena allocation and memory-pattern optimization. This is an allocator/residency experiment only; expect possible throughput regression and measure it on the Pixel 9a. The CPU low-memory option is already present in the v0.14 benchmark APK. Next physical test: same WAV, EOF-only schedule, CPU low-memory selected, quiet CPU unchecked, provider tracing unchecked. Record full report, especially available RAM after compute, peak PSS and processing RTF. No new model add-on is required.


## Pixel 9a CPU A/B and targeted synthesis follow-up (2026-11-29)

User supplied two same-input EOF-only runs with provider profiling off, 4/4/4/4 threads, quiet CPU off, projected model manifest `155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107`, PCM hash `c97190975ee8d73932af558bbcaf7e827dcbca39cf65acbb295a06993eef26c8`, and exact token hash `f73e7b07c17786a921f097ddbab2fd8afdb15ce8156bfdb60160544882cd4aba`.

| Profile | Processing | RTF | Peak PSS | Available RAM after compute | Encoder | Decoder prefill | Decoder steps | Units | Vocoder |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal CPU | 20.146 s | 1.510 | 3571 MiB | 230 MiB | 8.426 s | 1.190 s | 5.699 s | 2.642 s | 1.254 s |
| CPU low memory (no decoder prepacking) | 17.163 s | 1.286 | 3571 MiB | 323 MiB | 4.183 s | 0.592 s | 7.836 s | 2.334 s | 1.021 s |

Both reached EOS, produced 44 tokens and 111040 waveform samples (6.94 s), and had identical token hash and RMS 0.083354. Low-memory did not reduce sampled peak PSS in this pair. Its apparent 14.8% RTF improvement is not causally established: CPU frequencies and pre-run available RAM differed, and stage changes were mixed (encoder/prefill improved while decoder token steps slowed). Treat 1.286 as one observed run, not a validated low-memory speedup. Do not request another CPU A/B solely to repeat this comparison.

Next physical diagnostic: NNAPI relaxed FP16 synthesis placement. The benchmark trace is now targeted to `units.onnx` and `vocoder.onnx` for `NNAPI_RELAXED_SYNTHESIS`; encoder and autoregressive decoder remain unprofiled. The report's NNAPIExecutionProvider node events establish ORT provider assignment only; they do not prove the NNAPI driver selected the Edge TPU rather than another non-CPU accelerator. ORT CPU fallback remains allowed. Because only two single-call synthesis graphs are traced, overhead is narrower than the prior all-graph/decoder trace, but do not treat the profiled RTF as an unprofiled speed result. Require exact token hash, EOS, waveform sample count and acceptable waveform RMS before considering an unprofiled speed run. Base model only; no encoder add-on.


## Android real-weight Vulkan projection screen (Run 46262202043)

The experimental APK built and all 13 Android instrumentation tests passed. The real-weight projection fixture uses an actual FP16 source-projection MatMul from `decoder.source-projections.onnx`, with Mandarin-derived activation `M=48,K=1024,N=1024`. The shader uses FP16 weights with FP32 accumulation.

Important environment limitation: GitHub's Android emulator selected **SwiftShader Device (Subzero)**, a software Vulkan implementation, not Pixel 9a GPU hardware. Results are correctness and API-path validation only, not evidence of Pixel GPU acceleration.

- CPU ORT FP32 reference median: 164.645 ms (3 warmups, 11 measured).
- Vulkan multirow-4 median: 118.805 ms GPU; 122.655 ms queue+fence (32 warmups, 12 interleaved measured).
- All 49,152 outputs checked; max absolute error 7.45058e-07; NRMS 2.17003e-07.
- Vulkan setup 65.633 ms; FP16 weight pack+mapped write 37.000 ms included in setup.
- Device subgroup size 4; subgroup16 kernels skipped because the emulator did not support required subgroup size 16 plus compute arithmetic.
- WebGPU FP32 GPU-only probe passed; shader-f16 was explicitly unsupported.
- 4-bit and 8-bit low-bit numeric probes passed, but no real-model low-bit throughput or translation test was performed.

Do not infer hardware GPU performance from this emulator result. A phone test would require a production integration that dispatches this exact projection in the live graph and compares end-to-end output; that integration does not exist yet. Do not ask the user to test this diagnostic APK as a full translation accelerator.

## macOS Core ML decoder smoke test (Run 46262598859)

The ARM64 macOS benchmark build succeeded, but the speech smoke test rejected Core ML placement. ONNX Runtime reported 2,112 of 2,529 cached-decoder nodes supported during capability discovery, but Core ML session creation failed on `/text_decoder/layers.23/p_choose_layer/Pow`: Core ML's iOS 18 Pow lowering expected a scalar FP16 output but received tensor<fp16,[1]>. The harness correctly fell back to CPU. Final provider registration for all five models was CPU-only; cached decoder Core ML node events were zero and `placement_valid=false`. The overall run failed the placement gate, so it provides no Core ML speedup evidence. Do not count the fallback run as an accelerator result.

Potential follow-up only if pursuing Apple hardware: isolate and correct the Pow scalar-shape lowering in a copy of the cached-step graph, then rerun the same exact-token and provider-placement gate. This is unrelated to Pixel 9a Android acceleration and must not delay the Android work.


## Pixel 9a NNAPI relaxed synthesis result (user report, 2026-11-29)

Same Pixel 9a / Android 17 / 13.34-second WAV / projected FP16 manifest `155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107` and PCM SHA-256 `c97190975ee8d73932af558bbcaf7e827dcbca39cf65acbb295a06993eef26c8`. EOF-only, 4/4/4/4 threads, quiet CPU off.

The requested `NNAPI_RELAXED_SYNTHESIS` profile did **not** place any profiled operators on NNAPI:
- `units.onnx`: 690 CPUExecutionProvider events / 2.118 s summed kernel time; zero NNAPI events.
- `vocoder.onnx`: 312 CPUExecutionProvider events / 1.034 s summed kernel time; zero NNAPI events.
- Therefore both targeted synthesis sessions executed their profiled operators on CPU. The request label is not evidence of accelerator execution.

Speech completion and token parity checks passed: EOS, 44 tokens, 111040 waveform samples (6.94 s), token SHA-256 `f73e7b07c17786a921f097ddbab2fd8afdb15ce8156bfdb60160544882cd4aba`, RMS 0.083354. This matches the previously supplied CPU runs' token hash and RMS; no waveform hash or sample-wise NRMS was supplied, so exact PCM parity is not asserted.

- Model/session load 14.97 s; processing 20.729 s; processing RTF 1.554; close 0.81 s. The run had targeted profiling enabled, so its RTF is diagnostic and must not be directly compared with unprofiled CPU timing as a provider speed result.
- First generated audio 23.77 s, after all 13.34 s of source had been consumed and after EOF; this is not streaming output.
- Stage times: encoder 7.083 s; decoder prefill 1.091 s; decoder token steps 8.301 s; source projections 0.759 s; units 2.200 s; vocoder 1.055 s; filterbank 0.111 s; synthesis comma 0.119 s. Encoder plus autoregressive decoder token steps account for 15.384 s (~74% of the 20.720 s timed-stage sum); units plus vocoder account for 3.255 s (~16%). The next optimization target should move away from this unsuccessful automatic NNAPI synthesis placement and toward encoder/decoder work.
- Sampled peak PSS 3553 MiB. Available RAM fell to 183 MiB after model load, below Android's 216 MiB threshold (lowMemory=true), then recovered to 316 MiB after compute. Profiling/PSS sampling added overhead; no clean speed comparison can be inferred.

Decision: reject NNAPI relaxed synthesis as an acceleration path for these graphs on this device/runtime. Do not repeat this profile or promote it. Next physical feasibility test is the already-built direct named-`google-edgetpu` FP16 FFN experiment for decoder layers 0 and 12. It explicitly checks that the named TPU supports both FFN operations and has no CPU fallback inside those custom operations; it is limited to two of 24 decoder FFN layers, so treat it as a placement/latency feasibility test, not a claim of whole-decoder acceleration. If that test does not produce a meaningful end-to-end gain with exact speech parity, return to encoder acceleration rather than adding more small synthesis experiments.


## Pixel 9a direct named-TPU decoder FFN result (user report, 2026-11-29)

Same Pixel 9a / Android 17 / 13.34-second WAV / projected FP16 model manifest `155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107` and PCM SHA-256 `c97190975ee8d73932af558bbcaf7e827dcbca39cf65acbb295a06993eef26c8`. EOF-only, standard 4/4/4/4 CPU thread plan, quiet CPU off, provider profiling off.

**Direct TPU placement succeeded for the two experimental decoder FFNs.** The native custom op compiled both targeted layers on the named `google-edgetpu`, with no CPU fallback inside those custom operations:
- 2 layers compiled; 92 graph calls; 94 token rows.
- Compilation 3455.2 ms; accumulated TPU execution 294.99 ms.
- 64 MiB file-backed FP16 weight matrices; reusable execution enabled for both layers.
- Minimum sampled system `MemAvailable` 245 MiB; minimum ActivityManager available memory 102 MiB.

Speech/token completion passed: decoder EOS reached, 44 target tokens, and token SHA-256 `f73e7b07c17786a921f097ddbab2fd8afdb15ce8156bfdb60160544882cd4aba`, matching the preceding CPU runs. Output was 110720 samples (6.92 s), RMS 0.081580. This is not exact waveform parity with the CPU runs: they generated 111040 samples (6.94 s), RMS 0.083354, and no waveform hash or sample-wise NRMS was supplied. Do not claim PCM equivalence from matching token hashes.

- Model/session load 18.17 s (excluded from processing RTF); processing 18.414 s; processing RTF 1.380; harness RTF 1.611; session close 0.92 s.
- First generated audio 21.32 s, after all 13.34 s of source had been consumed and after EOF; this is not streaming output.
- Sampled peak PSS 3261 MiB. ActivityManager available RAM after model load was 128 MiB (below the 216 MiB threshold; `lowMemory=true`), recovering to 290 MiB after compute. The native system `MemAvailable` minimum (245 MiB) and ActivityManager minimum (102 MiB) are distinct telemetry sources and should not be conflated.
- Stage times: filterbank 0.109 s; encoder 5.328 s; decoder prefill 0.986 s; decoder token steps 5.613 s; synthesis comma 0.249 s; acoustic units 3.617 s; vocoder 1.624 s; source projections 0.840 s. Encoder plus decoder token steps are 10.941 s (~59.6% of the 18.366 s timed-stage sum); acoustic units plus vocoder are 5.241 s (~28.5%).

Observed processing RTF comparisons: direct TPU 1.380 versus normal CPU 1.510 (8.6% lower elapsed time) and CPU low-memory 1.286 (direct TPU 7.3% higher elapsed time). These are single runs under different RAM, CPU-frequency and thermal conditions; they do not establish a causal TPU speedup or slowdown. The TPU run also differs in waveform length/RMS from the CPU reports. Do not promote it as an end-to-end speed win.

Decision: the named TPU custom-op placement and reusable execution path are validated for two FFNs, but end-to-end benefit and waveform parity are not. Keep this path experimental; do not expand the two-layer cap to all 24 decoder layers under the observed memory pressure, and do not repeat the same two-layer run merely to chase a better RTF. Move the next physical experiment to the existing `FP16_ENCODER_CHAIN` candidate: 17 sequential TFLite partitions, one interpreter/delegate at a time, requesting named `google-edgetpu`, NNAPI CPU disabled, relaxed FP16 and sustained-speed preference. This path is EOF-only and requires exactly 1332 frames plus the same base manifest. Its Java report explicitly warns that TFLite CPU fallback remains possible and actual delegation/native FP16 arithmetic is not verified by the Java API; a successful run must therefore report per-partition delegate diagnostics where available, exact token/EOS completion, output sample count and waveform RMS/NRMS, full stage timings, RTF, PSS and minimum available RAM. The existing host-screened FP16 encoder add-on is a candidate, not a validated phone accelerator. If it does not produce a substantial end-to-end improvement with acceptable output parity, stop adding narrow TPU offloads and prioritize a broader encoder/runtime acceleration path.


## FP16 encoder add-on packaged and benchmark APK verified (2026-11-29)

The host-screened 17-partition FP16-weight encoder candidate was packaged successfully on current branch head `9c3b81a291e909384640dc728135e3a28ca1a42c`:
- Package workflow run: `46269735494`, conclusion success.
- Artifact: `Seamless-FP16-encoder-addon-EXPERIMENTAL`, artifact ID `15313921202`, 1,724,602,530 bytes, 14-day retention.
- Inner add-on ZIP: 1,724,602,087 bytes; SHA-256 `e095299932aaf9afcda3cf447571c59adec68a5fc37ec93ea63d9344ff81f3a3`.
- The workflow verified the exact expected 17 partition files plus manifest, model license and per-file SHA-256 hashes; it checked the base model manifest hash `155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107`, host-screen pass and candidate NRMS <= 0.05. Package generation itself does not establish phone-side TPU placement.

A compatible standalone WAV benchmark APK was also built successfully:
- Build run `46262201932`, commit `199c73e1cfc36a01c09dd4c8d6802b2b523c5b8b`, artifact ID `15310871138`.
- APK SHA-256 `7a85be5fc7ad341fd9532d3443554e193fa20b2175d5518041d74c7540370f82`.
- Build, APK v2 signature, zip alignment, native library packaging and emulator instrumentation job all completed successfully.
- The four relevant app source files (`MainActivity.java`, `Fp16Encoder.java`, `StreamingEngine.java`, `GpuTuning.java`) are byte-identical between this APK's source commit and current branch head. The APK exposes the encoder add-on import action and `FP16-weight encoder chain: named TPU (staged EOF-only)` selection. It is a debug-signed arm64-v8a experimental benchmark APK, not a production release.

Next physical test: install/use that benchmark APK, import the verified add-on, select `FP16-weight encoder chain: named TPU (staged EOF-only)`, and run the same `1.wav` EOF-only benchmark with provider tracing off and quiet CPU off. Report all 17 partition timings, delegate diagnostics, RTF, PSS and RAM minima, token hash/EOS, sample count and waveform RMS. Compare against the existing CPU and direct-TPU runs. Because the package is 1.72 GB and the earlier base model alone left only 128 MiB ActivityManager available RAM, monitor memory carefully; do not run this test while other large apps are resident. If app installation reports a signature conflict, an existing debug-signed install may need to be replaced; warn that uninstalling clears the app's internal model files, so preserve/re-import the base model before doing so.

Interpretation guard: the host report's linear kernel types were `FULLY_CONNECTED/fp32`, `CONV_2D/fp32` and `DEPTHWISE_CONV_2D/fp32` despite the FP16-weight profile. The 720 FP16 tensors and low candidate NRMS establish a viable weight-storage candidate, not proof of FP16 arithmetic or Edge TPU delegation. `NnApiDelegate` Java diagnostics still allow TFLite CPU fallback; actual delegated operations must be evidenced separately from the requested accelerator name.


## Repeated staged encoder rejected — 2026-11-30
The same staged FP16-weight encoder architecture was tested again: processing 47.926 s, RTF 3.592, encoder 20.031 s, 17 partition opens 5.897 s, runs 12.690 s, closes 1.380 s; downstream load 11.619 s and release 0.637 s. Lifecycle total 19.533 s (~41%); even subtracting it gives 28.393 s / RTF 2.128. Exact reference tokens, EOS, 111040 output samples; waveform RMS .082679 vs CPU .083354, no sample-wise parity proof. Available RAM minimum sampled 430 MiB; PSS 376 MiB misses staged peaks. Earlier run 52.231 s / 3.915 already ruled this path out. **Do not request this same test again.** Do not repackage the same graph as an optimization. Native FP16 TPU still viable in principle; actual delegation of this chain unverified. Existing cache audit 46120660224 showed no stable append-only encoder KV prefix; stale-state shortcuts were rejected. Best measured reference remains CPU low-memory RTF 1.286, not controlled proof of speedup. Project goal remains sustained RTF <0.8, not EOF <1 alone.
Next independent graph-level experiment: fuse compatible self-attention Q/K/V MatMuls sharing the exact activation into one packed projection and split, with original half weights and lossless widening when required; graph I/O unchanged, all layers screened structurally. ARM64 host full streaming parity and speed gate, no phone test or package until it passes. This is a CPU graph optimization and potentially fewer accelerator dispatches, not a claim of native TPU placement or sufficient speedup by itself.
