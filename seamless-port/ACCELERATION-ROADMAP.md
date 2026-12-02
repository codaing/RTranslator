# RTranslator acceleration roadmap: evidence-based next gate

## Current target and verified baseline

The Android target remains sustained offline Mandarin-to-English speech translation on Pixel 9a, with processing RTF below 0.8 and speech output preserved before EOF.

Best supplied physical Pixel 9a EOF-only result: 13.34s source, 17.163s processing, RTF 1.286. Reaching 0.8 requires processing below 10.672s, at least 6.491s or 37.82% less work. This is not a sustained-streaming result; repeated full-prefix encoder calls make streaming harder.

## What is now closed

| Candidate | Evidence | Decision |
|---|---|---|
| Untrained chunk-causal encoder, INT8 | Severe translation degradation and unstable completed states | Reject |
| Untrained chunk-causal encoder, FP32 | Stable sampled K/V/context but streaming chrF 38.51 -> 21.48/16.66 | Reject; training required |
| Native all-layer ARM64 decoder FFN | 9.29% faster decoder, 1.39% faster full pipeline; acoustic output differs substantially | Reject |
| Dynamic INT8 decoder FFN | 13 token edits and changed decisions/durations | Reject |
| Whole MNN encoder CPU | 2.35–3.47x warm runtime, high RSS | Reject |
| 17-partition FP16-weight TFLite encoder | 47.926s processing, RTF 3.592 | Reject |
| CPU QKV fusion | 2.4% full-pipeline improvement, below gate | Retain only as measured component |
| Combined projection fusion | 8.2% slower and output parity failed | Reject |
| CPU 2+2 overlap | 26.2% slower | Reject |
| ORT 1.32 vs 1.30 | 0.20% slower | Reject |
| Read-adaptive update cadence | 19.5% speed improvement on six clips, same ASR hypotheses | Research-only; insufficient speed and limited quality set |
| Two-layer direct named TPU FFN | Placement verified; only 2/24 layers, memory pressure, no causal end-to-end speed or waveform parity | Keep experimental; do not expand under current RAM budget |
| WebGPU/NNAPI synthesis | No useful Pixel accelerator placement | Reject |

Synthetic Vulkan GEMV wins and software-emulator GPU results are not real model speedups. The Pixel's real 48x1024x1024 source projection ran slower on Vulkan than CPU ORT, so do not promote that kernel. The direct TPU two-layer run does prove named TPU placement for those two FFNs, but not a full decoder or end-to-end gain.

## What the evidence says

1. The original encoder is not append-only: all 24 Shaw attention layers can change earlier states as new audio arrives. Dynamic activation quantization adds further drift.
2. Simply masking future attention keys stabilizes FP32 states in sampled layers but destroys translation quality. A correct incremental encoder must be trained or distilled for its causal/chunked dependency pattern.
3. The CPU decoder is not the only bottleneck. On the six-case ARM64 native FFN screen it was ~22.2% of total runtime; even eliminating it entirely could not reach that screen's 25% full-pipeline gate. On the separate physical Pixel EOF run, encoder, projections, and decoder together account for most of the measured compute.
4. Narrow kernels, projection fusion, CPU overlap, and runtime-version changes have not produced the required multi-fold improvement. Further isolated CPU-kernel tuning is not a credible route to RTF <0.8.

## Next legitimate research direction: architecture-level change

Do not alter or retrain the shipped checkpoint as part of an optimization patch. First prepare a separate, non-deployable research branch for a cache-compatible student encoder, teacher-distilled from the original full-prefix encoder:

- Teacher: current pinned SeamlessStreaming encoder and monotonic decoder.
- Student: chunk-causal/local-attention encoder with explicit left-context cache and bounded right lookahead; attention, convolution, and adaptor dependencies must all be cache-compatible.
- Training: teacher-forced translation loss plus teacher hidden-state/attention distillation, monotonic read/write supervision, and downstream acoustic-unit loss where available. Include quantization-aware training only after the FP32 student preserves quality.
- Data: properly licensed, diverse Mandarin-to-English speech/translation data with long continuous utterances, natural pauses, multiple speakers, and held-out lecture-style evaluation. Six concatenated short clips are regression tests, not a sufficient training or validation corpus.
- Evaluation: full-utterance translation quality, per-segment omissions/hallucinations, streaming read/write behavior, pre-EOF audio, first-audio delay, EOS, waveform intelligibility, memory, and full Pixel RTF. Compare against the unchanged teacher and existing mobile baseline.
- Cache proof: compare cached student execution against its own full-prefix execution across every layer and the adaptor, not just three sampled layers. Require exact or explicitly bounded numerical equivalence before any runtime cache is enabled.
- Promotion: host quality and cache gates first; then a packaged benchmark candidate; only then a physical Pixel test. No automatic deployment.

A second viable route is replacing the checkpoint with a smaller pretrained streaming model whose encoder is already trained for incremental execution. Evaluate license, language coverage, quality, memory, and actual device runtime before selecting one.

## Stop conditions

- No more untrained attention-mask experiments.
- No more decoder-only CPU kernels presented as the solution to the full RTF target.
- No expansion of the two-layer TPU experiment while current device memory pressure remains unresolved.
- No repackaging of the rejected staged encoder or NNAPI/WebGPU profiles.
- No APK/model-pack promotion based on synthetic throughput or host-only timing.

**Current conclusion:** the remaining gap is architectural, not a missing small kernel. The next meaningful milestone is a trained cache-compatible encoder or a different pretrained streaming model. This roadmap does not authorize training, change the production checkpoint, or request a phone test.
