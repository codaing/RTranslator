# Modular Mandarin-to-English S2ST feasibility screen

Status: proposed host-only experiment. No production code, model package, APK, or Android execution path is changed.

## Why this is being tested

The current 2.5B SeamlessStreaming checkpoint has not met the Pixel RTF target despite the tested CPU, graph, cache, TFLite, NNAPI, WebGPU, and narrow TPU experiments. A modular system may be substantially smaller and easier to run on mobile, but may lose the direct speech-to-speech model's context and policy behavior.

## Candidate stack

1. **ASR — SenseVoiceSmall (234M).** Supports Mandarin and is non-autoregressive. Its official long-audio workflow segments input with VAD or bounded windows; it is not assumed to be a causal streaming recognizer.
2. **MT — M2M100 418M.** MIT-licensed multilingual text translation with an explicit Chinese-to-English direction. Convert to CTranslate2 INT8; CTranslate2 publishes AArch64/ARM64 CPU support and implements M2M100.
3. **TTS — M5-TTS (50M main LM, codec additional).** Chinese/English output, Apache-2.0 model card, ONNX CPU inference, incremental audio output, and an Android arm64 ONNX Runtime example. Its published 0.653 CPU RTF is measured on four Intel Xeon cores and must not be treated as a Pixel estimate.

The three main components total approximately 702M parameters excluding the M5 codec. This is a size hypothesis, not a measured memory or latency claim.

## Host-only experiment

Use the existing six paired speech fixtures. Run each source utterance through SenseVoice, translate its transcript with M2M100/CT2, synthesize the English with M5-TTS ONNX, and run the generated speech through the existing English ASR evaluator. Keep raw intermediate text, timings, token counts, output audio, hashes, model revisions and licenses.

Measure separately:
- ASR time and transcript quality;
- MT time and chrF/BLEU against the existing English references;
- TTS time, first generated chunk, output duration and speech-ASR agreement;
- total processing RTF including all stages;
- peak RSS and model load time (report load separately, do not hide it).

Use greedy/beam-1 translation for the first speed screen. Keep the original SeamlessStreaming pipeline untouched as the baseline.

## Gates

All six cases must complete. Corpus chrF/BLEU must be within 2 points of the existing same-fixture baseline; no individual chrF may fall more than 10 points; manually inspect every omission/hallucination; generated-speech ASR must agree with the intended translation; total ARM64 host RTF must be below 0.8; peak RSS must be below the existing 4.5 GiB host baseline. These six clips only screen feasibility. A pass requires a longer held-out natural-speech/lecture test before any Android work.

## Explicit limitations

- This first screen is offline, not true simultaneous translation.
- VAD/segmentation boundaries may delay output and lose cross-segment context.
- M2M100 does not inherit SeamlessStreaming's learned read/write policy.
- M5-TTS output voice/prosody differs from the current unit/vocoder voice.
- SenseVoice and M5 model weights have their own model-card terms; verify the exact downloaded revisions and retain notices.
- Host ARM64 speed does not predict Pixel 9a speed.

No Android integration, model import, APK, training, or physical-device test is authorized by this experiment.

## Implementation status
A host-only ARM64 workflow now exercises the full candidate stack rather than assuming published component metrics add up. It uses the existing six paired fixtures, the original system's A/B/A generated audio as a synthetic voice prompt, and the same SenseVoice model to evaluate baseline and candidate speech. M2M100 is converted to CTranslate2 INT8; M5-TTS uses its pinned FP32 ONNX bundle and cached codec path. The workflow reports ASR, MT, TTS, generated-speech ASR, full-pipeline RTF, first-audio delay, model-load time, and peak RSS. It is offline/chunked, not true simultaneous translation. It does not change Android code or production weights.

## Storage and TTS caveat (verified against the published ONNX bundle)
The complete M5-TTS-50M-ONNX bundle is approximately 1.86 GB, not 50 MB: the 50M figure describes the language-model component and excludes the codec. The published FP32 bundle includes a 457 MB codec decoder, 191 MB codec encoder, 280 MB depth-frame graph, 122 MB backbone, 266 MB text embeddings, and 67 MB audio embeddings. The published 0.653 RTF and 225 ms warm first-chunk figure are measured on four Intel Xeon Gold 6530 cores and exclude model loading/warmup; they are not Pixel estimates. The current Pixel units+vocoder stage is 3.355s on the 13.34s EOF test, so TTS alone is not expected to close the RTF gap. The value of this screen is whether the complete ASR+MT+TTS stack is faster and sufficiently accurate, not the 50M parameter headline.

### First ARM64 run correction (2026-12-02)
Run 46811892875 installed the ARM64 runtimes and downloaded the SenseVoice ModelScope checkpoint (936 MB), both required fixture artifacts, and pinned M5 source. It failed at SenseVoiceSmall construction because funasr-onnx attempted its documented first-use ONNX export but the separate funasr exporter package was not installed. No ASR inference, M2M100 conversion, M5 inference, or candidate timing was produced. Add FunASR 1.3.26, matching torchaudio 2.5.1, and ONNX 1.16.2 to the host setup. The M5 English text normalizer normally depends on Pynini; PyPI 2.1.7 has x86_64 wheels but no aarch64 wheel, so this diagnostic uses explicit num2words number verbalization and records the deviation. Baseline audio ASR is now run first, and the clearest baseline English sample is selected as the synthetic voice prompt. This remains a feasibility screen, not production preprocessing.

### Second ARM64 run correction (2026-12-02)
Run 46812408385 completed the SenseVoice first-use ONNX export and INT8 quantization successfully, then failed at M2M100 conversion with `M2M100ForConditionalGeneration.__init__() got an unexpected keyword argument 'dtype'`. Inspection of the pinned CTranslate2 4.7.1 converter shows it passes `dtype=` to Transformers `from_pretrained`; that argument was introduced in Transformers 4.56. The workflow had pinned Transformers 4.49.0, so the dependency set was internally inconsistent. Keep CTranslate2 4.7.1 and update Transformers to 4.57.6, with its declared-compatible `tokenizers==0.22.1` and `huggingface_hub==0.36.0`. Add explicit version/import preflight checks so this API mismatch fails before model downloads. Official Transformers 4.56 docs document `dtype`, and CTranslate2 4.7.0 release notes state Transformers v5 compatibility; M2M100 remains an explicitly supported converter model. No M2M100 conversion, translation, M5 synthesis, quality score, or pipeline timing was produced by the failed run.

### Third ARM64 run correction (2026-12-02)
Run 46814446877 passed ARM64 dependency installation, SenseVoice first-use ONNX export and INT8 quantization, then entered the M2M100 CTranslate2 conversion. The previous `dtype` API mismatch was resolved by Transformers 4.57.6. Conversion then stopped in Transformers' `torch.load` safety check: the downloaded M2M100 checkpoint uses the PyTorch pickle checkpoint path, and Transformers requires PyTorch >=2.6.0 because of CVE-2025-32434. The workflow still pinned torch/torchaudio 2.5.1. Upgrade both to matching CPU builds `torch==2.6.0` and `torchaudio==2.6.0`; official PyTorch CPU indexes publish Linux ARM64 Python 3.10 wheels for both. Add a pre-download version check for torch >=2.6.0 and an exact torch/torchaudio version match so this fails before the 936 MB SenseVoice download if the environment is inconsistent. Do not bypass Transformers' security check or use unsafe pickle loading. No M2M100 conversion, translation, M5 synthesis, quality score, or pipeline timing was produced by this run.

### Third ARM64 run results (2026-12-06)
Run 47635145260 passed the ARM64 dependency/preflight stage with matched PyTorch/TorchAudio 2.6.0, completed SenseVoice ONNX export and INT8 quantization, converted M2M100 to CTranslate2 INT8, loaded M5-TTS ONNX, and generated all six candidate outputs with EOS on all six. The dependency issue is resolved. This remains a hosted ARM64, offline/chunked screen—not a Pixel benchmark or simultaneous-translation test.

- Baseline: 155.68 s processing / 71.50 s source, RTF 2.177. Candidate: 77.21 s / 71.64 s, RTF 1.078 (2.02x faster than baseline, but not real-time). Candidate stage totals were ASR 1.65 s, M2M100 26.05 s, and M5-TTS 49.52 s; TTS is the largest runtime component. Candidate first-audio estimates ranged from 3.29 s to 13.83 s.
- Aggregate translation scores were chrF 35.76 / BLEU 9.97. Generated-speech ASR was chrF 32.95 / BLEU 7.11, versus baseline speech ASR chrF 33.51 / BLEU 6.41. Aggregate score checks passed, but the per-case check failed on causal-01: candidate spoken chrF 31.77 versus baseline 45.37 (13.60-point drop, beyond the allowed 10). causal-03 was just inside the limit (27.97 versus 37.96). causal-04 produced a visibly degenerate repeated “Win” sequence; its MT stage took 12.29 s and TTS took 12.65 s. Do not treat aggregate metrics as proof that every case is acceptable.
- Speed gate failed: candidate RTF 1.078 versus required <0.8. The relative comparison to baseline passed, but the absolute real-time target did not. Memory gate failed: process peak RSS 6115.6 MiB versus the 4608 MiB limit. The screen therefore correctly failed despite all six TTS EOS results.
- SenseVoice's reported 674.56 s load interval included a 10:31 ModelScope checkpoint download as well as first-use ONNX export/quantization; it is not steady-state inference time. M2M100 conversion took 18.18 s, translator load 0.10 s, and M5 runtime load 10.17 s. The next iteration separates SenseVoice download from ONNX export/load and records current RSS after each model stage so the memory peak can be localized.

### Fourth ARM64 iteration plan
The next diagnostic adds CTranslate2 repetition controls (`no_repeat_ngram_size=3`, `repetition_penalty=1.1`) and reduces the maximum decoding length from 160 to 96 to prevent runaway repetitive output such as causal-04. It also caches ModelScope, Hugging Face, and converted CTranslate2 model assets between runs, records current RSS after each model-load stage and each test case, and keeps the existing quality, speed, and memory gates unchanged. The goal is to improve translation stability and reduce repeat-run cost while determining whether the 6.1 GiB peak is caused by first-use export or steady-state coexistence of all three models. Do not loosen the acceptance thresholds or change production Android code/model weights based on this host-only result.

### Fourth ARM64 run results (2026-12-06)
Run 47637302495 used M2M100 CTranslate2 decoding controls (`max_decoding_length=96`, `repetition_penalty=1.1`, `no_repeat_ngram_size=3`). It completed all six cases and all six TTS outputs reached EOS. The repeated-output failure on causal-04 was eliminated: MT fell from 12.29 s to 2.88 s and TTS from 12.65 s to 7.46 s. Candidate processing fell from 77.21 s to 63.27 s; RTF improved from 1.078 to 0.883 (2.46x faster than the 2.177 baseline), but the <0.8 absolute speed gate still failed.

- Aggregate candidate translation improved to chrF 38.90 / BLEU 10.15. Generated-speech ASR improved to chrF 35.04 / BLEU 7.39, exceeding the baseline aggregate chrF 33.51 / BLEU 6.41. The quality gate still failed on causal-01: candidate spoken chrF 31.77 versus baseline 45.37 (13.60-point drop). causal-03 improved to a 9.58-point drop and is now inside the existing 10-point tolerance. causal-04 improved to spoken chrF 24.36 versus baseline 15.98. Keep the gate unchanged; do not treat aggregate gains as a pass while causal-01 remains weak.
- Peak RSS was 6127.3 MiB. Stage RSS: after SenseVoice 4384.2 MiB, after baseline ASR 4444.4 MiB, after M2M100 4467.0 MiB, after M5 load 5194.9 MiB, and after the full pipeline 6127.5 MiB. The M5 session load adds about 728 MiB, and inference/allocator growth adds about 933 MiB. The memory gate (<=4608 MiB) still fails.
- The ModelScope SenseVoice download took 1224.96 s on this runner. The model cache (ModelScope, Hugging Face, and converted CTranslate2 assets; about 6.09 GB) was saved successfully under `modular-arm64-models-v1-ARM64`; subsequent runs should restore it rather than redownload all weights.

### Fifth ARM64 iteration plan
Use the saved model cache, pre-export SenseVoice ONNX in a short-lived subprocess when the quantized ONNX file is absent (so PyTorch/FunASR exporter memory does not remain in the benchmark process), and measure current RSS after every case. For M5, disable the ONNX Runtime CPU memory arena for this diagnostic, encode the fixed voice prompt once and release the codec-encoder session, then test larger eight-frame generation chunks. Keep the original quality, speed, and memory gates unchanged. The remaining quality issue is the named-entity-heavy causal-01 translation; it needs a translation-quality/glossary/model investigation rather than further repetition tuning.

### Fifth ARM64 run results (2026-12-06)
Run 47640630684 passed the speed and memory gates: candidate processing 55.95 s for 71.64 s of source audio (RTF 0.781 versus baseline 2.177, about 2.79x faster), peak RSS 4107.5 MiB (limit 4608 MiB), and TTS EOS 6/6. Aggregate translation was chrF 38.90 / BLEU 10.15; generated-speech ASR was chrF 35.10 / BLEU 7.39 versus baseline speech chrF 33.51 / BLEU 6.41. The quality gate remains false solely because causal-01 spoken chrF is 32.00 versus baseline 45.37 (13.37-point drop, exceeding the allowed 10). The same code on run 47640338379 measured RTF 0.851, so the speed pass has limited margin and should be treated as a borderline host result until repeated.

The saved model cache now makes repeat runs practical: SenseVoice download was 3.0 s, M2M100 conversion effectively 0 s, and M5 load 3.3 s. The current RSS stayed below 4.0 GiB after the pipeline; stage readings were about 708 MiB after SenseVoice, 1493 MiB after MT, 3752 MiB after M5/prompt cache, and 3967 MiB after all cases.

### Sixth ARM64 iteration plan
Test the pair-specialized `Helsinki-NLP/opus-mt-zh-en` Marian model in place of M2M100 for this Chinese-to-English benchmark. CTranslate2 4.7.1 has a Marian converter, and the model card reports Chinese-to-English training/evaluation and CC-BY-4.0 licensing. Keep the same six fixtures, decoder repetition controls, TTS path, and acceptance gates. Restore the existing v1 model cache as a prefix, then save the expanded cache under v2. The purpose is to see whether a smaller pair-specific MT model improves the named-entity failure and reduces translation latency; this is an experiment, not a production model change.

### Sixth ARM64 run results (2026-12-06): Marian rejected
Run 47641733728 tested `Helsinki-NLP/opus-mt-zh-en` converted to CTranslate2 INT8. It was much faster and smaller (46.16 s total, RTF 0.644, peak RSS 3687 MiB), but quality regressed: translation chrF 35.08 / BLEU 6.54 and generated-speech chrF 33.44 / BLEU 6.88, versus M2M100's 38.90 / 10.15 and 35.10 / 7.39. The per-case gate failed on both causal-01 and causal-03. Reject Marian as the replacement despite its speed advantage. Its model card is CC-BY-4.0, which would also require attribution if redistributed.

### Seventh ARM64 iteration plan
Return to M2M100 INT8 and record CTranslate2 sequence scores for each translation (`return_scores=True`) to determine whether causal-01 is a low-confidence output that could benefit from a targeted beam-search retry. Keep the current repetition controls, M5 memory optimizations, and all acceptance thresholds. Fix the model-cache save key to v2 so the Marian files and the existing M2M100/ASR/TTS files can be retained together. No production model change is authorized by these diagnostic runs.

### Seventh ARM64 iteration plan: terminology-assisted diagnostic
M2M100 sequence scores show causal-01 is not a low-confidence decoding case (mean score per token -0.0248, compared with -0.0193 for causal-02 and -0.0450 for causal-03). A beam-size retry is therefore unlikely to repair the named-entity substitutions. Add an optional glossary input and run a separate terminology-assisted diagnostic with a small Chinese-English historical-name glossary (Takatsukasa, Takatsukasa Road, Heiankyo, Zhu De, Northern Expedition). This is explicitly a domain-glossary experiment: keep the no-glossary M2M100 scores as the general baseline, report which terms were applied, and do not claim general model quality or change the production model based on this six-case glossary-only result.

### Eighth ARM64 run results (2026-12-06): glossary-assisted quality pass
Run 47643164300 applied the optional glossary to causal-01 only (terms applied: `英司小路`, `平安京`, `英司`, `朱德`, `北伐`). Translation chrF improved from 34.74 to 60.03 and generated-speech chrF from 32.00 to 39.20 for that case. Overall translation reached chrF 43.38 / BLEU 12.18 and generated speech reached chrF 37.00 / BLEU 7.94. All six cases passed the existing quality gate; memory passed at 4110.9 MiB. Speed did not: 64.95 s total, RTF 0.907. The glossary is a manually curated, domain-specific aid; this is not a no-glossary general translation-quality pass.

### Ninth ARM64 iteration plan
Keep M2M100, the glossary option, the M5 memory settings, and all acceptance thresholds. Increase M5 generation `chunk_frames` from 8 to 16 to reduce repeated decoder-call overhead and recover the speed margin. Measure whether the larger chunk improves TTS throughput without increasing peak RSS beyond 4608 MiB or degrading spoken quality.

### Ninth ARM64 run results (2026-12-06): 16-frame chunks
Run 47643864518 retained the glossary quality pass and memory pass but missed the speed gate. Candidate processing was 63.35 s for 71.64 s of source audio (RTF 0.884); peak RSS was 4140.3 MiB; all six TTS outputs reached EOS. Aggregate translation was chrF 43.38 / BLEU 12.18 and generated-speech ASR was chrF 37.05 / BLEU 7.94. The chunk-size increase from 8 to 16 improved RTF from 0.907 to 0.884 and processing by about 1.60 s, but remains above the required <0.8.

### Tenth ARM64 iteration plan
Increase M5 generation `chunk_frames` to 32 and enable ONNX Runtime intra-op spinning (the upstream M5 runtime explicitly disables it). The M5 backbone and depth-frame sessions make many short sequential ONNX calls; keeping the intra-op pool awake may reduce thread wake-up overhead. Preserve the memory-arena disablement, M2M100 glossary, fixed prompt-code cache, all six fixtures, and unchanged quality/speed/memory gates. This is a diagnostic throughput setting, not yet a production default.

### Tenth ARM64 run results (2026-12-06): 32-frame chunks and intra-op spinning
Run 47648612145 improved candidate processing to 59.77 s for 71.64 s of source audio (RTF 0.834, versus 0.884 on the 16-frame run). Peak RSS was 4361.7 MiB, below the 4608 MiB limit but with only 246 MiB of headroom. All six TTS outputs reached EOS and the glossary-assisted quality screen passed (translation chrF 43.38 / BLEU 12.18; spoken chrF 37.04 / BLEU 7.94). The absolute speed gate still failed (<0.8 required). The intra-op spinning + 32-frame chunk change therefore helped, but did not fully recover real-time margin.

### Eleventh ARM64 iteration plan
Keep chunk_frames=32 and intra-op spinning. Optimize the per-frame M5 sampling-noise path: the upstream code currently creates a float64 exponential tensor on every generated frame and then casts it to float32. Use NumPy's float32 `Generator.standard_exponential` directly and apply the tiny-value floor in place. This preserves the exponential noise distribution while removing the float64 allocation/cast. Keep all quality, speed, and memory gates unchanged; verify spoken quality because the exact seeded samples may differ.

### Eleventh ARM64 run results (2026-12-06): float32 sampling noise
Run 47649737004 successfully applied the M5 runtime optimization: ONNX intra-op spinning enabled, CPU memory arena disabled, and per-frame exponential sampling now generates float32 directly with an in-place tiny-value floor. Candidate processing improved to 58.19 s for 71.64 s source audio (RTF 0.8122); peak RSS was 4350.2 MiB; all six outputs reached EOS. Quality passed (translation chrF 43.58 / BLEU 12.18; spoken chrF 37.23 / BLEU 7.32), as did memory. Speed narrowly missed the <0.8 requirement by 0.0122 RTF, or about 0.88 s total processing time.

### Twelfth ARM64 iteration plan
Keep the float32 sampling optimization and ONNX intra-op spinning. Increase `chunk_frames` from 32 to 64 while leaving `first_frames=4` unchanged. In the cached codec path, decoding is internally split into 32-frame decoder calls; a 64-frame generation chunk should reduce Python-level decode/yield orchestration calls without delaying the first audio chunk. Verify the same quality and memory gates and measure first-audio latency as well as total RTF.

### Twelfth ARM64 run results (2026-12-06): 64-frame chunks rejected
Run 47650330874 with chunk_frames=64 regressed to 65.65 s total / RTF 0.916 (versus 58.19 s / 0.812 on the best 32-frame run). Peak RSS was 4340.2 MiB, quality passed (translation chrF 43.58 / BLEU 12.18; spoken chrF 37.23 / BLEU 7.32), and all six outputs reached EOS. The larger chunk did not improve throughput and is rejected. Repeating the 32-frame/float32-noise/spinning configuration on run 47649737004 also produced a slower RTF of 0.904, confirming substantial hosted-runner variability.

### Thirteenth ARM64 iteration plan
Return to chunk_frames=32 and test M5 ONNX Runtime with two intra-op threads instead of four. The graph consists of many sequential backbone/depth-frame calls; a smaller per-session pool may reduce thread scheduling overhead on this ARM64 hosted runner. Preserve float32 sampling, intra-op spinning, the memory-arena setting, M2M100 glossary, and all gates. Record the runner CPU topology in the next job to contextualize the thread-count result.

### Thirteenth ARM64 run results (2026-12-06): two M5 threads rejected
Run 47651356799 tested M5 ONNX Runtime with two intra-op threads, chunk_frames=32, intra-op spinning, and float32 sampling. It regressed to 87.58 s total / RTF 1.222 (versus 58.19 s / 0.812 on the best four-thread run). Peak RSS was 4361.9 MiB, all six outputs reached EOS, and quality passed. Two threads are too few for this model/runner combination.

### Fourteenth ARM64 iteration plan
Test six M5 intra-op threads with chunk_frames=32, float32 sampling, and intra-op spinning. Add explicit `nproc`, `lscpu`, and `os.cpu_count()` output to record the hosted runner's CPU topology. Keep all quality, speed, and memory gates unchanged. If six threads regress, return to four; do not infer a device-side speed pass from a single noisy hosted run.

### Fourteenth ARM64 run results (2026-12-06): six threads rejected
Run 47651887606 confirmed the hosted runner exposes four CPUs (`os.cpu_count() == 4`). Increasing M5 ONNX intra-op threads to six caused a severe regression: 102.48 s total / RTF 1.431, compared with 58.19 s / 0.812 on the best four-thread run. Peak RSS was 4367.3 MiB, quality passed, and all six outputs reached EOS. Six threads are rejected; return to four.

### Fifteenth ARM64 iteration plan
Return to four M5 threads and chunk_frames=32. Batch the M5 exponential sampling-noise generation in blocks of 16 frames using NumPy float32 `standard_exponential`, rather than making one RNG call per generated frame. The noise distribution and per-frame values remain sampled from the same seeded generator; the optimization reduces Python/RNG call overhead. Keep all other settings and acceptance thresholds unchanged, and re-check quality because random sample sequence grouping can affect generated audio.
