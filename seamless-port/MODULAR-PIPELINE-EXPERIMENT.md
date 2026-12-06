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
