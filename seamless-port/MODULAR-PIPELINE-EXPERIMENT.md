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
