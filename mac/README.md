# SeamlessStreaming — macOS benchmark (experimental)

Parallel to the Android `seamless/` app; code lives in `mac/`. Initial target: Apple Silicon MacBook Air M1, 8 GB, offline Mandarin-to-English speech-to-speech, sustained processing RTF <0.8 with audio before EOF and acceptable quality. **Physical M1 baseline now measured (offline only):** resident A/B/A RTF 2.380 cold, 2.497 novel length, 2.007 warm repeat, 2.270 aggregate; earlier one-shot best 1.511. None meets the <0.8 target, and the EOF-only test emitted no audio before EOF. Physical MLX node placement remains unconfirmed because that run had tracing disabled.

## Build and CI

[macOS ARM64 workflow](../.github/workflows/seamless-macos.yml) builds a native AppKit GUI plus a bundled arm64 Python/NumPy/ONNX Runtime 1.30.0 engine. It runs Python tests, compares the NumPy filterbank against Android's Java frontend, builds and ad-hoc signs a standalone app, and runs its packaged CLI on the pinned public Mandarin fixture with the actual projected model. Build and speech smoke are separate jobs/artifacts. GitHub's M1 VM is useful for CPU validation, not proof of physical GPU/ANE speed or availability. The latest matched Core ML synthesis experiment completed both translations and confirmed ORT node execution in UnitY2 and vocoder, but was rejected: Core ML synthesis was slower (RTF 5.703 vs CPU 5.206), changed one acoustic unit (643 vs 642), shortened output by 20 ms and failed the strict waveform parity screen. The UnitY2 graph split into 28 Core ML partitions and ran slower than CPU; vocoder alone was faster but too small to offset it. The cached-decoder Core ML experiment also failed at MLProgram compilation: the p_choose_layer Pow node in layer 23 produced an FP16 tensor shape/type that the Core ML compiler rejected. The candidate fell back to CPU, so its lower RTF is not a Core ML speedup; actual CoreML node events were zero. CPU and fallback speech output matched exactly. A cached-model diagnostic found 24 FP16 p_choose_layer Pow nodes, each computing the exact scalar 64^-0.5 = 0.125, while the other 48 SDPA Pow nodes already use FP32. The CI-only fold of those 24 operations to FP16 Constant(0.125) succeeded and preserved exact CPU output, but Core ML still failed MLProgram compilation with error -14. The remaining blocker is repeated zero-length attention Slice outputs across the decoder; the next diagnostic enumerates these graph values before deciding whether the Core ML route is viable. The encoder-only Core ML experiment was rejected at MLProgram compilation: 2,536/3,403 encoder nodes were marked supported, but the graph contains zero-length attention Slice tensors that Core ML cannot represent. Persistent mode uses one ONNX Runtime global thread pool shared by all model sessions. The previous CPU-only persistent run completed but was slow (5.38 processing RTF on the hosted macOS runner) and peaked at about 4.8 GiB RSS; treat this as a diagnostic host result, not M1 Air performance. Inspect actual job logs and reports; never claim pass merely because a workflow exists.

Model download in CI is pinned to existing Actions run 46083582838, artifact Seamless-projected-FP16-model-pack-EXPERIMENTAL. When the artifact expires, supply a replacement run containing the identical manifest. Model weights remain separately downloaded (noncommercial license). No runtime internet or dependencies installed on the user's Mac.

## Use (only when asked to test a verified build)

1. Download the build's `Seamless-Mac-Benchmark-arm64` artifact and unpack the nested app ZIP. Ad-hoc signed, not notarized; only approve this known app locally if macOS blocks first launch. Do not disable Gatekeeper globally.
2. Unzip the existing `seamless-projected-fp16-experimental.zip` to a folder (NOT the old incremental FP16 ZIP). Select that folder containing `sha256.json`. The engine checks the exact manifest and hashes every listed file before sessions load. No FP16 encoder add-on.
3. Select the same `1.wav` (mono 16 kHz signed PCM16), schedule **One pass: EOF only (not streaming)**, hardware **CPU only (reference)**, lifecycle **Persistent sessions (speed)**, CPU threads **4**, disable idle CPU spinning **unchecked**, trace **unchecked**. Press **Run WAV RTF benchmark** once. Do not run a sweep.
4. Copy report. Open result folder for translated WAV, float32 waveform, JSON and console. Output files are local in Application Support. If persistent execution fails, collect console first; staged EOF mode is a diagnostic fallback, not a fast path.

The app currently exposes CPU and experimental Core ML encoder, decoder and synthesis profiles; none is considered an optimization until matched end-to-end timing and exact speech parity pass. CI only runs the 3.7 GB real-model smoke on workflow dispatch or a push commit marked [model-smoke], and caches the extracted model pack for later smoke runs. The CI comparison is a diagnostic and does not establish live microphone streaming or Neural Engine placement. The app only processes WAV files, not microphone audio. 0.64/2.56 s prefix replay uses the original source-update policy with fresh source-conditioned caches at each update, not efficient stateful streaming. It computes only new filterbank frames, but re-encodes growing prefixes and re-prefills accepted tokens. Source timestamps are simulated; no real-time pacing.

## Metrics and limitations

Processing includes filterbank, actual model compute, stage overhead and staged lifecycle when selected; persistent initial session load, model verification and final close are separate. RSS is the process high-water mark (macOS bytes converted to MiB), not total unified-memory pressure. Core ML targeted graphs request MLProgram and chosen compute units; registered providers alone do not prove operator or Neural Engine placement. ORT profiling is restricted to the first two decoder calls for the current decoder-placement experiment because tracing every autoregressive step increased measured decoder time by roughly 9x. Optional trace gives ORT EP event counts/times; tracing changes timing and does not expose internal Core ML device placement. Existing INT8 encoder remains as baseline, FP16 decoder weights retained; no new quantization. Output completeness + exact token hash for known input are not broad quality validation.

Next: run host baseline/compare with parity gates, then investigate MLX/Metal native FP16 cached decoder, Core ML larger encoder/synthesis graphs, weight sharing and cache residency. Actual live streaming and sustained latency/thermal tests must follow. See HANDOFF.md.


## Separate MLX experimental build

The text-only MLX profile passed the hosted feasibility gate (RTF 7.103 -> 4.954, exact output waveform on the public fixture), but physical M1 speed is unknown. The separate MLX benchmark app requires macOS 14 or later, bundles ONNX Runtime 1.31.1 and MLX EP 0.31.0, and leaves the original CPU-only package unchanged. Source projections and text decoder use MLX; encoder, UnitY2 and vocoder remain on CPU. Both hardware choices use the same runtime. The original extracted model directory is reused without changes. Do not use the MLX floating/synthesis profile: fixed-input UnitY2 replay changed durations and acoustic unit count. Physical-device instructions are provided only after packaged smoke verification.


### ZIP extraction troubleshooting

If PyInstaller reports "slice is not valid mach-o file" while loading _internal/Python, framework symlinks may have been flattened during extraction or transfer. Extract the original inner ZIP with macOS `ditto -x -k` to a local Mac filesystem; do not copy the expanded .app through a filesystem or extractor that cannot preserve symlinks. Alternatively use the separately verified DMG distribution once available. The model directory and 1.wav can remain unchanged. The diagnostic is about app startup, not MLX speech parity.


### Latest physical resident benchmark (2026-12-02)

The v0.2.0 Resident A/B/A report passed its offline repeat and session-reuse checks. Physical M1 results: cold A RTF 2.380, different-length B RTF 2.497, repeated A RTF 2.007, duration-weighted aggregate RTF 2.270. The A repeat is byte-identical to the cold A, but the repeated RTF is still slower than the earlier single-run 1.511 result; the tests were not thermally controlled. The report is EOF-only: no audio was emitted before EOF. Model load (17.58 s cold) is excluded from processing RTF. Peak process RSS was 1.13 GiB, not total unified-memory use.

The report ran with profiling off. MLX EP is registered on the two decoder graphs, but physical MLX node events are zero/unavailable in this run. To verify physical placement, run one non-timed single-utterance MLX diagnostic with **Trace ORT provider execution checked** (do not enable Resident A/B/A). Keep persistent, EOF-only, four threads, quiet off, same 1.wav and model. Copy report; use MLX node events only to confirm placement, not timing. Do not download a new app or model.


### Prefix replay accounting and latest CI (2026-12-02)

The 256-frame offline prefix diagnostic now records committed acoustic-unit IDs separately from the IDs actually passed to the vocoder. A successful run requires exact equality, exact per-update CPU/MLX token and unit outputs, complete EOS, emitted-sample accounting, final unit hash, and waveform NRMS <=2%. This is an instrumentation invariant; the existing control flow already commits units only after the minimum-output threshold.

Source checks passed on commit 18da6e0 (80 tests, 2 skipped). The latest corrected original-model CPU/MLX prefix replay is running in [GitHub Actions](https://github.com/codaing/RTranslator/actions/runs/46810801641). It is a paced-arrival estimate from offline update timings, not live microphone capture or playback.

A standard ARM64 CPU/CoreML benchmark app build also passed at [run 46810801712](https://github.com/codaing/RTranslator/actions/runs/46810801712), artifact 15571231200. It bundles ORT 1.30.0 and is not the separate MLX experimental app; retain v0.2.0 for the physical MLX diagnostic.


### Corrected prefix diagnostic CI

The earlier full CPU/MLX prefix replay completed but its comparator hit a Python syntax error from an escaped newline in the source. Raw reports were uploaded, but that attempt is not a valid comparison. The corrected run is [46813203988](https://github.com/codaing/RTranslator/actions/runs/46813203988): source checks passed, and the MLX FP16 preflight passed with real MLX node execution and CPU fallback disabled. The original-model 256-frame replay and strict per-update speech parity comparison are running. Results are not yet available.


### Prefix replay and MLX numerical diagnosis (2026-12-02)

The first complete 256-frame prefix replay was far slower than real time. The non-capture hosted run measured CPU RTF 26.14 and MLX RTF 12.38; its serial paced-arrival estimate placed first audio at 100.5 s CPU / 61.5 s MLX for a 15.298 s clip, with 387.4 s / 177.0 s post-EOF tails. This is hosted ARM64, not physical M1, and not comparable to single-pass RTF.

A final-prefix capture found exact text tokens across all six updates and exact UnitY2 characters/durations, but one acoustic unit differed (1301 vs 2411). Decoder feature NRMS was 0.139%; the competing UnitY2 logits were almost tied (top1/top2 margins 0.000106 CPU and 0.001655 MLX). Waveform NRMS was 9.55%. This is a near-tie sensitivity in acoustic-unit selection, not translation-text divergence. The MLX EP documents that CPU and MLX floating-point reductions are not bit-identical and long greedy outputs can diverge at near-tied logits.

The next MLX diagnostic now captures the EP's claim/fallback summary and Perfetto trace, alongside ORT placement tracing. See [MLX placement workflow](https://github.com/codaing/RTranslator/actions/runs/46814892989). The follow-up will sweep decoder layer grouping and stable cross-attention cache behavior without changing model weights.
