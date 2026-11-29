# SeamlessStreaming — macOS benchmark (experimental)

Parallel to the Android `seamless/` app; code lives in `mac/`. Initial target: Apple Silicon MacBook Air M1, 8 GB, offline Mandarin-to-English speech-to-speech, sustained processing RTF <0.8 with audio before EOF and acceptable quality. **No speed or physical-M1 result claimed yet.**

## Build and CI

[macOS ARM64 workflow](../.github/workflows/seamless-macos.yml) builds a native AppKit GUI plus a bundled arm64 Python/NumPy/ONNX Runtime 1.30.0 engine. It runs Python tests, compares the NumPy filterbank against Android's Java frontend, builds and ad-hoc signs a standalone app, and runs its packaged CLI on the pinned public Mandarin fixture with the actual projected model. Build and speech smoke are separate jobs/artifacts. GitHub's M1 VM is useful for CPU validation, not proof of physical GPU/ANE speed or availability. The current matched CI experiment runs the same public Mandarin fixture through persistent CPU and Core ML encoder sessions, with ORT tracing enabled on both. It requests CPU+Neural Engine compute units, requires at least one encoder node-kernel event assigned to CoreMLExecutionProvider, and gates exact token IDs, exact acoustic-unit IDs, waveform length and <=2% waveform NRMS. This proves ORT graph assignment, not internal ANE placement. Persistent mode uses one ONNX Runtime global thread pool shared by all model sessions. The previous CPU-only persistent run completed but was slow (5.38 processing RTF on the hosted macOS runner) and peaked at about 4.8 GiB RSS; treat this as a diagnostic host result, not M1 Air performance. Inspect actual job logs and reports; never claim pass merely because a workflow exists.

Model download in CI is pinned to existing Actions run 46083582838, artifact Seamless-projected-FP16-model-pack-EXPERIMENTAL. When the artifact expires, supply a replacement run containing the identical manifest. Model weights remain separately downloaded (noncommercial license). No runtime internet or dependencies installed on the user's Mac.

## Use (only when asked to test a verified build)

1. Download the build's `Seamless-Mac-Benchmark-arm64` artifact and unpack the nested app ZIP. Ad-hoc signed, not notarized; only approve this known app locally if macOS blocks first launch. Do not disable Gatekeeper globally.
2. Unzip the existing `seamless-projected-fp16-experimental.zip` to a folder (NOT the old incremental FP16 ZIP). Select that folder containing `sha256.json`. The engine checks the exact manifest and hashes every listed file before sessions load. No FP16 encoder add-on.
3. Select the same `1.wav` (mono 16 kHz signed PCM16), schedule **One pass: EOF only (not streaming)**, hardware **CPU only (reference)**, lifecycle **Persistent sessions (speed)**, CPU threads **4**, disable idle CPU spinning **unchecked**, trace **unchecked**. Press **Run WAV RTF benchmark** once. Do not run a sweep.
4. Copy report. Open result folder for translated WAV, float32 waveform, JSON and console. Output files are local in Application Support. If persistent execution fails, collect console first; staged EOF mode is a diagnostic fallback, not a fast path.

The app currently exposes CPU and experimental Core ML encoder-only modes; the CI comparison is a diagnostic and does not establish live microphone streaming or Neural Engine placement. The app only processes WAV files, not microphone audio. 0.64/2.56 s prefix replay uses the original source-update policy with fresh source-conditioned caches at each update, not efficient stateful streaming. It computes only new filterbank frames, but re-encodes growing prefixes and re-prefills accepted tokens. Source timestamps are simulated; no real-time pacing.

## Metrics and limitations

Processing includes filterbank, actual model compute, stage overhead and staged lifecycle when selected; persistent initial session load, model verification and final close are separate. RSS is the process high-water mark (macOS bytes converted to MiB), not total unified-memory pressure. Core ML encoder requests MLProgram and chosen compute units; registered providers alone do not prove operator or Neural Engine placement. Optional trace gives ORT EP event counts/times; tracing changes timing and does not expose internal Core ML device placement. Existing INT8 encoder remains as baseline, FP16 decoder weights retained; no new quantization. Output completeness + exact token hash for known input are not broad quality validation.

Next: run host baseline/compare with parity gates, then investigate MLX/Metal native FP16 cached decoder, Core ML larger encoder/synthesis graphs, weight sharing and cache residency. Actual live streaming and sustained latency/thermal tests must follow. See HANDOFF.md.
