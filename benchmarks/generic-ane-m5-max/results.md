# Native ONNX CPU / ANE comparison

All latency numbers below are **engine-timed complete native requests**, not HTTP/client latency. “ANE requested” permits CPU fallback; hardware evidence is reported separately. Ratios are CPU median / ANE-requested median, so values above one favor the ANE-requested path.

| Model | CPU threads CPU / ANE | CPU p50 / p95 ms | ANE requested p50 / p95 ms | CPU / ANE ratio [95% CI] | Peak RSS MiB CPU / ANE | Strict quality | ANE predictions CPU / ANE | Hardware |
|---|---:|---:|---:|---:|---:|---|---:|---|
| Indra OCR | 8 / 4 | 158.2 / 165.8 | 114.0 / 131.7 | 1.39 [1.34–1.42] | 411 / 526 | PASS | 0 / 1661 | observed |
| CLIP ViT-B/32 | 4 / 2 | 56.4 / 85.9 | 96.6 / 109.0 | 0.58 [0.55–0.81] | 983 / 1,777 | FAIL (exact) | 0 / 756 | observed |
| Whisper Tiny | 12 / 8 | 189.2 / 198.1 | 276.8 / 300.2 | 0.68 [0.66–0.70] | 809 / 1,708 | PASS | 0 / 504 | observed |
| Depth Anything V2 Small | 18 / 18 | 235.3 / 264.6 | 190.6 / 209.2 | 1.23 [1.20–1.31] | 1,439 / 1,162 | FAIL (exact) | 0 / 1076 | observed |

p50 is the median of round medians; p95 pools the measured requests and is descriptive. The 95% interval resamples paired rounds, not individual requests. Peak RSS is the median process high-water mark across rounds, including loading/warmup and harness allocations; it excludes memory in external Core ML services and does not represent whole-device RAM.

## First-use cost and sequential rate

| Model | CPU load + first request s: first / cached | ANE load + first request s: first / cached | Sequential requests/s CPU / ANE | Whisper RTF CPU / ANE |
|---|---:|---:|---:|---:|
| Indra OCR | 0.272 / 0.259 | 9.693 / 1.001 | 6.32 / 8.78 | — |
| CLIP ViT-B/32 | 0.314 / 0.338 | 8.296 / 1.708 | 17.73 / 10.35 | — |
| Whisper Tiny | 0.438 / 0.426 | 3.014 / 0.837 | 5.28 / 3.61 | 0.0301 / 0.0440 |
| Depth Anything V2 Small | 0.355 / 0.355 | 8.728 / 0.709 | 4.25 / 5.25 | — |

“First” is the first registered process; “cached” is the median of subsequent fresh-process observations. These include session loading and the first request, rather than only warm inference. They are empty-plugin-cache measurements only when the run plan established a dedicated empty cache; OS and global compiler caches are not flushed. Requests/s is 1000 / warm median milliseconds for sequential requests, not concurrent serving capacity. Whisper RTF is complete transcription latency / audio duration, with lower values better.

## Quality and claim qualification

- **Indra OCR:** Exact complete page text, Markdown, ordered lines, block kinds and orientation are required. PASS: warm latency improved for the declared fixture with exact outputs and corroborated ANE activity.
- **CLIP ViT-B/32:** Ordered labels match; worst absolute score difference 0.001475. Unqualified under the exact-output contract; timing differences remain diagnostic.
- **Whisper Tiny:** Complete text, language and generated-token count match exactly. Regressed: warm latency is slower despite exact outputs and corroborated ANE activity.
- **Depth Anything V2 Small:** Dimensions/units match; worst range-normalized RMSE 0.003795; worst absolute value difference 0.020568. Unqualified under the exact-output contract; timing differences remain diagnostic.

Numeric agreement is descriptive: matching label order or a small depth error does not turn an exact-output failure into an approved tolerance. Changed-output candidates and slower candidates retain their measured timings.

## Boundaries and limitations

- Inputs, model artifacts, thread settings, source and executable hashes, round order and quality policy are registered in `plan.json`; per-process JSON and logs preserve raw results and failures.
- File reads and image decoding are excluded. Whisper WAV decoding and feature extraction are included in its complete transcription timer. Session loading is reported separately. Snapshot construction and JSON serialization are excluded.
- The same original FP32 model assets are used for both paths. Indra uses its adapter-specific FP16 recognition policy; generic Core ML can use lower precision internally. This is a disclosed precision trade-off, not a bitwise arithmetic-equivalence claim.
- One fixture per task is a regression/measurement workload, not an OCR, classification, speech or depth-accuracy corpus. Local desktop load and clocks are uncontrolled.
- Hardware counts come from separate post-warmup system-wide captures. The public ANE table is used when available; its internal counterpart is only a fallback, never added to it. A zero-count CPU control plus ANE predictions and joined ANE-preferred executed partitions corroborate activity; this is not process-exclusive utilization telemetry.
- Missing evidence is PENDING/UNPROVEN. ANE-requested configuration alone, Core ML provider execution, or a favorable timing ratio cannot qualify an ANE speedup.

This report is generated from the retained native summaries and separate evidence by `scripts/report_models.py`.
