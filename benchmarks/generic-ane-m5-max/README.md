# Generic ONNX CPU / ANE comparison on M5 Max

The shared backend now attempts CPU+ANE execution for all four adapters and
exposes a graph-agnostic Rust tensor API. The experiment confirms ANE activity
for each model. **Only Indra improves warm latency while matching the declared
outputs exactly.** Whisper is slower; CLIP and depth change numerical outputs,
so their timing comparisons are unqualified under the strict exact-output policy.
CPU remains the default.

| Model | CPU warm median | ANE-requested warm median | CPU / ANE ratio | Declared-output agreement |
|---|---:|---:|---:|---|
| Indra OCR | 158.2 ms | 114.0 ms | 1.39× | Exact |
| CLIP ViT-B/32 | 56.4 ms | 96.6 ms | 0.58× | Same ordered labels; scores differ |
| Whisper Tiny | 189.2 ms | 276.8 ms | 0.68× | Exact transcript, language and token count |
| Depth Anything V2 Small | 235.3 ms | 190.6 ms | 1.23× | Same dimensions/units; values differ |

See [the full generated tables](results.md) for p95, paired-round intervals,
CPU thread settings, process peak RSS, startup costs, sequential rate, speech
real-time factor, numerical differences and hardware counters. These are
**engine-timed complete native tasks**, excluding file reads, image decoding,
session loading and JSON serialization. Whisper includes WAV decoding and
feature extraction. They are not HTTP/client latency or concurrent capacity.

## Workload and method

Apple M5 Max, 128 GiB, macOS 27.2.1 (26B131), Rust 1.99.0, `ort` 2.0.0-rc.12,
ONNX Runtime 1.24.2 (`058787c`, Release). Each task uses six balanced fresh-process
CPU/ANE rounds, two excluded warmups and five measured requests per process.
CPU thread settings come from the retained exploratory screens. The CPU control
keeps each adapter's previous allocation-pattern policy. Ratios and 95% intervals
resample paired round medians with 10,000 fixed-seed bootstrap draws; pooled p95
is descriptive. Background desktop load and clocks were uncontrolled.

All paths use the original pinned FP32 assets listed under `assets/`. ANE is a
best-effort request with CPU fallback and GPU excluded. Generic Core ML graphs
can execute with internal mixed precision. Indra retains its FP16 recognition
preparation and exact-shape policy with FP32 CPU geometry/layout. CLIP/depth
specialize input shapes; Whisper specializes its encoder while the dynamic
merged decoder and control-flow bodies can fall back to CPU. No generic FP16
rewrite or model-specific output pruning is applied to arbitrary graphs.

The fixture is `scan.png` for OCR, CLIP image/four-label ranking and native-resolution
depth; `speech.wav` supplies 6.293 seconds of English speech for complete Whisper
transcription (128-token cap; output work recorded). These are regression cases,
not task-accuracy corpora. CLIP's worst absolute score difference is 0.001475.
Depth's worst range-normalized RMSE is 0.003795, about 0.38%, with maximum absolute
value difference 0.020568. These differences are published, without declaring
an unapproved tolerance or broad accuracy equivalence.

## Hardware evidence and profiler attempts

The final matched CPU/ANE captures record prediction intervals of **0/1661** for
Indra, **0/756** for CLIP, **0/504** for Whisper and **0/1076** for depth. The
benchmark executable and fixture hashes match the timing plan. ORT CPU controls
contain only CPU provider events; executed Core ML partition identities join to
ANE-preferred compute plans with no GPU or unmatched partitions. Plans describe
preferred placement, while the separate hardware intervals corroborate execution.
Neither is a process-exclusive utilization percentage or proof that every
operation runs on ANE.

Indra used an eight-second system-wide Core ML template capture after warmup.
The initial CLIP Core ML-template CPU control recorded 137 predictions from
system-wide activity despite a CPU-only ORT trace; its ANE recorder then timed
out after 240 seconds while stopping. Native inference had completed. These
attempts are retained under [prior-coreml](evidence/clip/prior-coreml/attempt.json),
including the original CPU XML and capture error. We switched the remaining
captures to the dedicated Neural Engine instrument. Fresh matched pairs then
produced the final counts above. This was a profiler-method correction, not
selection of faster inference timings. Xcode also emitted simulator timeline
mapping warnings; exported hardware tables remain available and are retained.
Raw system-wide trace bundles stay locally in `build/generic-ane/` rather than
publishing unrelated process metadata.

## Reproduce

With Rust, Python 3, Xcode and Core ML provider support on an Apple Silicon Mac:

```sh
bash benchmarks/generic-ane-m5-max/reproduce.sh
```

Use a fresh output root as the optional argument. The script fetches and checks
only named pinned FP32 assets, builds native examples and the Swift inspector,
runs the six-round comparison, collects independent evidence and renders a report.
The current collector uses the dedicated Neural Engine instrument for all tasks;
`trace_models.py --recording-mode coreml` reproduces the original Indra capture
method. Counter counts vary with recording/scheduling; attribution requires
matched controls and plans. Serving/model preparation remain native Rust.

First-use measurements use a dedicated initially empty plugin cache shared across
rounds; OS and global Core ML caches were not flushed. They include load plus the
first complete request. Cached-start values are medians of subsequent fresh
processes. The compiled/prepared disk cache has no automatic quota or eviction;
the in-memory specialized-session LRU is bounded per graph. New shapes can cause
compilation and eviction/reload. Peak RSS is process high-water memory including
runtime, models, warmup and benchmark snapshots; it excludes external Core ML
services and is not whole-device RAM.

## Evidence and provenance

- [Registered plan](comparison/plan.json), [native summary](comparison/summary.json)
  and per-task summaries. Native source/executable hashes are pinned to commit
  `637bf0a`; later changes only package evidence and orchestration/report tools.
  [Publication metadata](publication.json) records repository-relative normalization
  of source path keys and workspace prefixes in check logs; all digest values and
  measurements are retained.
- `comparison/<task>/r*-*.json.gz` are lossless original per-process outputs,
  including complete content snapshots. Decompressed SHA-256s are listed in
  [raw-records-sha256.json](raw-records-sha256.json).
- `evidence/<task>/` contains compute plans, joined placement summaries, compressed
  ORT traces, hardware XML/JSON and instrumented engine records. Instrumented
  timings are excluded from the comparison.
- [Experiment ledger](experiments.jsonl), `tuning/` and `prior-timer-description/`
  preserve exploratory outcomes and the earlier full matrix. The first matrix
  used identical timed computation but incorrectly described WAV decoding as
  excluded; metadata was corrected and the full matrix rerun.
- `checks/` retains default/Core ML tests and lint, real-weight adapter/Indra
  checks, arbitrary-graph/cache tests and release builds. [Audit](audit.json) and
  [checksums](checksums.json) verify source/record integrity and declared gates.

This is a custom native task protocol, not inferencekit harness evidence. Its
standard intake/manifest/review schemas did not represent this workflow; no
synthetic token workload or server was substituted. Only ORT's providers were
compared within this plugin, without a global best-engine claim. No rental or
paid compute was used; electricity and agent/API costs were not measured.
See the [ANE integration guide](../../docs/ANE.md) for configuration and limits.
