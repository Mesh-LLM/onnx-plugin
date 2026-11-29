# Indra: optimized ONNX CPU / ANE comparison

The hybrid backend is **1.43× faster warm** than the tuned CPU control on the
checked Korean/English scan: **108.4 ms versus 155.4 ms per page**, a 30.3%
latency reduction. Six fixture cases match CPU content exactly. A separate
final-build capture records **1,800 Neural Engine Prediction intervals**, versus
**zero** in the matched CPU control. Startup remains expensive: approximately
**9.4 seconds** with an empty plugin cache, or **0.95 seconds** in a new process
with compiled models cached. CPU remains the default.

## Result

| Configuration | Warm median/page | Quality on measured scan |
|---|---:|---|
| Tuned CPU, 8 threads, FP32 | 155.4 ms | PASS |
| CPU + ANE, 4 threads, FP16 recognition | 108.4 ms | PASS |

[Summary](summary.json): six balanced fresh-process rounds, two excluded warmups
and five measured pages per process. The ratio is median CPU round latency /
median ANE round latency. Its 95% paired-round bootstrap interval is
**1.26–1.51×** (10,000 resamples, fixed seed). All rounds are retained, including
a slower fourth round on both devices. Desktop load and clocks were uncontrolled;
six rounds give limited precision and do not establish performance on other pages.

Timings are **native engine-timed**, from decoded grayscale pixels through
preprocessing, invoked models and complete OCR assembly. They exclude decoding,
model loading, PDF rendering, HTTP and Mesh routing. These are custom OCR timer
results, not inferencekit harness results or serving-throughput measurements.

| First-page scenario | CPU load + first page | Hybrid load + first page |
|---|---:|---:|
| Dedicated empty plugin cache | 262.6 ms | 9,411.0 ms |
| Compiled cache, fresh process | 257.4 ms | 945.3 ms |

These are single diagnostic observations, with OS/global Core ML caches left
intact; they are not fully cold-machine measurements. Subsequent pages return
to warm latency. The dedicated cache occupies 25.7 MB for CPU preparation and
205.1 MB for the hybrid after this one page; disk entries have no automatic
size limit. See [cold-cost samples](cold/summary.json). Diverse unseen widths
can trigger further compilation and in-memory session eviction.

## Run it

On an Apple Silicon Mac with Rust, Python 3, Xcode and Core ML provider support,
run from this repository:

```sh
bash benchmarks/indra-ane-optimized-m5-max/reproduce.sh
```

Use a fresh output location as the optional first argument for another run.
The script downloads the nine pinned non-math assets, builds the native examples
and Swift placement inspector, runs quality and latency checks, measures cold
costs, and captures hardware activity separately. It never flushes global caches.
The recorded environment was Apple M5 Max, 128 GiB, macOS 27.2.1 (26B131),
Rust 1.99.0, Swift 6.4.2, `ort` 2.0.0-rc.12 and ONNX Runtime 1.24.2 (`058787c`).
See [environment](environment.json), [assets](assets.json) and [plan](plan.json).
The implementation is committed locally as `522508449be4`; all registered
source hashes match that commit. The plan records its parent because measurement
preceded the local commit. No native code changed after measurement.

For Mesh configuration and cache management see the [ANE guide](../../docs/ANE.md).
All runtime/model preparation code stays inside this plugin; Skippy inspired the
runtime/inspection separation. There is no Skippy dependency or extracted crate.

## Files and outputs

- [Manifest](manifest.json), [plan](plan.json), `r1`–`r6` CPU/ANE JSON: resolved
  settings, hashes, complete content snapshots and individual timed samples.
- [Quality](quality.json): six cases, each compared twice at CPU8 / ANE4.
- [Placement summary](placement-summary.json), [full plans](placement.json),
  [CPU control](cpu-placement.json), `traces/*.json.gz`: ORT events joined to
  compute plans by specialized graph and partition identity.
- [ANE hardware](hardware-ane.json), [CPU hardware](hardware-cpu.json),
  `hardware-*.xml`: exported hardware intervals from separate captures.
- [Thread screens](thread-screens.json), [experiment ledger](experiments.jsonl),
  `screens/`: exploratory timings and quality failures retained.
- `checks/`: default/Core ML tests, real-weight Indra tests, both lint checks
  and release build logs. [Checksums](checksums.json) cover this evidence bundle.

Raw system-wide Instruments trace bundles and compiled model caches stay under
`build/ane-opt/` locally. The package contains the exported ANE hardware table,
not unrelated application trace metadata. Instrumented timings are not used
in latency claims.

## Details

Recognition graphs use FP16 MLPrograms with FP32 public IO. Native Rust
preparation decomposes unsupported HardSwish, removes unused recognizer outputs
and specializes each exact input shape with a bounded 32-session LRU per graph.
Crop widths and original padding are retained. FP32 CPU detection/orientation
preserve crop geometry; script classification, layout and optional math also
stay on CPU. The tuned CPU control in the same Core ML feature build gets the
same unused-output pruning while retaining FP32 computation. Default builds
without that feature retain their original CPU graph path. A Core ML enabled
CPU build needs a writable preparation cache too.

Quality checks require exact page text, Markdown, ordered line text, block
labels, rotation and vertical flag; confidence and coordinates must be finite,
but are not required to match bit for bit. The six cases are the original scan,
75% and 125% sizes, 90° and 180° rotations, and a math-image fixture processed as
plain OCR with math disabled. All pass in [quality.json](quality.json). This is
an exact-output claim on this small declared set, not universal losslessness or
an OCR accuracy corpus. RTL/world recognizers, math models, other chips and
other documents remain unqualified.

Placement inspection finds 765 ANE-preferred convolution operators across the
plans of executed partitions; this is an operator count, not a hardware event
count. GPU compute units are excluded. Hardware capture starts after warmup,
releases a 60-page workload three seconds after launching an eight-second recording, and
uses the same executable and fixture hashes as the latency plan. It records
1,800 prediction intervals (835.2 ms aggregate interval duration) for the hybrid
and zero for CPU. This is system-wide evidence corroborated by matching
partition plans and the CPU control; it is not process-exclusive telemetry or
an ANE utilization percentage.

The [initial experiment](../indra-m5-max/README.md) took 396.4 ms on its
Core ML NeuralNetwork path versus 171.0 ms on its four-thread CPU control.
Those historical measurements use an earlier source and policy. Unsupported
activation partitioning and dynamic shapes motivated the current preparation
and specialization. The earlier approximately 96 ms all-CNN FP16 screen failed
a resized-scan glyph check, so it was rejected. Keeping geometry on CPU fixed
that observed regression. A confidence Softmax rewrite brought no useful gain.
Width bucketing was also removed; restoring exact widths alone did not fix the
glyph, so bucketing was not established as its cause. See the ledger and screens.

An earlier six-round run measured 162.8 ms CPU / 112.2 ms hybrid but its report
parser failed on the nested MLProgram cache path. Its raw rounds are preserved
under `earlier-reporting-error/`. The corrected runner was rerun with the same
candidate; these results were not selected by fastest outcome.

Inferencekit's native OCR adapter/standard manifest and review formats were
unavailable for this workflow. Its validator rejects the custom manifest; the
native protocol, checks and reproduction script are the evidence instead.
See [harness limitations](harness-limitations.json). Only ORT providers were
compared inside the requested plugin scope; this is not a best-of-all-engines
claim. No rental or paid device service was used. Electricity and agent/API
costs were not measured. The experiment required about an hour of local work;
individual attempts and their timings are preserved in the ledger.
