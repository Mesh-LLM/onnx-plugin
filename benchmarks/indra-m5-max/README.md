# Indra CPU / Core ML–ANE comparison

The ANE-enabled path preserved the checked OCR content but was **2.32× slower**
than the plugin's default CPU configuration on this fixture. Core ML's compute
plans assign convolution work to ANE in partitions that ONNX Runtime executed.
Direct hardware prediction activity remains **UNPROVEN**: Instruments exposed
model loading events, but no prediction events. CPU remains the default.

## Recorded configuration

Run date: 29 November 2026. Apple M5 Max, 128 GiB unified memory, macOS 27.2.1
(26B131), Rust 1.99.0, `ort` 2.0.0-rc.12, ONNX Runtime 1.24.2
(`058787c`, Release). See [environment](environment.json) and [run plan](plan.json).

Both paths use the same nine original FP32 assets from
`datalab-to/indra-ocr@bd02167fdf2005a19962cc15188f8496a2c87d3b` and the checked-in
Korean/English `scan.png`. Math is disabled. Each process loads eight graphs.
Both use four CPU threads; this is the existing plugin default, not a search
for the optimal CPU thread count. The ANE path selects Core ML's
`NeuralNetwork` format with `CPUAndNeuralEngine`, excluding GPU execution.
Core ML can use FP16 internally; this is a disclosed change in numerics.

## Native pipeline latency

These are **engine-timed** measurements from decoded grayscale pixels through
preprocessing, model execution and OCR assembly. They exclude image decoding,
loading, PDF rendering, HTTP and Mesh routing. They are not serving throughput
or client latency measurements.

| Backend | Warm page latency | Process/session load |
|---|---:|---:|
| ONNX Runtime CPU | 171.03 ms | 62.95 ms |
| Core ML, CPU + ANE allowed | 396.42 ms | 5,008.11 ms |

Warm results are medians of six round medians, with five measured pages per
process after two excluded warmups. Each round uses fresh processes, alternating
CPU/ANE and ANE/CPU. Load results are medians of the six process loads; OS and
Core ML compiler caches may be reused, so they are not guaranteed uncached
compilation times. No profiler was attached to timing processes.

CPU latency / ANE-enabled latency is **0.4314**, paired round-bootstrap 95% CI
**[0.4297, 0.4330]**, using 10,000 resamples and seed 0. Equivalently, the
ANE-enabled path took **2.318×** as long, CI **[2.309×, 2.327×]**.
The result is a regression in this configuration. The host's desktop background
load and clocks were not controlled, and a single page does not establish
performance on other documents or chips. See [summary](summary.json) and the
`r1`–`r6` JSON files for every sample, load time and output.

## Correctness and placement

The content gate passed across both devices, all warmups/repetitions and both
diagnostic runs: exact text, Markdown, line text/order, block labels, rotation
and vertical flag. Confidence and box coordinates were checked for finiteness,
not bit equality. The real-weight regression also checks the known 35 lines
and eight blocks and repeats ANE requests to catch state leakage. This is a
fixture result, not a general OCR accuracy study.

The [CPU trace summary](cpu-placement.json) contains only CPU provider events.
The [Core ML placement summary](placement-summary.json) joins actual ORT
partition executions to their compiled compute plans:

| Graph | Operations planned on ANE | CPU | Unknown |
|---|---:|---:|---:|
| Detector | 41 | 52 | 0 |
| Orientation | 55 | 0 | 2 |
| Base recognizer | 243 | 30 | 3 |
| CJK recognizer | 241 | 16 | 2 |
| Script classifier | 0 | 17 | 2 |
| Reading order | 4 | 189 | 0 |

Counts describe compiled Core ML operations in executed partitions, not ONNX
node coverage, hardware utilization or shares of total runtime. The joined
partitions contain **142 convolutions with ANE as their preferred device**.
RTL and world recognizers were loaded but did not execute on this page and
are excluded from this table. The full [placement data](placement.json) retains
operation names/devices. Compressed raw ORT traces are under [traces](traces/).

Separate 18-second system-wide Instruments captures use the same executable
and workload, outside the timing rounds. The ANE-enabled capture exposes 178
`Neural Engine Load: cached` intervals; the CPU control exposes none. Neither
exposes prediction intervals. Loading alone does not prove hardware prediction
execution. See [ANE hardware events](hardware-ane.json), [CPU control](hardware-cpu.json)
and their XML exports. The available trace has no
`ane-hw-intervals-internal` table. This record therefore confirms provider
execution and planned ANE placement, while leaving direct hardware execution
verification **UNPROVEN**.

The many small Core ML partitions and CPU operations are a plausible reason
for overhead, but these measurements do not isolate the cause. A future
optimization should profile that boundary and consider fused FP16 ML Program
exports, with the same quality and hardware gates, before changing the default.

The first FP32 `MLProgram` trial is retained in
[initial-mlprogram.json](initial-mlprogram.json). Its plan assigned every
operation to CPU. Its instrumented timings are deliberately excluded from
the comparison.

## Reproduction and checks

Follow [the ANE guide](../../docs/ANE.md) for preparation, build, benchmark and
hardware capture commands. Scripts are in this repository, with no dependency
on Skippy. Model, fixture, binary and source hashes are in the run plan;
[assets.json](assets.json) records verified upstream files. The local full
capture, including compiled submodels, is under `build/indra-ane/final-benchmark`.
Large model/compiler artifacts and system-wide traces are not checked in.

Validation completed:

- `cargo fmt --all --check` and `git diff --check`.
- `cargo test --locked --offline`, with and without `--features coreml`:
  83 library tests and one integration test passed in each configuration;
  weight-dependent tests remained explicitly ignored.
- `ONNX_OCR_MODEL_DIR=... cargo test --locked --offline --features coreml --lib ocr::tests:: -- --include-ignored`:
  all three Indra checks passed, including the CPU/ANE real-weight comparison.
- Warning-denying all-target Clippy passed in both configurations.
- Swift compute-plan inspector compiled with `-warnings-as-errors`.
- The benchmark's CPU-only, content and partition-placement gates passed.
  Hardware prediction verification remains unproven, as described above.
