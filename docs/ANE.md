# Indra on Apple Neural Engine

Build with `cargo build --locked --release --features coreml` on macOS, then
select the device for an Indra model in Mesh:

```toml
[[models]]
model = "datalab-to/indra-ocr@bd02167fdf2005a19962cc15188f8496a2c87d3b"
provider = "onnx"
[models.options]
device = "ane"
cpu_threads = 4
math = false
```

`device` defaults to `cpu`. ANE selection is available to every registered model recipe and requires
macOS and an ONNX Runtime containing the Core ML execution provider. Explicit
requests fail when that provider is unavailable. `CPUAndNeuralEngine` excludes
GPU execution; unsupported operations may fall back to CPU.

## Shared backend

`SessionOptions::load(path)` is a public graph-agnostic tensor API. CLIP, Whisper,
depth and Indra all use this factory. The backend does not infer policy from model
filenames, input/output names or a fixed batch size. It accepts the input tensors
and returns the original named ONNX outputs; task preprocessing/postprocessing
remains in each adapter. Arbitrary ONNX tensor inference is available through the
Rust API; the HTTP API continues to require a supported task adapter.

```rust,no_run
use mesh_onnx::execution::{Device, SessionOptions};
let options = SessionOptions { device: Device::Ane, ..SessionOptions::cpu(4) };
let mut graph = options.load(std::path::Path::new("model.onnx"))?;
// graph.run(ort::inputs!["your_input" => your_tensor])?
# Ok::<(), anyhow::Error>(())
```

Generic graphs retain their weights, dtypes and IO contract and use Core ML's
NeuralNetwork representation, which can execute with internal mixed precision.
No universal FP16 rewrite or output pruning is applied. The public `GraphOptions`
can select MLProgram for a suitably typed export and opt into named-dimension
specialization. FP32-typed MLProgram operations cannot use ANE. Dynamic inputs,
including anonymous or empty dimensions, are retained when specialization cannot
safely bind them. The default dynamic policy avoids creating a session for every
growing decoder KV-cache length. CLIP and depth specialize image/text shapes;
Whisper specializes its encoder while its merged decoder remains dynamic.
The original ORT CPU memory-pattern defaults are retained for CLIP, Whisper and
depth; Indra keeps its existing disabled allocation-pattern policy.
Control-flow bodies use ORT's CPU fallback; enabling Core ML conversion inside
them is not part of the current policy.

External tensor files are included in the content identity. Because the Core ML
partition builder cannot resolve some external initializers, the backend writes
a cached copy embedding their exact bytes (including offset/length ranges),
without changing numerical precision. The original files remain intact. Changes
to external weights invalidate the compiled cache even when the `.onnx` file is
unchanged. Cached copies are checksummed and written atomically. External
locations must be relative and resolve to files inside the model directory;
parent traversal, absolute paths and symlink escapes are rejected. Materialize
external weight files inside the bundle rather than linking outside it. See the
[ONNX external-data specification](https://onnx.ai/onnx/repo-docs/ExternalData.html).

`Graph::execution_info()` reports configuration and residency, with ANE hardware
placement explicitly **unverified**. ORT traces from `diagnostics` and
`Graph::end_profiling()` show which CPU/Core ML partitions ran; compute plans and
separate hardware captures qualify actual ANE usage. A model may execute partly
or entirely on CPU and may be slower with Core ML enabled. Compilation/provider
errors are surfaced, rather than presented as successful acceleration.

## Indra execution policy

Recognition graphs (`rec`, `rec_cjk`, `rec_rtl`, `rec_world`) use native Rust
preparation followed by ONNX Runtime's Core ML `MLProgram` provider:

- Preserve FP32 public tensor IO, convert internal FP32 tensors to FP16, and
  decompose unsupported HardSwish into arithmetic and Clip operations.
- Remove auxiliary recognizer outputs the adapter never reads (`topv`, `topi`,
  `blank`) and their dead dependencies. The CPU control in a Core ML build also
  receives this pruning, with FP32 precision retained, and needs a writable
  preparation cache. Default builds have no preparation dependency.
- Specialize symbolic dimensions to each actual input shape, without changing
  crop widths or padding. Cache up to 32 sessions per recognizer with LRU eviction.
- Use basic ORT optimization to retain the decomposed activations.

Detection, orientation, script classification, layout and optional math stay on
the original FP32 CPU path. Keeping crop geometry on CPU fixed a glyph regression
observed with FP16 detection on a resized scan. This is a hybrid backend;
selecting `ane` does not imply every operation executes there.

Original downloaded assets are retained. Prepared graphs are content-addressed,
checksummed and written atomically. Compiled models are cached per source,
preparation version, runtime and exact shape, with compilation serialized per
cache entry. First use of an unseen shape can be much slower than warm inference.
Compiled and embedded-model caches default to `~/Library/Caches/mesh-onnx/ane-v1`;
Indra preparation uses `~/Library/Caches/mesh-onnx/indra-ane-v2` on macOS. Set
`ONNX_ANE_CACHE_DIR` to override it. Disk entries persist without automatic eviction.
Stop the plugin and remove that directory to reclaim them; the next request
rebuilds the cache. In-memory eviction can also require recompilation/loading
when many different line widths occur.

The Indra FP16 converter is scoped to the pinned Indra graphs. It rejects unsupported
external or segmented FP32 storage, sparse graphs, nested graphs and custom operators. Finite
constants beyond FP16's range are clamped to ±65504. The comparison therefore
requires task-quality checks and does not claim bitwise numerical equivalence
or support for arbitrary ONNX models. See Apple's
[typed execution guide](https://apple.github.io/coremltools/docs-guides/source/typed-execution.html)
and the [Core ML provider documentation](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html).

## Reproduce the comparison

Serving and model preparation are native Rust; Python is used only for experiment
orchestration and downloading. Xcode/Swift and macOS 14.4 or newer are needed for
compute-plan inspection.

```sh
mkdir -p build/indra-ane
python3 scripts/fetch_indra.py build/indra-ane/model
cargo build --locked --release --features coreml --examples
xcrun swiftc -warnings-as-errors -parse-as-library scripts/coreml_placement.swift \
  -o build/indra-ane/coreml-placement
export ONNX_ANE_CACHE_DIR="$PWD/build/indra-ane/cache"
python3 scripts/benchmark_indra.py \
  --model-dir build/indra-ane/model \
  --cpu-threads 8 --ane-threads 4 \
  --out build/indra-ane/comparison \
  --placement-tool build/indra-ane/coreml-placement
./target/release/examples/indra_quality \
  --model-dir build/indra-ane/model \
  --cpu-threads 8 --ane-threads 4 --output build/indra-ane/quality.json
```

Use a new output directory for each benchmark. The downloader fetches nine named
files at the pinned revision, checks sizes and LFS SHA-256s, and writes an asset
manifest. These assets exclude optional math models. Before timing, the runner
records asset, fixture, source and executable hashes plus its measurement policy.

Six fresh-process rounds alternate CPU/ANE and ANE/CPU. Each process loads all
eight non-math graphs, performs two excluded warmups and measures five complete
OCR pages. Timings are **engine-timed**: decoded grayscale pixels to a complete
page, including preprocessing, invoked graphs and Rust postprocessing. Image
decoding, session loading, PDF rendering, HTTP and Mesh routing are excluded.
Load and warmup times are recorded separately, and can reuse OS/compiler caches.
Confidence intervals resample paired rounds, rather than treating repetitions
in one process as independent rounds. CPU and ANE thread counts are independently
tuned; use `--threads 4` with no device-specific overrides for equal-thread runs.

Quality requires exact text, Markdown, line text/order, block labels, rotation
and vertical status across devices and repetitions; confidence and coordinates
must be finite. Coordinates/confidence need not match bit for bit. The separate
quality example checks six deterministic cases from two public fixtures,
including resizing and rotation. This is a small regression set, not an OCR
accuracy corpus. Math acceleration and other Apple chips remain unqualified.

## Placement and hardware evidence

After timing, diagnostic processes write ORT traces and retain compiled Core ML
submodels. The Swift inspector reads their `MLComputePlan`. The runner joins
executed partitions to those plans, requires an ANE-preferred convolution,
checks a CPU-only control, and rejects GPU placement/providers. This establishes
planned placement, rather than measured hardware execution.

Capture actual hardware activity separately from latency measurements:

```sh
python3 scripts/trace_indra.py --device cpu --threads 8 \
  --model-dir build/indra-ane/model --out build/indra-ane/hardware-cpu
python3 scripts/trace_indra.py --device ane --threads 4 \
  --model-dir build/indra-ane/model --out build/indra-ane/hardware-ane
```

The script warms the engine before starting an eight-second system-wide Core ML
capture, then releases a 60-page workload three seconds after recorder launch. It exports
available ANE hardware tables. **Neural Engine Prediction** intervals establish
prediction activity; loading events alone do not. System-wide traces require a
matched CPU control and partition evidence for attribution, and can include
unrelated activity. Instrumented timings are excluded from latency claims.

The implementation stays in this plugin. Skippy's `skippy-ane` inspired the
separation of runtime selection, quality checks and compute-plan inspection.
There is no Skippy dependency or shared crate yet.

The [initial comparison](../benchmarks/indra-m5-max/README.md) preserves the slower
NeuralNetwork-format experiment. See the [optimized comparison](../benchmarks/indra-ane-optimized-m5-max/README.md)
for repeated latency, broader fixture checks, startup costs and hardware evidence.

See the [four-model CPU/ANE comparison](../benchmarks/generic-ane-m5-max/README.md) for key metrics, quality differences and hardware evidence.
