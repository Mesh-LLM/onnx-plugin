# ONNX on Apple Neural Engine

The experimental ANE backend accepts original ONNX bundles and applies one
shared compiler policy. Users select `device = "ane"`; model-specific graph
preparation and acceleration settings are not required. CPU remains the default.
The zero-touch performance and quality targets are still being qualified under
[the registered protocol](ane-zero-touch-protocol.md).

Build on macOS with an ONNX Runtime containing the Core ML provider:

```sh
cargo build --locked --release --features coreml
```

For any registered Mesh model recipe:

```toml
[models.options]
device = "ane"
```

`cpu_threads` controls ORT CPU execution and fallback, not ANE threads. The legacy
`threads` spelling remains an alias. Explicit ANE requests fail if the platform
or Core ML provider is unavailable. Core ML uses `CPUAndNeuralEngine`, excluding
GPU execution; unsupported operations can execute on CPU.

## Generic tensor API

All task adapters use the same factory. The backend does not select acceleration
from model names, filenames, architecture signatures, input/output names or batch
size. Task tokenization, image/audio processing and decoding remain in adapters.
The Rust tensor API accepts arbitrary graphs within the runtime's support; HTTP
inference continues to require a registered task adapter.

```rust,no_run
use mesh_onnx::execution::{Device, SessionOptions};
let options = SessionOptions { device: Device::Ane, ..SessionOptions::cpu(4) };
let mut graph = options.load(std::path::Path::new("model.onnx"))?;
// graph.run(ort::inputs!["your_input" => your_tensor])?
# Ok::<(), anyhow::Error>(())
```

Every original output remains available with its original name, type and shape
contract. The backend does not prune task-specific outputs. Original model and
external tensor files remain byte-identical; preparation writes cached copies.

## Shared compiler policy

The default ANE representation is Core ML `MLProgram`. FP32-typed MLProgram
computation cannot execute on ANE, so the compiler lowers eligible standard ONNX
operator islands to FP16 while preserving public tensor IO with casts. This is
a numerical change requiring task-quality validation, not a bitwise-equivalence
claim. The explicit `GraphOptions` API remains available for low-level callers.

The compiler follows ONNX types and operator semantics:

- Preserve original constants, integer/bool values and shape/axis/length producer
  cones. FP16 consumers receive separate aliases; FP32 control values are not
  silently rounded through half precision.
- Preserve finite constants outside FP16 range and their dependent arithmetic as
  FP32 islands. Do not clamp weights or constants. Original infinity sentinels
  remain infinity.
- Retain opaque custom operators at original precision. Declared tensor metadata
  can permit standard operators around them to form FP16 islands.
- Decompose supported `com.microsoft::MultiHeadAttention` and
  `SkipLayerNormalization` contracts into standard ONNX operations. The rules
  use operator versions, types and tensor dimensions. Unsupported contracts
  remain opaque. The original public outputs remain available.
- Fuse proven primitive layer-normalization patterns without changing their
  outputs, and keep normalization and Softmax in FP32. A MatMul that directly
  consumes Softmax probabilities on its left and dynamic values on its right
  also retains FP32. Residual sums introduced by normalization lowering retain
  their original FP32 addition order; compiler-produced value identities carry
  this precision constraint. Retain public output projections and
  their arithmetic tails at original precision. Core ML's FP16 normalization
  does not provide a separate ONNX `stash_type` accumulation guarantee; it also
  changed a registered ranking decision during development qualification.
- Keep trigonometric operations and their argument producer frontier in FP32.
  Frequencies can fit in FP16 while rounding still destroys their phase; casting
  the rounded argument back to FP32 cannot recover it.
- Retain local-function, nested/control-flow, sparse and unsupported type/storage
  graphs at original precision with an explicit preparation reason.
- Make omitted convolution padding explicit and lower supported HardSwish to
  standard arithmetic/Clip operations without model-specific branches.
- Bind named positive symbolic dimensions to actual input shapes when safe.
  Anonymous, empty or inconsistent dimensions retain dynamic execution.
  Control-flow graphs remain dynamic, avoiding specialization of every growing
  decoder state. New shapes can require compilation.

Proven FP32-only MLProgram graphs resolve directly to the original optimized CPU
graph; execution information distinguishes the requested and resolved device.
Mixed-precision Core ML sessions currently use ORT's basic optimization level,
avoiding CPU fusion failures in transformed FP16 graphs. CPU fallback inside
those sessions therefore does not receive the full CPU-only optimization pass.
The metadata-only prototype reads the original graph, avoiding unnecessary CPU
compilation of transformed FP16 kernels. Shape-specialized sessions are bounded
by a per-graph LRU. These policies do not guarantee that every graph or operation
will execute efficiently on ANE.

Idle ORT workers sleep during Core ML execution instead of spinning. Explicit
CPU-only sessions retain the standard ORT thread-pool behavior. This is an
internal scheduling policy; users still choose only the execution device.

The initial support/qualification envelope uses original FP32 tensor graphs with
integer/bool controls and standard ONNX opsets covered by the preparation pass.
Unsupported graph features can still run through the original optimized CPU
graph. They are not advertised as qualified acceleration merely because a
session loaded.

| Contrib lowering | Accepted contract |
|---|---|
| `MultiHeadAttention` | Version 1; standard opset 13–23; separate FP32 rank-three Q/K/V with matching batch and K/V lengths, equal known hidden widths divisible by the head count; optional rank-one QKV bias; one output; no mask, attention bias, cache or causal mode |
| `SkipLayerNormalization` | Version 1; standard opset 17–23; equal FP32 rank-three input/skip, rank-one scale and optional beta/bias, explicit finite positive epsilon; normalized output and optional residual-sum output; no statistic outputs |

Attention decomposition materializes score tensors. Qualification covers the
registered shapes; other shapes remain experimental. Remaining unsupported
contrib operations keep their original precision and can execute on CPU.

### Graph eligibility and fallback

| ONNX feature | Current backend behavior |
|---|---|
| Standard operators and opsets | FP16 preparation and deterministic replay require one `ai.onnx` opset in the inclusive range 9–23. Each operator also has to satisfy the relevant type and replay checks. |
| Tensor types and ranks | Preparation requires typed tensor inputs and outputs. The FP16 pass checks each eligible operator’s own contract. Original integer and Boolean shape controls retain their types. Graphs with unsupported declared output types use the original CPU path. |
| Constants and runtime inputs | Eligible immutable weights can receive FP16 copies. A graph input with an initializer default remains overridable at runtime. |
| Dynamic shapes | Consistent named dimensions specialize at positive runtime sizes. Anonymous, empty or inconsistent dimensions use the dynamic path. Fixed dimensions are checked against the actual input. |
| External tensor data | Exact byte ranges are read from files inside the model directory and embedded in the cache. Invalid ranges and paths that escape the directory fail preparation. Changing external bytes invalidates the cache identity. |
| Control flow and custom operators | Nested graphs, `If`, `Loop`, `Scan`, and operators whose replay semantics are unproven route to the original CPU graph. The two documented Microsoft contrib contracts have dedicated checks. |

These checks define when the plugin can attempt acceleration. Provider support
and hardware measurements determine which eligible graphs actually use ANE.

## Shared audio frontend

CPU and ANE tasks use identical WAV decoding and feature preparation. Immutable
FFT twiddles, window coefficients and filter supports are shared; frame,
spectrum and scratch buffers belong to each request and are reused across its
frames. Sparse filter accumulation preserves bin order and uses the original
dense arithmetic for nonfinite power frames. Feature tests compare the complete
results bitwise with the original implementation. Frontend timings are reported
separately from graph execution.

## Numerical recovery

FP16 activations can overflow even when every weight and input fits in FP16.
The backend checks every accelerated floating tensor output for NaN/infinity.
For a graph with proven deterministic inference semantics, a nonfinite result
triggers one retry through the original optimized CPU graph. Later calls with
the same specialization key use CPU while its routing entry remains resident.
Routing metadata is bounded; an unresolved
shape key conservatively covers all unresolved shapes for that graph.

The retry uses a checksummed cached snapshot of the original graph and exact
external tensor contents, so replacing source files after loading does not
change the fallback model. Complete-request latency includes output checking,
the failed attempt, any lazy CPU-session loading and the retry. Diagnostic CPU
retry profiles are retained alongside the accelerated profiles.

Graphs with unproven replay semantics or unsupported output-check types resolve
to original CPU before execution. The proof follows operator contracts: known
deterministic standard operators and known pure inference contrib operators
are supported; random, unknown custom, training, function and control-flow
graphs are treated conservatively. Explicit attention-cache tensor inputs and
outputs do not imply hidden mutable state.

`execution_info()` reports retries, finite recoveries, nonfinite CPU retry
outcomes, CPU routing, the last selected session device and per-shape reasons.
Steady CPU-routed calls use the original behavior and are not rescanned.
An intentional NaN from the original model remains an original-model result;
recovery never loops. Finite outputs can still have numerical or task errors,
so this guard does not replace task-quality qualification or prove ANE placement.

Intended CPU sessions explicitly register the standard CPU provider, including
metadata prototypes and original-model fallback. Explicit CPU and ANE requests
exclude application-environment providers. The [CPU policy notes](ane-cpu-policy.md)
cover automatic wrapper selection, library identity and native regression evidence.

## Cache and diagnostics

Cache identity includes the complete original model, external tensor contents,
compiler source fingerprint, preparation policy, Core ML format, runtime and
specialized shapes. External tensor ranges are embedded byte-exactly before
lowering because some Core ML partition builders cannot resolve external paths.
Locations must resolve to files inside the model directory; parent traversal,
absolute locations and escaping symlinks are rejected. Cached artifacts are
checksummed and installed atomically; compiled-model creation is serialized.

After lowering, supported flat graphs can omit dense initializer storage proven
unreferenced by the resulting graph and public contracts. Original files and CPU
snapshots are retained. This automatic [cache cleanup](ane-cache-pruning.md)
changes storage only; it does not establish an inference-speed or ANE gain.

The default root is `~/Library/Caches/mesh-onnx/ane-v1`. Set
`ONNX_ANE_CACHE_DIR` to override it. Disk entries persist without an automatic
quota. Removing this cache while the plugin is stopped causes preparation and
compilation to recur. Startup reports must distinguish an empty plugin cache
from OS/global Core ML caches, which may remain warm.

`Graph::execution_info()` reports resolved options, preparation and residency.
It also counts attempted graph calls, including calls returning errors. A
diagnostic graph writes its final information as JSON in a unique
`*.execution-info` file when it is dropped. This preserves whole-graph CPU
routing and numerical retry counters even inside task adapters. Recovered
requests may execute both the candidate and the original CPU; these are call
counters, not percentages of device time. Receipts never overwrite prior files.
Hardware placement remains explicitly unverified. `diagnostics` plus
`Graph::end_profiling()` records executed ORT CPU/Core ML partitions. Compute
plans describe preferred placement; separate matched hardware captures are
needed to corroborate ANE execution. Instrumented timings do not establish
latency gains. CPU fallback and unsuccessful attempts remain in reports.

See Apple's [typed execution guide](https://apple.github.io/coremltools/docs-guides/source/typed-execution.html)
and [ORT Core ML documentation](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html).

## Evidence and reproduction

Serving, preparation and native timers are Rust. Python orchestrates experiments
and verifies model/input manifests; Swift/Xcode inspect compute plans and device
activity. The zero-touch protocol specifies complete tasks, graph-only controls,
held-out models, quality checks and balanced comparisons. A graph-only speedup
cannot substitute for a complete-task result.

The [current M5 Max report](https://github.com/Mesh-LLM/onnx-plugin/blob/190d6c8afe6daadca2ce5608ab7f844f548c45c0/benchmarks/zero-touch-ane-m5-max-current/README.md)
has the complete-request CPU controls, confirmed CLIP and Whisper milestone,
matched hardware captures, and measured startup and fallback costs.

The prior [four-model comparison](https://github.com/Mesh-LLM/onnx-plugin/blob/190d6c8afe6daadca2ce5608ab7f844f548c45c0/benchmarks/generic-ane-m5-max/README.md) and
[Indra optimized comparison](../benchmarks/indra-ane-optimized-m5-max/README.md)
are immutable historical evidence. They used a different policy, including
custom Indra preparation; their speed and quality verdicts do not transfer to
the current generic compiler. Reproducing historical numbers requires their
recorded source revision and binary, rather than the current worktree.

Skippy's `skippy-ane` inspired runtime selection and compute-plan inspection.
This implementation remains in the ONNX plugin with no Skippy dependency.
