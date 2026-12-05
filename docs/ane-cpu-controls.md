# CPU controls for ANE benchmarks

The benchmark-only `coreml-cpu-control` feature runs the same generic preparation
with Core ML restricted to CPU. This separates compiler/precision gains from
possible accelerator gains. Original model files and task processing stay intact.

Build the complete-task benchmarks:

```sh
cargo build --release --locked --features coreml-cpu-control \
  --example models_bench --example heldout_bench
```

Keep the binary, original model directory, input, worker setting and task timer
bound to each result. Use separate worker tuning for each engine. For example,
after preparing the existing CLIP benchmark assets:

```sh
ONNX_COREML_CPU_ONLY_CONTROL=1 \
ONNX_ANE_CACHE_DIR=build/cpu-control/cache \
target/release/examples/models_bench --task clip \
  --model-dir build/generic-ane/models/clip \
  --image tests/fixtures/scan.png --device ane --cpu-threads 4 \
  --warmups 2 --iterations 5 --output build/cpu-control/clip-cpu-only.json
```

The `ane` frontend selects the existing generic preparation and shape policy.
The output records the CPU-only policy explicitly:

| Mode | Frontend | Control environment | Configured engine |
|---|---|---|---|
| Original CPU reference | `--device cpu` | unset or `0` | Original ORT CPU |
| Prepared CPU control | `--device ane` | `1` | Core ML `CPUOnly`, plus permitted ORT CPU fallback |
| Ordinary requested ANE | `--device ane` | unset or `0` | Core ML `CPUAndNeuralEngine`, plus permitted ORT CPU fallback |

Original CPU sessions explicitly register the native CPU provider and exclude
application-environment providers. This also applies to metadata prototypes and
original-model fallback. See [CPU execution policy](ane-cpu-policy.md) for the
wrapper-default selection issue, API identity guard and native validation.

Run the ordinary requested mode with the control unset or explicitly `0`, using
the same input and output work. CPU-only and ordinary modes share prepared
graphs. Their compiled Core ML cache directories and compilation locks are
separate. System compiler caches may still apply, so an empty plugin cache does
not establish a fully cold system.

`coreml_cpu_only_control`, `engine_policy` and `coreml_policy` in native JSON
identify the diagnostic mode. Graph execution receipts also report CPU as its
resolved policy device. These fields establish configuration; provider partition
coverage and physical accelerator activity require separate evidence.
Whole-original CPU fallback counters exclude ordinary CPU-only provider work.

The high-level CPU/ANE qualification scripts retain CPU-only samples and quality
results but reject them as ANE performance or hardware evidence. Use the native
benchmarks directly for this diagnostic control. Keep failed quality results
alongside their timings; a faster control with a changed task decision is
ineligible as a quality-preserving baseline. This feature makes no ANE speed or
task-quality claim.
