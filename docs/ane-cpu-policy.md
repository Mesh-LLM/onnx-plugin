# Explicit CPU execution policy

An explicit CPU request registers the standard native CPU execution provider.
This applies to ordinary inference, the original-model metadata prototype,
ineligible ANE graphs and numerical fallback. CPU benchmark references use the
same builder. Explicit CPU and ANE sessions exclude providers inherited from an
application's ORT environment.

The pinned Rust wrapper installs automatic `MaxEfficiency` selection when it
creates session options. Its Rust CPU provider configures the arena allocator
but does not append the native CPU factory. A newer native runtime exposed that
difference: a request labelled CPU participated in Core ML partitioning.

The shared CPU builder appends the public native CPU factory after creating
fresh options. It enables the ordinary CPU arena and propagates registration
errors. Before creating options, it verifies that the active Rust API table is
the directly linked runtime's table. A custom or copied `ort::set_api` table is
rejected before options or statuses can cross library instances. This plugin
uses direct native linking; its CPU policy depends on that link contract.

## Validation

The same formatted Cargo/Rust payload was tested with the existing static
library and a separately authenticated dynamic package. The plugin's runtime
dependency and package selection are unchanged.

| Check | Static ORT 1.24.2 | Dynamic ORT 1.32.0 |
|---|---|---|
| Library tests | 152 passed, 0 failed, 20 ignored | 152 passed, 0 failed, 20 ignored |
| Exact FP32 echo, finite activation and Boolean routing fixtures | PASS | PASS |
| Raw synthetic profiles contain only CPU provider events | PASS | PASS |
| Copied API table rejected in a fresh test process | PASS | PASS |
| Default CPU check, all-target clippy and release examples | PASS | PASS |
| API getter and CPU factory resolve to the selected library | PASS | PASS |

The ignored copied-API child test is executed by its active parent in a fresh
process. The parent requires the exact test name, a successful single-test
summary and a rejection acknowledgment. It leaves the parent API unchanged.

Targeted and complete-library stages retain raw profiles, all synthetic timing
attempts, exact output bits and runtime build information. Profile assertions
require provider-bearing kernel events and complete model-run counts. Existing
LayerNorm, normalization and SkipLayerNorm tolerances remain unchanged.

This evidence covers synthetic CPU attribution and output regressions. Complete
task quality, performance and physical ANE execution require their own evidence.
The historical newer-package CPU-labelled benchmark rows remain ineligible as
CPU-only references; the fix does not rewrite those measurements.

The compact proof and exact Cargo/Rust hashes are in
[validation.json](https://github.com/Mesh-LLM/onnx-plugin/blob/190d6c8afe6daadca2ce5608ab7f844f548c45c0/benchmarks/ane-cpu-policy/validation.json). Raw local
evidence is under
`build/zero-touch-ane/experiments/generic-explicit-cpu-policy/validation-attempt1`.

To run the CPU regression checks with the configured native library:

```sh
cargo test --locked --features coreml-cpu-control --lib execution::cpu:: -- --nocapture --test-threads=1
cargo test --locked --features coreml-cpu-control --lib
```
