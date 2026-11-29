# Packed pointwise corridor: smallest-input ANE hypothesis failed

This isolated candidate extends the retained [convolution experiment](../generic-linear-conv/README.md). It reuses packed source tensors, keeps proven pointwise operations in channel-first layout, and restores original layouts only at live consumers or public outputs. Exact ephemeral compiler provenance permits removal of unused precision-restoration Casts; user nodes and live precision boundaries remain. Original model files, dtype choices, normalization, Softmax and public contracts are unchanged. The candidate is not integrated.

| Source and validation | Result |
|---|---|
| Parent runtime | `a235f69a98154a4d2b3faf417838151e07b4fcb8` |
| Formatted source inventory SHA256 | `051c4aa31e93e04fda38c9515afbf53b9a49c0b89c71ffc7b4c699390f081001` |
| Candidate executable SHA256 | `e595a616438251c83143a5506ad3e5f093552073cf68d407d30b19da1850fd39` |
| Core ML library checks | 157 PASS; 19 ignored |
| Clippy / release benchmark builds | PASS / PASS |
| Independent source review | No concrete valid-graph semantic blocker found |
| Independent evidence audit | Raw records, task decisions, settings, source/binary/cache bindings and clock seals match |
| Runtime integration | None |

| MiniLM-L6 input | Original CPU ms | Parent requested path ms | Standalone Conv ms | Packed corridor ms | Fixture quality |
|---|---:|---:|---:|---:|---|
| b1-s32 | 1.368 | 0.720 | 0.616 | 0.552 | PASS |
| b1-s128 | 3.903 | 2.086 | 3.207 | 3.391 | PASS |
| b4-s32 | 4.009 | 1.932 | 3.179 | 2.027 | PASS |
| b4-s128 | 12.623 | 6.320 | 6.375 | 6.192 | PASS |

These are medians of the fresh-process round medians, from this same registered screen. All requested paths can execute through Core ML CPU; the labels do not establish ANE use. The corridor improves on some standalone-Conv results, but the parent remains faster on the longer singleton case. No full-suite or final speed claim follows from this pilot.

| Pilot protocol and quality | Value |
|---|---|
| Inherited selected CPU workers | 4; no new tuning |
| Requested-ANE host workers | Native default 4; worker flag omitted |
| Fresh A/A controls | 8 |
| Comparison variants / balanced rounds / processes | 4 / 2 / 32 |
| Warmups / timed requests per process | 2 / 5 |
| Complete timing and fixture-quality records | 40; all PASS |
| Changed-output snapshots | 0 |
| Cross-batch/padding task decisions | PASS for every variant |
| Instrumented timings | Excluded from performance results |

Every runnable variant was collected before quality was evaluated. The CPU baseline retains the parent tuning choice; this is not a fresh tuned comparison or unseen-model qualification. Collection waited for other native work, with a detached contention observer. Background applications and OS caches were not controlled.

| Matched b1-s32 hardware capture | Original CPU control | Corridor requested-ANE path |
|---|---:|---:|
| All-window ANE predictions | 0 | 0 |
| Predictions wholly inside the fixed inference window | 0 | 0 |
| Requests after warmup | 2,000 | 2,000 |
| Whole-Graph CPU routes / nonfinite retries | 0 / 0 | 0 / 0 |
| Raw seals, source/input bindings and gated overlap | PASS | PASS |
| Instrumented fixture quality | PASS | PASS |

Both captures completed and their raw interval tables remain negative. Core ML's internal CPU execution does not increment the plugin's whole-Graph CPU fallback counter. The collector labels missing positive physical qualification UNPROVEN; the completed negative evidence refutes this candidate's smallest-input ANE hypothesis. System-wide intervals do not provide exclusive PID attribution. Clock alignment assumes a stable host clock and preserved historical local timestamps.

| Exact small-input timing-cache compute plan | Standalone Conv | Packed corridor |
|---|---:|---:|
| Compiled models | 1 | 1 |
| Declared operations | 1,631 | 1,074 |
| Known CPU-preferred operations | 452 | 392 |
| Known ANE-preferred operations | 0 | 0 |
| Operations with unavailable usage mapping | 1,179 | 682 |
| Conv operations, all supporting ANE but preferring CPU | 36 | 36 |
| CPU-preferred reshape / transpose | 144 / 84 | 96 / 72 |
| CPU-only layer normalization / Softmax / MatMul | 13 / 6 / 6 | 13 / 6 / 6 |

The changed layout reached the compiled program and reduced declared layout work, yet every available preference still selects CPU. Unavailable usage stays unassigned. These counts are not execution-time shares or proof of why the scheduler chose CPU. The actual negative hardware capture, rather than a preferred-device inference alone, blocks promotion.

The full pilot report and derived table are retained under `pilot/`; exact source patches, validation, hardware XML, compressed instrumented outputs, compute plan and [independent audit](evidence-audit.json) are included. [Checksums](checksums.json) bind the copied artifacts and decompressed hardware payloads. Full raw timing tensors, binaries, compiler caches, binary traces and contention logs remain local at the registered paths. Git checkout does not preserve historical nanosecond mtimes; archived byte hashes remain checkable.

The fixed-suite goal remains active and unchanged. This failed candidate does not replace the measured runtime or remove CPU-only cases. Further experiments must preserve task quality and produce actual hardware evidence before claiming ANE acceleration.
