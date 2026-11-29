# Generic pointwise-convolution experiment: hypothesis failed

This isolated compiler candidate expresses eligible immutable constant-RHS MatMul operations as same-dtype pointwise convolutions. It preserves the existing precision selector and public contracts. It has no model-name or architecture branches, and original model bytes are unchanged. The candidate is not integrated into the plugin runtime.

The screen retained every scheduled timing and quality result. The generic lowering passed its source/semantic checks and fixture quality, but did not produce observed ANE activity on the smallest MiniLM input. Its slower requested-ANE results remain visible.

| Source / validation | Result |
|---|---|
| Parent runtime commit | `a235f69a98154a4d2b3faf417838151e07b4fcb8` |
| Validated candidate source inventory SHA256 | `8f24ac514d51d0aa771033ad813c1b5adf7375782512359edf1ff6c6f3ce9991` |
| Candidate heldout executable SHA256 | `20eb1e0691ee82d1554476725a28766725accd5bcc681b52007b06443ac6101a` |
| Initial attempt | Semantic and empty-fixture checks failed; clippy rejected build; all logs retained |
| Corrected focused semantic / empty-ingress checks | 7 / 2 PASS |
| Full Core ML library | 152 PASS; 19 ignored; no failures |
| Clippy / release benchmark builds | PASS / PASS |
| Independent source review | Prior Gather and annotation-narrowing blockers corrected; no further concrete blocker found |
| Runtime integration | None |

| MiniLM-L6 input | Original CPU ms | Parent requested-ANE path ms | Convolution candidate path ms | CPU / candidate | Fixture quality |
|---|---:|---:|---:|---:|---|
| b1-s32 | 1.508 | 0.572 | 0.666 | 2.264 | PASS |
| b1-s128 | 3.858 | 2.044 | 3.313 | 1.164 | PASS |
| b4-s32 | 3.918 | 1.978 | 3.298 | 1.188 | PASS |
| b4-s128 | 13.500 | 7.858 | 7.579 | 1.781 | PASS |

These are complete native task screen timings, including the same preparation/output work as the parent benchmark. Each cell above is the median of its fresh-process round medians. This is an inherited-CPU-worker pilot, not a newly tuned or final balanced proof. The parent requested-ANE path is already known to use Core ML CPU for the smaller cases; its speed does not establish ANE acceleration.

| Pilot protocol / scope | Value |
|---|---|
| CPU workers | Inherited selected 4; no new tuning |
| Requested-ANE host workers | Native default 4; worker flag omitted |
| Fresh CPU A/A controls | 8 |
| Balanced comparison rounds / processes | 2 / 24 |
| Excluded warmups / timed requests per process | 2 / 5 |
| Complete timing/quality records | 32; all fixture checks PASS |
| Cross-batch/padding task decisions | PASS for every variant |
| Hardware timings | Excluded from performance results |

Native collection waited for unrelated native builds to finish. A detached observer retained native contention observations locally. Background applications were not stopped, and OS caches were not flushed. The early CPU A/A timings differ substantially from subsequent comparison timings; every control remains in the report and no final speed claim is made from this screen.

| Matched candidate hardware capture: b1-s32 | CPU control | Requested-ANE candidate |
|---|---:|---:|
| All-window ANE prediction intervals | 0 | 0 |
| ANE intervals wholly inside the fixed inference window | 0 | 0 |
| Whole-Graph CPU-routed calls / nonfinite retries | 0 / 0 | 0 / 0 |
| Requests after warmup | 2,000 | 2,000 |
| Raw interval/clock seals and source/input bindings | PASS | PASS |
| Instrumented fixture task quality | PASS | PASS |

The negative hardware result is retained in the [offline quality audit](hardware-b1-s32/quality-audit.json). Both captures completed with valid gated overlap and unchanged raw seals. Core ML's internal CPU execution does not increment the plugin's whole-Graph fallback counter. The capture collector conservatively labels missing positive hardware qualification UNPROVEN; the completed negative result refutes this experiment's smallest-input ANE hypothesis. System-wide intervals are not exclusive PID attribution.

| Exact candidate timing-cache compute plan | Observation |
|---|---:|
| Compiled models inspected | 1 |
| Known CPU-preferred operations | 452 |
| Known ANE-preferred operations | 0 |
| Operations with unavailable usage mapping | 1,179 |
| Pointwise convolutions supporting CPU and ANE, but preferring CPU | 36 |
| CPU-only layer normalization / Softmax operations | 13 / 6 |
| CPU-only MatMul operations | 6 |
| Reshape / transpose operations preferring CPU | 144 / 84 |

The new convolutions reached the compiled program and support ANE, so operator support alone did not resolve placement. Retained CPU boundaries and added layout work are suspects for the unfavorable choice; this inspection does not identify the scheduler's rationale or attribute latency to operations. Missing usage remains unassigned. Apple's [data-format and memory-copy guidance](https://machinelearning.apple.com/research/neural-engine-transformers) motivated the experiment; it is not evidence of this candidate's execution or speed.

The full [pilot report](pilot/reports/20261129T073359.273550Z/summary.md), exact driver/source patches, initial failures, validation receipts, raw hardware XML, compute plan, and instrumented output payloads are retained here. [Checksums](checksums.json) bind every copied artifact, including decompressed hardware payload hashes. Full raw timing tensors, executables, compiler caches, binary traces and contention logs remain local at the recorded paths. Git checkouts do not preserve historical nanosecond filesystem timestamps; archived byte hashes remain independently checkable.

The fixed-suite goal remains incomplete. This failed candidate does not replace the measured runtime, remove CPU-only cases, or qualify a new suite speed claim. The next experiment must address the retained boundaries using generic compiler semantics and repeat quality, timing and hardware checks.
