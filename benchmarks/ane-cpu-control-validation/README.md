# CPU-only control validation

The benchmark-only control restricts Core ML to CPU while retaining the ordinary
generic preparation, task processing and output contract. It helps separate
compiler/precision gains from accelerator gains. Ordinary plugin configuration
stays the same. See [commands and policy](../../docs/ane-cpu-controls.md).

This evidence binds the Rust payload in commit
`bca11fac6bb820aea5258fa8ab4b22db7187c079`. Later compiler changes require their
own validation; the checks below do not automatically qualify a newer revision.

| Validation | Result |
|---|---|
| Default CPU check, clippy and library tests | PASS |
| Core ML clippy across all targets | PASS |
| CPU-only benchmark feature clippy, tests and release examples | PASS |
| Original complete-task timer regions | Byte-identical to parent `a7ac80c` |
| New policy-guard regression tests | PASS |
| Existing quality/default-proof/evidence protocol tests | PASS |
| Independent source review of revised guards | No remaining blocker found |
| Cross-platform CI | Reported by PR checks; separate from local validation |
| New performance or physical ANE qualification | UNPROVEN |

The source-bound functional smoke retains the known failed control:

| Fixture | Original ORT CPU | Prepared CPU only | CPU + ANE requested |
|---|---|---|---|
| CLIP `scan-75pct` | PASS | **FAIL: full label ordering** | PASS |
| MiniLM `b4-s32` | PASS | PASS | PASS |

The CLIP winner remains the same, but the last labels swap under CPU-only Core
ML. The registered full-ranking check remains failed; it is not waived. Every
timing and quality result was retained. This smoke checks configuration and task
execution, rather than qualifying a performance claim or general task accuracy.

High-level ANE qualification rejects CPU-only markers even when a caller sets
configuration-valid or supplies positive hardware counts. Missing, malformed,
mismatched or explicitly rejected native policy also blocks hardware
qualification while preserving observed counts and timings. An initial guard
passed its tests but failed independent review on the unreadable-policy path;
the revised tests cover that path and the initial attempt remains archived.

[validation.json](validation.json) binds the validated Rust/Cargo bytes and
records the check and smoke outcomes. Raw local attempts, registrations and
outputs remain under `build/zero-touch-ane/experiments`; raw profiles, model
weights and private kernel material are not included here. Historical timing
experiments retain their own source/binary identities and do not qualify the
current source. The full generic ANE goal remains incomplete.
