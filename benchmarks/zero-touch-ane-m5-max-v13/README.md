# Generic ONNX ANE candidate: unsuccessful qualification

This records the complete tuned comparison for the shared backend with generic mixed precision and finite-output recovery. The performance target was missed. These results do not qualify the goal or prove hardware ANE execution. Every fixed model and input remains represented.

| Gate | Observed status |
|---|---|
| Equal-model warm speedup | 1.264×; target ≥1.500× missed |
| Target point estimates | FAIL |
| Comparison protocol integrity | Valid |
| Non-depth task fixture agreement | PASS |
| Tuned depth fixture agreement | PASS after independent blinded structural review; [supplement](depth-tuned-review/quality-synthesis.json) |
| Physical ANE execution | UNPROVEN; matched hardware evidence pending |
| Default-setting ANE comparison | 1.228× overall; target FAIL; depth regresses; [separate result](default-proof-summary.md) |

Read [the complete table](tuned-results.md) for per-case latency, workers, memory and startup. [The JSON report](tuned-results.json.gz) retains quality checks, selection records, uncertainty and failures. The confidence intervals and background-load limits remain material. These native custom task timers are not the unmodified inferencekit harness, HTTP latency or concurrency evidence.

The original publisher model bytes and all original outputs are retained. ANE uses automatic generic mixed precision; the CPU control executes the original FP32 graphs. Task agreement covers registered fixtures, not general task accuracy.

[The registered plan](plan.json) pins source, binaries, model revisions, inputs and the prospective schedule. [The local evidence inventory](local-evidence-inventory.json.gz) hashes all retained original records, logs and full native outputs. Those raw local artifacts are not bundled here; their original paths are rooted at `build/zero-touch-ane/registered-v13b`. This package is an inspectable unsuccessful result, not a portable full evidence archive.

The thread tuner searched the prospectively registered worker settings. Its short sequential search is sensitive to changing host contention; later balanced measurements are authoritative. A separate default-worker confirmation tests the settings users receive by selecting `device: ane` alone. No per-model worker settings are proposed as backend policy.

The original tuned report predates the independent depth review and retains its original UNPROVEN label. The separately hashed review supplement records the later fixture-only PASS; it does not qualify hardware execution or repair the missed performance target. Default depth remains UNPROVEN until independently bound review.

The supplemental collectors and registered depth methods are included as exact historical sources. They expect the original registered local run layout and retain its hashes/absolute provenance; these files are not a portable full evidence archive.

Large JSON records and exact check logs use lossless gzip compression. Decompress them to inspect the original bytes; checksums include both stored and uncompressed identities.
