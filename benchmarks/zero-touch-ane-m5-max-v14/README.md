# Generic ONNX default-ANE proof: integrated candidate

The timing target passes for the original fixed suite under the recorded competing host workload. Full ANE qualification is blocked by CPU-only small MiniLM cases and pending complete hardware/routing qualification; the separately reserved fresh graph supplement has completed timing and fixture-quality checks. CPU and ANE use the same shared audio frontend; original model files are unchanged.

| Model | CPU warm ms | Default ANE-path warm ms | CPU / ANE | Fixed fixture agreement |
|---|---:|---:|---:|---|
| indra | 173.19 | 101.45 | 1.707 | PASS |
| clip | 56.16 | 32.56 | 1.725 | PASS |
| whisper | 113.12 | 86.16 | 1.313 | PASS |
| depth | 140.76 | 81.18 | 1.734 | PASS with independent blinded agent review |
| mobilenet | 7.11 | 3.89 | 1.828 | PASS |
| minilm | 4.02 | 1.99 | 2.021 | PASS |

| Gate / protocol | Result |
|---|---|
| Equal-model warm ratio | 1.707 |
| Paired-round bootstrap 95% CI | 1.616–1.793 |
| Suite target | ≥1.5×; PASS |
| Maximum model slowdown | ≤5%; PASS |
| Cases / paired process rounds / warmups / timed requests | 22 / 6 / 2 / 5 |
| CPU worker grid / tuning rounds | 1, 2, 4, 8, 12, 18 / 2 |
| ANE host workers | Native default 4; worker flag omitted |
| Independent CPU tuning audit | PASS; all 264 cells retained and winner recomputed |
| Fixed fixture task agreement | PASS with separate Depth synthesis |
| Actual ANE / complete routing qualification | UNPROVEN; three MiniLM cases have no ANE activity and CPU-preferred plans |
| Fresh held-out model coverage | Original ResNet50 and MiniLM-L12 graph timings and fixture quality complete; physical attribution pending |
| Final qualified speed claim / goal completion | UNPROVEN / incomplete |

Warm values above are geometric means across each model’s case medians, not pooled request averages. The unchanged [full report](default-proof-summary.md) retains every case, startup/cache/RSS metric, slower outcome and uncertainty interval. It correctly records Depth as unreviewed at report generation; the later bound synthesis records the completed blinded review.

These are custom native complete-task timings, not HTTP latency, concurrent capacity or inferencekit harness results. File/image decoding is excluded as specified by the frozen timer contract. Whisper WAV decoding and features are included. CPU and ANE share preprocessing changes; frontend microbenchmarks are not ANE backend speed claims. The OS/global cache was not flushed; first-use means the registered plugin cache was empty. Process RSS excludes external Core ML services.

The CPU selection appendix revalidates raw settings, samples, artifacts and registered commands, and recomputes the worker winner independently. The expected Graph appendix is derived from these fixed loaders and bundles; observed receipt counts alone cannot qualify complete routing without that inventory check.

The Depth review covers common-scale blinded panels for every distinct candidate map and preserves all occurrences. It is agent visual fixture agreement, not human review, labeled depth accuracy or broad task accuracy. Numerical errors and the displayed difference contrast are diagnostic, not acceptance tolerances.

Compressed JSON preserves full precision and carries stored/decompressed hashes in `checksums.json`. Full native tensor/task payloads, binaries, caches and later traces remain local under the registered run; this package is not a portable archive of all raw payloads. The original inputs/models and exact source/build identities permit reproduction on supported hardware. Obsolete generated compiler caches from earlier losing screens were reclaimed with a retained inventory; original models, prepared ONNX graphs and raw result records were retained. The current proof cache was not changed.

The previously missed target remains retained in [V13](../zero-touch-ane-m5-max-v13/README.md). No success is inferred for missing hardware or untested models.

The [fresh original-model supplement](fresh-heldout/README.md) retains its complete graph-only report and source. It is separate from this complete-task aggregate. The original strict hardware gate remains UNPROVEN. The richer fixed-suite inspection and independent closure are complete and preserve the CPU-only findings; complete matched qualification is still unfinished. No original failure is rewritten.

The [retained hardware findings](hardware-observations/README.md) show that the smaller MiniLM cases executed without observed ANE activity. Their fast Core ML CPU results remain in the timing aggregate and block complete success under the unchanged protocol. The goal remains active; the hardware audit is not reinterpreted as an all-input ANE pass.

The isolated [generic convolution experiment](experiments/generic-linear-conv/README.md) retains its failed smallest-input hardware hypothesis, complete pilot timings and passing fixture checks. It is not integrated into this measured runtime.

The subsequent [packed pointwise corridor experiment](experiments/generic-linear-conv-corridor/README.md) reduced declared layout work but again produced no ANE activity on the smallest input. Its complete comparison, passing fixture checks, negative capture and independent evidence audit remain separate from the frozen runtime.

The subsequent [shared-projection coalescing experiment](experiments/generic-projection-coalescing/README.md) grouped projections from identical inputs. Its passing fixture checks, complete comparison and negative hardware capture remain retained separately. It is unintegrated and does not establish actual ANE execution.
