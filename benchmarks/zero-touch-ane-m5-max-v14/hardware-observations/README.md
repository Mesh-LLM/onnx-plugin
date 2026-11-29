# Retained hardware observations: goal incomplete

The deeper audit found genuine CPU-only observed cases. The existing warm timing result measures the requested ANE backend, which can execute through Core ML on CPU; it does not establish ANE use for every input. The original protocol says CPU-only results block complete success. No missing or failing case is removed from the suite and no goal or qualified speed claim is promoted.

| MiniLM-L6 input | Tuned CPU warm ms | Requested ANE-path warm ms | CPU / path | ANE prediction intervals inside profiling workload | Observed placement |
|---|---:|---:|---:|---:|---|
| b1-s32 | 1.359 | 0.604 | 2.249 | 0 | No ANE observed; available plan operations prefer CPU |
| b1-s128 | 4.026 | 2.096 | 1.920 | 0 | No ANE observed; available plan operations prefer CPU |
| b4-s32 | 3.860 | 1.935 | 1.995 | 0 | No ANE observed; available plan operations prefer CPU |
| b4-s128 | 12.307 | 6.350 | 1.938 | 7,587 | ANE activity observed; matched CPU control has no ANE intervals |

Interval counts come from separate instrumented loops, not the timed comparison, and are not request counts, device time or utilization. All matched MiniLM CPU captures have zero ANE intervals. Missing plan mappings stay unassigned; no operation count is converted into a CPU/ANE percentage. Positive system-wide activity is corroborating evidence, not exclusive PID attribution.

| Evidence gate | Result |
|---|---|
| Primary hardware slots | 43 complete; 1 retained interrupted outer checkpoint |
| Retained raw interval/clock seals | 44 valid |
| Primary diagnostic/profiling task snapshots | 88 PASS, including every initial/changed output |
| Richer plan inspections | All 22 complete; 19 meet partial-placement static gates; 3 fail known ANE-preference gate |
| Independent full inventory/assessment audit | PASS for evidence integrity; placement qualification UNPROVEN |
| Placement source / closure tests | 10 / 9 PASS |
| Physical complete-suite qualification | UNPROVEN |
| Full qualified speed claim / goal | UNPROVEN / incomplete |

The legacy inspector collapsed unavailable device usage and an unrecognized compute-device enum into one string. The richer inspector separates these cases and records supported capabilities and stable structure paths. Its new assessment preserves complete model/operation inventories, exact executed profile/modelID/partition joins, all original checks except that classification ambiguity, and every original failed verdict. GPU preference or unknown available/supported enums still fail. Unavailable usage is not labeled CPU, ANE, zero cost or non-execution.

The initial inspection report failed because tuple-bearing Python joins were compared directly to JSON-loaded lists. Its exact error is retained. The separate read-only closure canonicalizes JSON representation only, recomputes all sealed raw assessments, and brackets complete original/compiled/inspection inventories before and after the full suite. Evidence integrity PASS explicitly preserves the genuine negative placement gates and cannot promote them. Inspection was not repeated. A planned matched-confirmation driver was not launched from this negative all-suite result.

The timing and quality targets remain as originally measured. The isolated [constant-weight MatMul-to-pointwise-convolution experiment](../experiments/generic-linear-conv/README.md) now has timing, fixture-quality and matched hardware results. It passed fixture quality but still produced no ANE activity on the smallest MiniLM input, so it remains unintegrated. Original models and the measured runtime remain unchanged.

Full traces, compiled model bundles and raw native tensor payloads remain local; the package retains complete summaries, registrations, inventory hashes, failed-report evidence and executed audit/inspector source. Source proposal PENDING labels describe their preparation time; later executable validation is in the retained logs. Inspector compiler-version metadata was observed after the successful build, as explicitly recorded in its extended receipt. Hardware clock alignment assumes preserved filesystem timestamps and a stable host clock; raw XML/hash/ns-mtime seals are revalidated, not reconstructed historical timestamps.
