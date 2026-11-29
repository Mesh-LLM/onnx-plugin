# Isolated Core ML usage reassessment

Source proposal only. No proposed module imports, tests, builds, inference,
compute-plan inspection or recorder jobs were executed while preparing it.
Executable validation is **PENDING**. Original runtime, protocols, evidence and
the root Swift inspector remain unchanged.

The old inspector serializes unavailable device usage and an unknown future
device enum as the same `unknown` string. This supplement preserves the original
strict failures and prospectively reassesses the exact same compiled models with
the separately built richer inspector. Unavailable usage remains **UNASSIGNED**.
It is never CPU, ANE, zero cost or evidence that an operation was not executed.

| Contract | Requirement |
|---|---|
| Original evidence | Registered V14 runtime, original collection registration, terminal `summary-attempt-0002.json` |
| Inspection schedule | All original cases; one new plan-inspector attempt per case, independently of prior quality or placement outcomes |
| Original diagnostics | Complete CPU and ANE checkpoints, original placement checkpoint/dependency hashes, full artifact inventories |
| Compiled models | Exact relative model path set and full contents bound before/after; no symlinks silently followed |
| Operation preservation | Per-model Counter of operator type, legacy layer name where available, and legacy preferred-device representation; multiplicity preserved despite function traversal order |
| Nil usage | `usage_available=false`, `preferred_device=unavailable`, `supported_devices=[]`; disclosed by operation type and stable structure path |
| Available usage | Preferred CPU or ANE only; preferred GPU, unknown preferred enum or unknown supported enum cannot qualify |
| Supported GPU | Disclosed capability, not proof of selection or execution |
| Strict joins | Unchanged frozen provider/profile/modelID/partition join; known ANE preference must occur in a joined executed partition |
| Static checks | Every frozen nonhardware check retained; only the conflated unknown-device predicate is replaced |
| Hardware | Always UNPROVEN here; whole-window CPU-zero, ANE-positive, gated activity and default flags remain separate |
| Fallback | Graph routes/retries, ORT CPU spans, anticipated CPU preferences and unassigned Core ML operations remain separate; no internal time/fraction claim |
| Failure lifecycle | All independent cases attempted; raw output/log/error retained; no automatic retry of completed failures or partial directories |
| Provenance failure | Stops subsequent native inspector work; original and partial artifacts stay preserved |
| Speed / task quality / goal | Unqualified; inspector elapsed time is diagnostic and excluded from every performance aggregate |

`placement_usage_assessment.py` is the composable component for the original
suite and the separate fresh held-out evidence. It imports only standard-library
data structures. Inject the already bound frozen functions:

```python
assessment = placement_assessment(
    new_raw, original_raw, ane_profile_root, cpu_provider_counts,
    joiner=lambda raw, root, counts: core.join_placement(provider_helper, root, raw, counts),
    qualified_checks=core.qualified_checks,
    selected_valid=selected_workers_valid,
)
```

The returned `revised_static_checks` contains exactly the frozen nonhardware
booleans. Additional schema/inventory/join safety booleans live separately in
`assessment_integrity_checks`. The frozen factory must return its exact Boolean
contract; missing/extra/truthy values fail closed. The untouched new strict join still
contains `unavailable` in `unknown_preferred_devices`; the untouched legacy join
and its failing static checks are retained separately. Consumers must require
`verdict == BOUND_PARTIAL_PLACEMENT` **and** all revised static and integrity checks. Placement
alone cannot complete hardware qualification. Any interpretation that requires
every internal placement to be known remains unproven.

Fields retaining `executed_*`, `executed_total` or `executed_by_type` terminology
count plan inventory inside model/partition tuples joined to provider execution.
They do not prove that each individual operation executed. Reports label this
scope explicitly rather than presenting those fields as hardware operation counts.

Collector reports contain rows keyed by `task` and `case`, with `assessment`,
the new checkpoint hash, original full inventory bindings and exact errors.
Immutable report JSON is paired with `summary-integrity.json`; the Markdown has
its own hash. Original metadata, binaries, helpers, interpreter/environment and
compiled models are rechecked. The base runtime lock and a separate output lock
are held. The frozen actual executable/script owner guard runs before each new
inspection, with an additional orphaned-inspector check. Registration launches
no inspector. Report launches no native process.

The richer inspector must first be built separately by the device owner. The
collector expects an inspector source/build/binary/log binding with
`source_sha256`, `source_unchanged: true`, `returncode: 0`, `binary_sha256`,
`log_sha256`, and the actual compiler `command`
containing the Swift source and `-o` output. This supplement does not build it.
Any compiler-version metadata present in the binding is retained with its hash.
The default enriched receipt is the root-owned `-v2` binding. It preserves the
original successful build receipt and labels its later compiler-version/binary
observations as metadata collected after the build; it is not another build.

| Default artifact | Path relative to `build/zero-touch-ane` |
|---|---|
| Swift source | `coreml_placement_usage.swift` |
| Inspector | `coreml-placement-usage-v3` |
| Build binding / log | `v14-placement-usage-build-binding-v2.json` / `v14-placement-usage-build.log` |
| New evidence | `v14-placement-usage-evidence` |

After the device owner clears execution, run the synthetic tests first. They
forbid native Popen and use injected synthetic joins; the production path calls
the unchanged frozen join. No command below was run during preparation.

```sh
python3 -m unittest discover -s build/zero-touch-ane/placement-usage-v3-proposed -p test_placement_usage.py -v
python3 build/zero-touch-ane/placement-usage-v3-proposed/collect_placement_usage.py --stage register
python3 build/zero-touch-ane/placement-usage-v3-proposed/collect_placement_usage.py --stage collect
python3 build/zero-touch-ane/placement-usage-v3-proposed/collect_placement_usage.py --stage report
```

Append `--resume` to `collect` only to verify completed immutable attempts,
including failures. Partial attempts are never completed or retried. Their raw
files remain inventoried in reports. Use a fresh output for any separately
diagnosed, prospectively registered follow-up. Do not overwrite an old failure.

Apple describes missing device usage as undetermined anticipated usage:
[usage API](https://developer.apple.com/documentation/coreml/mlcomputeplan-85vdw/computedeviceusageformlprogramoperation:?language=objc).
[Preferred devices](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n/deviceusage/preferred)
and [supported devices](https://developer.apple.com/documentation/coreml/mlcomputeplan-1w21n/deviceusage/supported)
are plans and capabilities. The configured
[CPU-and-Neural-Engine option](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine?language=objc)
excludes GPU permission. These descriptions do not establish actual per-operation
execution or exclusive process attribution.

In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".
