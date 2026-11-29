# Fresh held-out graph proof proposal

This source-only supplement evaluates two prospectively reserved original publisher graphs using the frozen V14 `graph_bench`. It does not alter a model, runtime source, task implementation, primary result, or hardware capture. Execution validation is **PENDING**. No proposed module import, synthetic test, mock, native benchmark, build, or profiling job has run during preparation.

| Binding | Value |
|---|---|
| Runtime commit | `a235f69a98154a4d2b3faf417838151e07b4fcb8` |
| Runtime inventory SHA256 | `72425ed7ebd11142a8b3d2544de9b9ad5af50e75e3bc5f88471cce81808f013b` |
| Authoritative runtime freeze | `build/zero-touch-ane/registered-v14-default/{plan.json,source/}` |
| Existing graph binary SHA256 | `05ec3d8e585d05184f6013e17e03ee6a822f45b57efb2eea5c5bae85a54f06e9` |
| Build binding | `build/zero-touch-ane/v14-build-binding.json` |
| Reserved original graphs | `resnet50/resnet50-v1-12.onnx`; `minilm-l12/onnx/model.onnx` |
| Classification cases | `scan`, `math`, `scan-75pct` |
| Embedding cases | `b1-s32`, `b1-s128`, `b4-s32`, `b4-s128` |
| CPU tuning | Workers `1,2,4,8,12,18`; ascending and reversed rounds; equal-case GM of per-case median over round medians |
| Per-process protocol | Fresh process, warmups `2`, timed calls `5`; every original output extracted/copied |
| CPU A/A | Fresh processes `2` per case, selected explicit CPU workers |
| Comparison | Balanced CPU→ANE / ANE→CPU for `6` rounds per case |
| Native process schedule | Tuner `84`; A/A `14`; paired comparison `84`; total `182` |
| Default ANE workers | `--cpu-threads` omitted, native resolved workers `4` independently checked |
| Executed validation | AST/source-only checks PASS; all executable checks PENDING |

The copied ImageNet224 bundles preserve every existing normalized RGB value and change only the original graph binding to `data`. Their direct RGB resize and normalization recipe is a graph fixture, not an accuracy corpus. Token bundles preserve all token IDs, masks and type IDs; their provenance points to the original L12 model/tokenizer. Registration requires byte-identical original L12/L6 tokenizers and the inspected tokenizer semantics. No filename aliases, graph edits, dimension overrides, raw CPU flags, or diagnostic settings are used.

`register` verifies the authoritative source inventory/commit and original binary/build binding, publisher metadata revision/repository/hash, downloaded originals, all fixed inputs, and helper sources. It copies and fingerprints the existing binary and input JSONs before any execution. Every later stage rechecks registered artifacts and explicit environment. Source, binary, model, input, or bound dependency changes stop execution. The plan binds public compiler/session defaults explicitly; every raw record independently checks resolved graph options, CPU original preparation, and preparation metadata. Resolved ANE requires all generic candidate/retry-safe/checkable facts; original CPU requests require zero fallback counters; ANE requests resolved to CPU must route every call without numerical retries. Root evidence-only script additions can coexist with the unchanged compiled runtime; all frozen source files and relevant live compiled files remain hash-bound.

`register → tune-cpu → aa → collect → report` uses immutable integrity-bound records and stage prerequisites. Selection is independently recomputed from raw native records, settings, commands, hashes, balanced rounds and all cases; cached `configuration_valid` is never authoritative. Missing, partial and failed cells remain represented. Completed failures are not rerun. Partial cells are never silently retried; preserve the proof directory and use a new prospectively registered directory for a new attempt. No eligible worker means `winner=null` and selection UNPROVEN; explicit default CPU workers are used solely to retain every scheduled A/A and timing attempt, with configuration-qualified model/suite ratios UNPROVEN.

Native stages hold both `registered-v14-default/.runner.lock` and the proof output's `.runner.lock`. Before each new native process they also reject a live native benchmark/recorder, including an orphan recorder whose parent no longer owns the lock. Detection recognizes executable/Python-script argv and ignores shell or inline-code bodies, so a status command mentioning a recorder is not an owner. Processes use owned process groups and preserve logs, started/request files, timeouts, exact errors and compressed complete raw outputs. The plugin cache is shared per model/stage across cases, workers, devices and processes; first use must be empty. OS/global caches are unflushed. First plugin-empty load+first and plugin-nonempty load+first are reported separately without claiming OS-cold timing.

The unchanged frozen `scripts/check_heldout_quality.py` checks classification top1/top5-set and the complete embedding cosine/rank matrices against measured CPU A/A uncertainty. Scalar mask-aware mean pooling/L2 normalization follows frozen `examples/heldout_bench.rs` arithmetic, identically outside CPU/ANE timing. Singleton queries require both bound CPU batch-gallery A/A processes at matching padding; cross-batch/padding rankings are checked too. Initial output and every changed-output snapshot are retained and evaluated. Raw numerical differences remain diagnostic; no new tolerance is added. The checker's historical `mobilenet` task label identifies its classifier protocol; original ResNet graph/path/output names remain intact.

Reports retain process timing and quality side by side, including all tuner workers, A/A controls, failures, and slower outcomes. Warm medians, observed CPU/ANE ratios and common paired-round percentile intervals use all registered cases and equal model weighting. Missing cases never shrink aggregate denominators. Configuration-qualified graph timing is distinct from a qualified performance claim; the latter remains UNPROVEN. Native graph timing includes extraction/copy and excludes preparation, task postprocessing, loading and serialization. It is never merged into the primary complete-task aggregate. Execution fallback counters are retained over all warmup/timed calls, missing data stays UNPROVEN, and counts are not device time. Hardware attribution remains UNPROVEN pending a separate matched capture. No hardware stage or goal completion is implemented.

## Files and provenance

| File | Purpose |
|---|---|
| `scripts/benchmark_fresh_heldout_graphs.py` | Registration, serialized collection, immutable lifecycle, tuner verification, reporting |
| `scripts/graph_record_validators.py` | Six byte-exact pure functions from reviewed `benchmark_registered_graphs.py`; historical constants/main excluded |
| `scripts/heldout_graph_quality.py` | Lossless graph-record adapter, scalar f32 postprocessing, frozen checker delegation |
| `frozen/check_heldout_quality.py` | Unchanged V14 checker |
| `scripts/test_fresh_heldout_graphs.py` | Synthetic lifecycle/integrity/selection/default-worker/output/gallery/snapshot tests; native `Popen` forbidden |
| `source-provenance.json` | Reviewed source/input hashes and extracted function identities |
| `proposal-manifest.json` | Final source hashes and validation state |
| `proposal.patch` | Add-only review artifact, paths relative to this proposal |

## Commands after exclusive device clearance

Do not run these while the primary capture or another native owner is live. Synthetic tests have not yet run. They forbid native `Popen` and use temporary synthetic JSON records only.

```sh
python3 -m unittest discover -s build/zero-touch-ane/heldout-v14/proposed/scripts -p test_fresh_heldout_graphs.py -v
```

Use a fresh output path; registration itself launches no model. Keep the same explicit environment for every stage. The default source, binary, original model and input paths are resolved from this repository.

```sh
python3 build/zero-touch-ane/heldout-v14/proposed/scripts/benchmark_fresh_heldout_graphs.py --out build/zero-touch-ane/heldout-v14/graph-proof --stage register
python3 build/zero-touch-ane/heldout-v14/proposed/scripts/benchmark_fresh_heldout_graphs.py --out build/zero-touch-ane/heldout-v14/graph-proof --stage tune-cpu
python3 build/zero-touch-ane/heldout-v14/proposed/scripts/benchmark_fresh_heldout_graphs.py --out build/zero-touch-ane/heldout-v14/graph-proof --stage aa
python3 build/zero-touch-ane/heldout-v14/proposed/scripts/benchmark_fresh_heldout_graphs.py --out build/zero-touch-ane/heldout-v14/graph-proof --stage collect
python3 build/zero-touch-ane/heldout-v14/proposed/scripts/benchmark_fresh_heldout_graphs.py --out build/zero-touch-ane/heldout-v14/graph-proof --stage report
```

Append `--resume` to verify and reuse immutable complete cells after an interruption. Existing partial cells stay partial and existing failed records stay failed. Source/binary/model/input changes require a new registration, never an integrity override.

In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".
