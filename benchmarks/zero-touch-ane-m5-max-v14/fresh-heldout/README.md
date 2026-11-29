# Fresh original-model graph supplement

Both prospectively reserved original graphs pass the frozen fixture-quality checks. These graph-only timings exclude input preparation and task postprocessing; they are never included in the original complete-task aggregate. Physical ANE attribution remains pending.

| Original publisher graph | CPU warm ms | Default ANE-path warm ms | CPU / ANE | Paired bootstrap 95% CI | Fixture quality |
|---|---:|---:|---:|---|---|
| Xenova/all-MiniLM-L12-v2 | 17.15 | 5.75 | 2.981 | 2.725–3.060 | PASS |
| onnxmodelzoo/resnet50-v1-12 | 17.00 | 14.63 | 1.162 | 0.941–1.173 | PASS |

ResNet's confidence interval includes CPU parity and slower outcomes; its speedup is uncertain. Warm values are equal-case geometric means of case medians. The complete report retains every case and timing, including process variation.

| Protocol / gate | Result |
|---|---|
| Cases | 7 |
| CPU worker grid | 1, 2, 4, 8, 12, 18 |
| Selected CPU workers, L12 / ResNet | 18 / 8 |
| Default ANE host workers | 4; worker flag omitted |
| CPU tuning / A/A / comparison processes | 84 / 14 / 84 |
| Warmup / timed calls per process | 2 / 5 |
| Balanced paired comparison rounds | 6 |
| Runtime configuration validation | All processes valid; raw winners recomputed |
| Original source / weights | Frozen runtime; publisher graphs unchanged |
| Quality | All initial/changed snapshots checked; CPU A/A-bound classifier and retrieval decisions PASS |
| Source tests | 18 PASS |
| Physical ANE / qualified speed claim | UNPROVEN |
| Inclusion in original suite aggregate | Excluded |

The generic graph CLI reads each original graph path. Classification reuses the frozen normalized RGB fixture values with only the original input binding name changed to `data`; token tensors are bound to the byte-identical original L12 publisher tokenizer. Neither graph is modified. Fixture decision agreement is not a labeled accuracy or broad task-quality claim. FP32 original outputs are completely materialized; precision and generic preparation metadata remain in the full records. Counts describe Graph calls, not device time.

`source/` preserves the exact proposal and executable helpers used. Its preparation-time PENDING labels remain unchanged; later test and collection results are in `source-tests.log`, `pipeline-result.json.gz` and the complete summary. The source manifest hashes are original identities, not hashes of this packaging wrapper. For reproduction, restore these files under the documented `build/zero-touch-ane/heldout-v14/proposed` layout and follow its README with pinned original metadata/models and regenerated fixture bundles. No remote compute was used.

The complete native tensor payloads, binaries and compiled caches remain local in the registered proof directory. This committed evidence package retains registrations, selection/reference bindings, full summaries and source, and is not a portable archive of every raw payload. OS/global caches were not flushed; first-use startup means plugin-cache empty. Original per-process startup and fallback counters remain in the complete report. Competing host work was not stopped.
