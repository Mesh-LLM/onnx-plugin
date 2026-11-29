# Prepared-cache initializer pruning

This change removes dense initializer storage that is provably unused after generic preparation. It does not change graph nodes, arithmetic, precision selection, public inputs/outputs, remaining tensor bytes or original CPU replay. It has no model-name branches. Unsupported scopes retain their initializer list.

Integration targets only `src/execution/cache.rs`. The prepared cache identity already hashes that source file, so the changed serialization receives a separate identity. Public graph-input defaults, initializer outputs, node inputs (including dead nodes), value_info names and dense attribute-tensor names remain roots. Local functions, training/subgraphs, sparse/quantization annotations, opaque contracts, external descriptors and ambiguous/unknown references reject cleanup conservatively.

| Source binding | Exact value |
|---|---|
| Historical main baseline | bca11fac6bb820aea5258fa8ab4b22db7187c079 |
| Validated pruning source inventory | b31049441a882b5ccfbcb5a57a0af035afa4f9cd159a73dff2cd0fa24d1cbf1e |
| Baseline cache.rs SHA256 | a580af261b0c888a44dc3cd5cfef49ea0f0a3aad65eba316f47ed08980217681 |
| Candidate cache.rs SHA256 | fd887b23da48dd3f5ae6a01b64026dcd5d5fa4d2d3b9a135d7f7c1a7f95c3650 |

The independent byte audit confirms the storage change below. All retained initializer fields and their order, every noninitializer graph field and public contract match exactly. Outer metadata is unchanged apart from the separately bound CACHE_KEY value. Original cached source snapshots match. This establishes derived serialization cleanup, not a warm-speed or physical-ANE improvement.

| Audited prepared ONNX | Baseline | Pruned | Removed |
|---|---:|---:|---:|
| Logical file bytes | 135545686 | 45301743 | 90243943 |
| Dense initializer entries | 189 | 102 | 87 |

The following are descriptive observations, not a speed qualification. Load and first request are different timed scopes; neither is full process wall startup. Warm requests use the unchanged complete task, including tokenization, tensor construction, all original outputs, pooling/normalization and ranking. Snapshot/quality work and loading stay outside the warm timer.

| Screen scope | Value |
|---|---|
| Fixture | MiniLM b4-s32; fixed publisher tokenizer and sentences |
| Workers / fresh-process rounds per mode | 4 / 2 |
| Excluded warmups / timed requests per process | 2 / 10 |
| Retained measured cells / frozen quality checks | 10 / all PASS |

| Mode | Round / plugin cache | Warm median ms | Load ms | First request ms | Peak RSS MiB | Fixture quality |
|---|---|---:|---:|---:|---:|---|
| Original ORT CPU | 1 / N/A | 3.953792 | 49.060209 | 4.868958 | 197.391 | PASS |
| Original ORT CPU | 2 / N/A | 3.852416 | 45.906125 | 4.503250 | 198.031 | PASS |
| Prepared CPUOnly, baseline | 1 / empty | 1.897333 | 262.107625 | 285.829458 | 924.422 | PASS |
| Prepared CPUOnly, baseline | 2 / verified prepared reuse | 1.900125 | 174.682041 | 83.953417 | 533.125 | PASS |
| Requested CPU+ANE, baseline | 1 / empty | 1.916292 | 273.094875 | 562.369416 | 925.516 | PASS |
| Requested CPU+ANE, baseline | 2 / verified prepared reuse | 1.907729 | 180.157708 | 105.038500 | 535.828 | PASS |
| Prepared CPUOnly, pruned | 1 / empty | 1.920375 | 217.561541 | 288.589916 | 755.734 | PASS |
| Prepared CPUOnly, pruned | 2 / verified prepared reuse | 1.930125 | 136.087625 | 81.890167 | 360.953 | PASS |
| Requested CPU+ANE, pruned | 1 / empty | 1.922063 | 214.577375 | 549.506917 | 756.781 | PASS |
| Requested CPU+ANE, pruned | 2 / verified prepared reuse | 1.865500 | 132.721125 | 81.813416 | 366.734 | PASS |

“Empty” means the registered plugin cache was empty before that process. OS, Core ML services and global compiler caches were uncontrolled. Reuse verifies prepared artifacts and saved inventory continuity; it does not establish a compiler-cache hit. The compiled weight blobs were not independently reread by the appendix. RSS is process high-water, includes preparation/compiler/snapshot costs and excludes shared services. Logical ONNX reduction is not total cache savings, APFS allocation savings or a demonstrated memory/startup improvement.

| Validation | Recorded result |
|---|---|
| Pruning contract tests | 4 PASS |
| Library tests | 149 PASS; 19 ignored |
| Formatting / clippy / release | PASS |
| Structural appendix / frozen fixture quality | PASS |
| Warm-speed / startup qualification / physical ANE / full goal | UNPROVEN |

The original screen's structural parser failed with `ValueError: not enough values to unpack (expected 3, got 2)`. Its summary remains unchanged. A separate strict parser appendix compared complete encoded fields and recomputed the retained quality/timing evidence. This corrected analysis does not replace the failed attempt. An earlier setup guard rejection is also retained; it stopped before applying source changes.

Prior CPU-control validation belongs to the historical main baseline identified above and its recorded validation-source snapshot. It is not proof for a later integration head. The pruning candidate has its own validation. After integrating, normal required checks still apply to that resulting head.

The audit rehashed its recorded input set and bracketed the analysis. Original model assets were checked only for presence/size; their earlier driver's final full-hash equality is retained rather than independently recomputed. No original model, profile or compiled-weight blob is included in this documentation package. `validation.json` binds local raw records, logs, source/build receipts and audit artifacts.

| Retained artifact (relative to local experiment root) | SHA256 |
|---|---|
| `screen-attempt1/registration.json` | fa5f3f4387924aa74695c3a0d8a0205f04ff2730f71b2b1cd2ec5e542c64568c |
| `screen-attempt1/summary.json` | a8a9f84af830d51ecd5e0db8693605da6ccab70c46455851110277d5f90ea239 |
| `structural-audit-attempt1/audit.json` | 611068884ab19463475b5214cf768dd8cf83a7f6b5672b45011afadfd368610c |
| `structural-audit-attempt1/manifest.json` | 30e763fa9a68ad1cfe5090c5fcbebe78767d4b408bba263b22cb3a4500e4c047 |
| `structural-audit-attempt1/quality-recomputed.json` | 933957832a16547fa0b25b99154f92fc341a5d23d0abd967762a0fecd8ada1e6 |
| `validation-attempt1/summary.json` | f147dda1927c11c5918d699240038af7f9508a08325fb12084fdd4786c73294f |

Local experiment root: `build/zero-touch-ane/experiments/generic-cache-initializer-prune/`. These references require that retained local layout; this is not a portable raw-evidence archive. Every measured mode remains in the table, including slower warm observations. Future experiments must time every runnable variant regardless of quality failure and retain exact errors; only a genuine build/runtime refusal or crash justifies NOT RUN.
