| Closure | Result |
|---|---|
| Audit integrity | PASS |
| Placement qualification | UNPROVEN |
| Hardware / speed / complete internal CPU time | UNPROVEN / UNPROVEN / UNPROVEN |

| Task / case | Placement | False static gates | Known anticipated CPU / ANE plan operations in joined partitions | Unassigned plan inventory in joined partitions |
|---|---|---|---:|---:|
| clip/scan | BOUND_PARTIAL_PLACEMENT |  | 740 / 414 | 3925 |
| clip/math | BOUND_PARTIAL_PLACEMENT |  | 740 / 414 | 3925 |
| clip/scan-75pct | BOUND_PARTIAL_PLACEMENT |  | 740 / 414 | 3925 |
| depth/scan | BOUND_PARTIAL_PLACEMENT |  | 211 / 349 | 1445 |
| depth/math | BOUND_PARTIAL_PLACEMENT |  | 211 / 349 | 1445 |
| depth/scan-75pct | BOUND_PARTIAL_PLACEMENT |  | 211 / 349 | 1445 |
| indra/scan | BOUND_PARTIAL_PLACEMENT |  | 2952 / 2430 | 20406 |
| indra/math | BOUND_PARTIAL_PLACEMENT |  | 752 / 294 | 3547 |
| indra/scan-75pct | BOUND_PARTIAL_PLACEMENT |  | 2776 / 2608 | 20427 |
| indra/scan-125pct | BOUND_PARTIAL_PLACEMENT |  | 2849 / 2786 | 21410 |
| indra/scan-90deg | BOUND_PARTIAL_PLACEMENT |  | 2952 / 2430 | 20406 |
| indra/scan-180deg | BOUND_PARTIAL_PLACEMENT |  | 2952 / 2430 | 20406 |
| minilm/b1-s32 | UNPROVEN | ane_preferred_operations_present | 272 / 0 | 855 |
| minilm/b1-s128 | UNPROVEN | ane_preferred_operations_present | 272 / 0 | 855 |
| minilm/b4-s32 | UNPROVEN | ane_preferred_operations_present | 272 / 0 | 855 |
| minilm/b4-s128 | BOUND_PARTIAL_PLACEMENT |  | 83 / 189 | 855 |
| mobilenet/scan | BOUND_PARTIAL_PLACEMENT |  | 2 / 99 | 564 |
| mobilenet/math | BOUND_PARTIAL_PLACEMENT |  | 2 / 99 | 564 |
| mobilenet/scan-75pct | BOUND_PARTIAL_PLACEMENT |  | 2 / 99 | 564 |
| whisper/speech-original | BOUND_PARTIAL_PLACEMENT |  | 47 / 154 | 710 |
| whisper/speech-3sec | BOUND_PARTIAL_PLACEMENT |  | 47 / 154 | 710 |
| whisper/speech-double | BOUND_PARTIAL_PLACEMENT |  | 47 / 154 | 710 |

Read-only reassessment closure, not an additional device inspection or inference experiment.
Unavailable usage remains unassigned. Anticipated preferences/capabilities and inventories inside joined partitions do not prove per-operation execution.
Physical hardware evidence, speed, task quality and complete internal CPU time/fallback quantification remain independently UNPROVEN.
Full before/after and local snapshots establish equality at observations, not absence of transient changes. Original artifacts are never rewritten.

Canonical JSON comparison changes serialization representation only. Original failed report, raw outputs, Boolean negative gates and inspector elapsed times remain retained.

[]
