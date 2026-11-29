# Generic parallel projection coalescing experiment

This is an isolated source-only proposal over the exact formatted packed-corridor source. The parent corridor's small-case matched capture produced zero ANE predictions; its failure and every earlier experiment remain unchanged. This proposal tests a scheduling hypothesis and establishes no hardware, quality or performance result.

| Identity / scope | Value |
|---|---|
| Frozen base commit | `a235f69a98154a4d2b3faf417838151e07b4fcb8` |
| Parent formatted corridor inventory | `051c4aa31e93e04fda38c9515afbf53b9a49c0b89c71ffc7b4c699390f081001` |
| Parent formatted patch | `a0811e88c6517bd9757fe013f77d823afcf127ad55570778ae1aeb347d3eb5e2` |
| Source modifications relative to parent | `src/execution/linear.rs`, `src/execution/linear/tests.rs` only |
| Public API/configuration/model assets | Unchanged |
| Formatting, builds, tests, inference, profiling | NOT RUN by source author |
| Hardware / speed / task quality / goal | UNPROVEN / UNPROVEN / UNPROVEN / false |

The pass groups standard attribute-free MatMul nodes by **the same actual input value identity**, its proven dtype and fixed positive inner width. Each RHS must be a nonoverridable initializer already present in the graph passed to this layout pass. Shape/type/nonempty proofs, bounded rank and the existing whole-graph guards still apply. The summed positive output width uses checked integer arithmetic; overflow refuses the group. Both FP32 and already selected FP16 are eligible, with no new precision selection or rounding. No model, architecture, task, path, node spelling or output signature selects behavior.

At the first group member, the common input is already defined and every RHS initializer is available. A constant-foldable `Concat(axis=1)` references the original weight tensors in member order. The existing Transpose/Reshape kernel layout produces one pointwise Conv with the combined output width. Slice operations on packed channel axis one immediately create all member aliases, so an original consumer before a later sibling MatMul remains topologically valid. Later sibling MatMuls are omitted only because their arithmetic has already been computed by the combined Conv. There is no additional arithmetic, user-node pruning, initializer reencoding or output concatenation/reduction.

Packed aliases continue through the inherited pointwise corridor. Each original projection is restored lazily when its public output or original-layout consumer requires it. Original MatMul names, documentation and metadata properties remain on the corresponding restoration or, for packed-only members, the corresponding Slice. Existing public declarations and initializer bytes remain exact. Cast, normalization, Softmax and all other inherited boundaries retain their original operations, attributes and inputs. Original graph outputs remain in their original order.

RHS values produced by Constant, Identity, Cast, Transpose or other nodes are excluded from **coalescing**, even when the inherited single-projection rewrite proves them immutable. They keep their original producer ordering. Different input identities, dtypes or K contracts cannot form a group. Dynamic/overridable RHS values remain ordinary MatMul nodes. Existing internal-empty refusals and pre-execution empty-public-input routing to the immutable original CPU graph remain unchanged. Cache identity already hashes the changed layout source.

| Added or extended test contract | Source coverage |
|---|---|
| Parallel two/three projections | Unequal output widths; original and coalesced CPU variants timed before quality assertions |
| Dynamic leading dimensions/ranks | Symbolic and unspecified dimensions with positive runtime shapes; ranks two through four |
| Interleaved consumers | Packed Relu and original-layout Softmax before later sibling MatMuls; all packed Slice aliases available early |
| Public outputs/mixed fanout | Original output names/shapes, input identity copy and complete per-iteration snapshots |
| Shared RHS | Repeated references to the same immutable initializer, including three members |
| Existing precision islands | Inherited timed FP16 test now also requires coalesced parallel half projections |
| Metadata | Exact restoration metadata and packed-only Slice metadata |
| Refusals | Different actual input, dtype/K mismatch, dynamic/overridable RHS, late-produced constant RHS and combined-width overflow |
| Topology/bytes | Defined-before-use, unique tensor definitions, untouched original initializer/public contracts |

The tests use the inherited CPU observer and existing numeric checks. These are synthetic implementation checks, not changes to the registered task-quality policy and not device qualification. Every runnable compared variant is timed before agreement assertions; build/runtime errors retain their exact NOT RUN error and cannot suppress the competing variant or subsequent cases. No tests have run during this source preparation.

Root owns formatting and serialized validation, then fresh baseline/candidate timings and quality checks regardless of failures. Qualification still requires actual ANE activity, matched whole-window CPU zero/ANE positive controls and a positive gated ANE interval, exact identity/provider joins, unchanged task-quality rules and full final performance proof. A wider Conv or fewer requested dispatches does not establish an ANE result. This experiment is unintegrated.

`coalescing-only.patch` contains the delta from the formatted corridor; `candidate.patch` contains the full patch from the frozen base, including the inherited corridor. `source-files.json` contains the same sorted source inventory used by the parent validation method. `source-proposal.json` binds those artifacts and explicitly leaves executable validation pending.

In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".
