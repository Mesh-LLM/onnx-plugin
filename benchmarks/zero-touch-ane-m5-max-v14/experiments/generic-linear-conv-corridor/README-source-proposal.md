# Generic packed pointwise corridor experiment

This is an isolated source proposal over the validated MatMul-to-Conv implementation. The preceding Conv experiment remains a failed experiment: its source, caches, native results, quality artifacts and physical negative controls remain unchanged in `../generic-linear-conv/`. Nothing here establishes a speed or hardware claim.

| Prior Conv finding | Retained implication |
|---|---|
| Candidate slower than parent in three of the four MiniLM pilot cases | Do not integrate the standalone Conv rewrite |
| Small-shape matched physical capture has no ANE predictions | Requested ANE and supported compute-plan devices do not establish ANE execution |
| All known Conv operations prefer CPU in the inspected small-shape compute plan | Scheduling hypothesis failed; keep the negative hardware evidence |
| Pilot fixture agreement passed | Task quality does not qualify CPU-only execution as ANE |

The next hypothesis isolates layout overhead. Instead of restoring original logical layout after every Conv, retain `[1,C,1,M]` through proven same-dtype pointwise operators and feed the next eligible projection directly. A packed value carries its unchanged logical-prefix anchor, logical rank, channel width and dtype. Reuse the same source-input pack across sibling projections, including compatible single-channel broadcasts. The pointwise whitelist contains only attribute-free standard unary and binary operators. Every dynamic operand must carry the same proven prefix anchor. Immutable scalar/channel broadcasts with leading dimensions equal to one receive constant-foldable Reshape aliases; original tensor bytes and external-data descriptors remain intact.

Restoration is lazy and memoized before an original-layout consumer or public output needs the old logical name. Cast, normalization, Softmax, reductions, shape/control and opaque operations remain in original order with unchanged inputs, attributes and arithmetic. Mixed packed/unpacked fanout computes the arithmetic once. Only stale value_info entries for packed-only logical names are removed; dense intermediate annotations do not force extra layout work. Public input/output declarations remain exact. Unsupported original user nodes are never pruned.

One prerequisite prevents dependence on later optimizer dead-code removal: precision::Report now carries ephemeral exact provenance for its own generated FP16-to-FP32 restoration Casts. After the same graph preflight, the corridor pass removes only exact recorded Cast nodes with unique definitions, zero actual consumers and no public-output obligation. User Casts, live FP32 normalization boundaries and public values remain. Functions, training/control/nested graphs and other refused contracts block pruning before implicit lexical captures can be missed. Stale metadata for a removed compiler value alone is removed. All live precision choices and original Cast boundaries remain unchanged. Compiler cache identity already includes both runtime source files.

Inherited positivity proofs, internal-empty refusal, symbolic input support and pre-execution empty-public-input original-CPU routing remain intact. Layout propagation does not change precision selection, epsilon, masks, reduction order, public output selection or model files. No model, architecture, task or tensor spelling selects behavior. This can enlarge a contiguous eligible layout region; it does not remove retained FP32 boundaries or prove ANE scheduling.

| New source verification | State |
|---|---|
| Text diff check | PASS |
| Formatting, compilation and clippy | PENDING; source author ran none |
| Semantic tests | PENDING; source written only |
| Native timing, quality and physical attribution | PENDING; no model execution |

Tests cover a diamond activation DAG, scalar/channel constants, shared projection input and channel-one broadcasting, symbolic batch/sequence shapes, mixed-layout fanout, public intermediates and dense/sparse metadata producing the same execution graph. Original and every runnable lowered variant are timed before quality assertions; every CPU iteration and original output is retained for comparison. A separate preselected-FP16 fixture verifies remaining Cast identities and complete snapshot agreement. Structural refusals cover unknown broadcasts, wrong dtypes, different prefix anchors, Cast/normalization/control/opaque boundaries, dead user Cast preservation, exact unused compiler-restoration removal, live normalization/public preservation, stale provenance and hidden graph captures/functions.

Root coordinates formatting and all validation in this experiment's separate target. After registering formatted source and release binaries, compare original CPU4, parent default requested ANE, the retained failed standalone Conv binary and this corridor binary on the frozen MiniLM cases, with fresh CPU A/A controls and per-length batch-four galleries. Preserve every complete output and changed snapshot, cross-batch/padding check, timing and error. Include matched CPU/ANE physical capture and exact plan/source/model joins. This is an exploratory screen with inherited CPU tuning, not full-suite or unseen-model qualification. Fresh held-out models remain unseen until their separate protocol freeze.

In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".
