# Zero-touch ONNX on ANE: protocol v1

This protocol defines the next experiment, not achieved performance. Its goal is
fast, reliable inference from original ONNX bundles through the shared backend,
with `device: ane` as the only acceleration setting users need. Target: at least
1.5× geometric-mean warm speedup over tuned CPU, with no suite model more than
5% slower. The target covers the fixed suite below; it does not promise that
every ONNX operator, dtype or shape can execute efficiently on ANE.

The suite, input recipes, aggregation and mandatory checks below are fixed for
v1 before candidate evaluation. Execution registration is still incomplete:
generated input/tensor hashes, complete asset manifests, final executable hashes
and the task-quality acceptance checks must be bound in a run manifest before final
measurement. This document alone is not a completed benchmark registration or a
quality result. The user selected **same task quality; small numerical
differences allowed** on 2026-11-29. The prospective task-agreement policy below
implements that choice; it does not relabel historical exact-output failures.

## What counts as generic

Original `.onnx` files and external tensor files must remain byte-identical.
The shared backend may create content-addressed compiled/prepared copies using
model-independent rules. Such rules must operate on ONNX semantics and tensor
metadata, preserve the public input/output contract, and apply identically to
unseen graphs. Generic precision changes require separate quality qualification.
Operator-pattern lowering is allowed when its correctness follows from that
pattern's ONNX semantics, without identifying a particular model or architecture.

No model-name, filename, graph-signature, architecture or task-based acceleration
branches count toward this goal. Existing task tokenization, image processing,
audio processing and decoding may remain in adapters; adapters must not rewrite
graphs or choose acceleration policy to make a specific model fast. CPU fallback
is allowed and disclosed, but a CPU-only result does not prove ANE acceleration.

The existing Indra result uses custom FP16 recognition preparation, output
pruning and CPU selection for particular graphs. Its 1.39× result remains a
historical optimized reference. It cannot count as zero-touch generic success.
The new Indra candidate and CPU control must use the original graphs, original
outputs and the same shared execution policy used for the other models. If that
path is unavailable, the Indra suite row is NOT RUN and the suite is incomplete.

## Fixed model suite

All six models have equal weight in the final suite aggregate. Model selection
must not change after observing candidate performance. Missing, slower,
unsupported or incorrect cases remain in the report and block a complete
success claim. Additional models can supplement v1; substitutions require a new
protocol version and an explanation, while retaining all v1 outcomes.

| ID | Role | Original FP32 artifact | Revision | Coverage |
|---|---|---|---|---|
| `indra` | Development | `datalab-to/indra-ocr`; nine files in the existing asset manifest | `bd02167fdf2005a19962cc15188f8496a2c87d3b` | OCR pipeline, convolutional graphs, multiple shapes and scripts |
| `clip` | Development | `Xenova/clip-vit-base-patch32`; original vision/text graphs and tokenizer files | `6b7c523703ae26e39be4b03774966f8571c7f523` | Vision/text transformer encoders and attention |
| `whisper` | Development | `onnx-community/whisper-tiny`; original encoder and merged decoder | `ff4177021cc41f7db950912b73ea4fdf7d01d8e7` | Encoder, control flow, iterative decoding and growing KV tensors |
| `depth` | Development | `onnx-community/depth-anything-v2-small-ONNX`; original model plus external data | `c3b67641fd837b2368757101311e5d21e511441e` | Dense image output, transformer/convolution mix, external weights |
| `mobilenet` | Held out | `onnxmodelzoo/mobilenetv2-12`, `mobilenetv2-12.onnx` | `23a2a25eaaa6fcd61865414c8a1acf13dda66b7a` | Small convolutional classifier, depthwise convolution, short-request overhead |
| `minilm` | Held out | `Xenova/all-MiniLM-L6-v2`, `onnx/model.onnx` and pinned tokenizer/config files | `751bff37182d3f1213fa05d7196b954e230abad9` | Text-only encoder, integer inputs, multiple sequence lengths and batches |

The first four bundles are already checksummed in
[the prior comparison](https://github.com/Mesh-LLM/onnx-plugin/tree/190d6c8afe6daadca2ce5608ab7f844f548c45c0/benchmarks/generic-ane-m5-max/assets).
The two new ONNX file identities were read from publisher metadata on
2026-11-29; verify downloaded bytes against them:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| MobileNet `mobilenetv2-12.onnx` | 13,964,571 | `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5` |
| MiniLM `onnx/model.onnx` | 90,387,606 | `759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e` |

These are publisher/community ONNX exports, not exports produced for this
optimization. Their primary artifact sources are the
[ONNX Model Zoo MobileNet bundle](https://huggingface.co/onnxmodelzoo/mobilenetv2-12/tree/23a2a25eaaa6fcd61865414c8a1acf13dda66b7a)
and [Xenova MiniLM bundle](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9).

Held-out models may be downloaded and their CPU fixture/reference paths tested
before freeze. Do not use their ANE timings, partition profiles or quality
results to choose backend policy before the candidate is frozen. Apply the
frozen candidate once, including CPU tuning under the identical predetermined
search below. If their results drive another implementation change, publish
that fact; they become development models and fresh held-out models are needed
for a new generalization claim. Existing arbitrary-name/batch toy graphs remain
contract tests, not additional models in the performance aggregate.

## Fixed input cases

These cases provide regression and shape coverage. They are not an accuracy
corpus. Before a broad task-quality claim, add a separately registered labeled
evaluation set without replacing these cases or relaxing prior outcomes.

Image inputs are `scan.png`, `math.png`, and `scan-75pct`: resize `scan.png` to
`floor(3*width/4)` × `floor(3*height/4)` with the same Triangle filter used by the
existing Rust quality example. Register generated pixel/tensor hashes, decoder
version and dimensions; both devices consume identical prepared input values.
Indra additionally uses `scan-125pct`, `scan-90deg` and `scan-180deg`, matching
the existing six-case OCR quality screen. All six Indra cases are timed.

| Model | Cases and complete request work |
|---|---|
| Indra | The six OCR cases above, math disabled; complete page recognition and original task outputs |
| CLIP | Each of the three images; the same four text labels, in this order: `a scanned document`, `a photograph of a dog`, `a landscape`, `a mathematical equation`; full image embedding, all four text embeddings and complete cosine ranking; no embedding/result reuse |
| Whisper | Original `speech.wav`; its first 48,000 PCM frames; and original PCM + 8,000 zero frames + original PCM; preserve 16 kHz mono PCM16. Complete English transcription, greedy generation, 128-token cap, request-local KV state. Report actual token counts and cap termination; never shorten candidate work to match a faster time |
| Depth | Each of the three images; complete depth map at native output resolution, with dimensions, units and every value retained |
| MobileNet | Each of the three images at batch 1; convert to RGB, resize directly to 224×224 using Triangle, pack NCHW, scale to [0,1], normalize by publisher mean/std; retain all 1,000 class scores and full ranking. This is pipeline equivalence on these fixtures, not ImageNet accuracy |
| MiniLM | Exact sentence list below, at batches 1 and 4 and padded token lengths 32 and 128, giving four cases; tokenizer truncation/padding and masks identical across devices; retain all raw graph outputs plus mask-aware mean-pooled, L2-normalized embeddings and pairwise similarities |

MiniLM sentence list, UTF-8 without trailing spaces:

1. `The quick brown fox jumps over the lazy dog.`
2. `A fox leaps over a sleeping dog.`
3. `Mesh routes inference to the node serving the model.`
4. `The weather forecast predicts rain tomorrow.`

Batch 1 uses sentence 1; batch 4 uses all four sentences in that order. Use the
publisher's tokenization, including special tokens and attention masks. Padding
lengths are request tensors, not modifications to the model. An export that
rejects a planned case produces a retained failure; do not silently change it.
For batch-1 retrieval checks, compare the query against the other three frozen
CPU batch-4 gallery embeddings at the same padding length. A missing gallery is
UNPROVEN; a singleton's empty neighbor list cannot establish quality agreement.
Mean pooling and normalization follow the
[published MiniLM recipe](https://huggingface.co/Xenova/all-MiniLM-L6-v2/blob/751bff37182d3f1213fa05d7196b954e230abad9/README.md).
MobileNet normalization follows its
[published preprocessing](https://huggingface.co/onnxmodelzoo/mobilenetv2-12/blob/23a2a25eaaa6fcd61865414c8a1acf13dda66b7a/README.md).

The checked-in source fixture SHA-256s are:

| File | SHA-256 |
|---|---|
| `tests/fixtures/scan.png` | `5580833d8920e9f0e74605b1045bc226944cd137a3e3426ba766782e7aa9e171` |
| `tests/fixtures/math.png` | `bb4eba65ba493c58da11a8122a0fc3a3b9c40d0a94d6d6c600bb7980347db419` |
| `tests/fixtures/speech.wav` | `04c98a9645e686da3591bda25d16548b652407f5e422fce56c8957cc1d0d1cd8` |

## Quality: same task quality, small numerical differences allowed

Run a CPU A/A control through the complete pipeline in separate fresh processes.
Keep output shape/name/dtype contracts, finite-value checks, complete request
work, repeat-request isolation and source-asset identity mandatory for every
variant. Retain raw named graph outputs for graph tests, and full task outputs
for task tests; do not select convenient output subsets after seeing drift.

Compare the generic candidate with the tuned original FP32 CPU path. Exact raw
output agreement remains a diagnostic observation, not a rejection gate for
this policy. Preserve all earlier runs and their exact-policy verdicts; a fresh
run can qualify only under its own prospectively registered policy. State source
weight, internal compute and public IO precision explicitly for each variant.

The following conservative task-decision thresholds are registered before
candidate quality evaluation. Word normalization means split on non-alphanumeric
characters, lowercase and compare the complete ordered sequence, matching the
existing speech fixture test. Do not omit low-confidence cases after testing.

| Model | Mandatory fixture task checks | Prospective threshold |
|---|---|---|
| Indra | Complete normalized word sequence per line, line/block reading order, block kinds, orientation and vertical status; all geometry/confidence finite | 100% agreement with CPU on all registered cases; no lost, inserted or substituted words; numerical geometry/confidence differences are diagnostic |
| CLIP | All labels returned exactly once, complete sorted label ranking and top label | 100% ordered-label agreement on all registered cases; full score/cosine errors reported as diagnostics |
| Whisper | Complete normalized transcript, requested/detected language, no missing segment, correct EOS rather than cap truncation, repeated-request isolation | 100% normalized-word and language agreement on all registered cases; punctuation/capitalization and generated token-count differences are reported, not automatic failures |
| MobileNet | Complete 1,000-score vector; top-1 and top-5 class decisions | 100% top-1 agreement and identical top-5 set on all registered cases; full score errors and top-5 ordering differences reported |
| MiniLM | Original raw output structure, complete pooled embeddings, retrieval/ranking decisions for the fixed sentence list, batch/padding consistency | 100% ordered nearest-neighbor agreement with CPU across available distinct sentences; no decision changes across batch/padding cases; cosine and raw embedding drift reported |
| Depth | Same map dimensions and units; finite complete map; coarse relative-depth structure and an independent quality review | 100% agreement on the region-order screen defined below, plus a separately recorded review; map RMSE/max-error/rank correlation are diagnostic rather than exact-byte gates |

Resolve ranking ties using the CPU A/A control: a decision is unambiguous only
when its CPU score difference exceeds the largest corresponding A/A difference.
Publish ambiguous cases and tie sets rather than inventing a tolerance from the
candidate's error. Ties cannot be counted as evidence for a strict ranking win.

The depth region-order screen divides each CPU and candidate map into the same
4×4 grid of non-overlapping regions (integer boundaries `floor(k*size/4)`), takes
each region's mean, and compares every unordered region pair whose CPU means
differ by more than 1% of the CPU map's full value range and the A/A uncertainty.
Every such pair must retain the same ordering. This is a prospectively defined
coarse task-decision check, not a claim that 1% pointwise error is acceptable.
Empty grids, a zero reference range or no unambiguous pairs give UNPROVEN, not
PASS. Require a fresh recorded side-by-side/blinded review for missing structure,
boundaries and artifacts, or a separately registered labeled depth evaluation;
without it final depth task quality remains UNPROVEN even if this screen passes.

When labeled evaluation data are bound before final qualification, require no
additional errors on previously correct cases and no degradation of aggregate
OCR/ASR CER/WER, CLIP classification/retrieval decisions, MobileNet top-1/top-5
accuracy, MiniLM retrieval accuracy and depth task metrics relative to CPU A/A
uncertainty. Pin the complete corpus and metric implementations before candidate
evaluation; do not add a permissive margin after inspecting a failure. Report
per-case outcomes and denominators. Missing or underpowered task evidence is
UNPROVEN, not proof of equal quality. The fixture suite provides regression and
decision agreement evidence only; it cannot support a general accuracy claim.

## Performance and hardware protocol

1. Preserve the prior result bundle untouched. Record original shared-backend,
   each single-change experiment and final generic-candidate results separately.
   Keep an append-only ledger with source, binary, input, asset and runtime
   hashes plus exact commands. No model-specific acceleration knobs are exposed
   to users or injected by the benchmark.
2. Tune CPU thread counts independently for CPU and ANE using the same fixed
   search `{1, 2, 4, 8, 12, 18}` (bounded by available logical CPUs). Use two
   excluded warmups and three exploratory repetitions per input case; choose
   one thread setting per model/device by the geometric mean across its cases.
   Publish every screen, selected setting and environment. Thread tuning in the
   benchmark is a control, not a requirement for users to achieve default ANE
   performance. Separately measure the plugin's automatic/default setting.
3. Freeze the final implementation and resolved settings. Use six balanced
   fresh-process rounds, alternating CPU/ANE and ANE/CPU, two excluded warmups
   and five measured complete requests per input case. Serialize device work;
   record competing load, memory/swap and thermal information available on the
   host. Keep all repetitions, including slow samples and failures.
4. Time complete native tasks with the same boundaries on both devices:
   preprocessing from decoded images or WAV bytes, graph execution, tensor
   materialization/synchronization and task postprocessing. File reads, image
   decoding, model loading and JSON serialization stay outside warm latency.
   Whisper WAV decoding and feature extraction stay inside. Publish graph-only
   timings separately; never substitute them for complete-task gains. For the
   generic tensor API, additionally measure identical prebuilt named tensors to
   fully materialized original named outputs, including every graph output.
5. Report per-case median and descriptive pooled p95, per-model aggregate,
   throughput at concurrency 1, CPU threads, process peak RSS, completed output
   work and numerical/task verdicts. Report load + first complete request with
   an initially empty plugin cache, cached fresh-process startup and unseen-shape
   costs separately. State whether OS/global Core ML caches were flushed; do
   not label an empty plugin cache as a globally cold machine.
6. Compute each case's ratio as CPU median round latency divided by ANE median
   round latency. A model's ratio is the geometric mean over all its fixed
   cases. The suite ratio is the geometric mean over all six model ratios,
   giving each model equal weight. Bootstrap paired process rounds (10,000
   fixed-seed resamples), retaining within-round cases together, for 95%
   intervals. Publish point estimates and intervals. Target: suite ratio ≥1.5
   and each model's ANE/CPU ratio ≤1.05; intervals must accompany conclusions,
   with inconclusive nonregression labeled UNPROVEN rather than passed.
7. After unprofiled timing, collect matched CPU and ANE ORT traces, join executed
   Core ML partitions to compute plans and capture Neural Engine prediction
   activity on the exact candidate binary, inputs and settings. Require CPU-only
   controls, no GPU provider/placement, no unmatched executed partitions and
   hardware activity corroborated against controls. Quantify CPU fallback and
   partition fragmentation; plan node counts and prediction interval counts are
   not percentages of execution time or ANE utilization.

In every experiment (quantisation, precision, activation bit-width, kernel or
graph change, approximation, any optimisation), measure the speed of every
variant even when its quality fails or is broken. Never skip, defer or drop a
timing because quality broke. Record quality and speed side by side, and label
a broken-quality row as such, but still time it. If a timing truly cannot run
(the build is refused, or it crashes), report it as NOT RUN with the exact error,
never "skipped because of quality".

## Support envelope and completion evidence

Document observed support by ONNX opset/domain, tensor dtype/rank, constant vs
dynamic inputs, symbolic/anonymous shapes, external data, control flow and
outputs. Include explicit rejection/fallback cases and cache invalidation tests.
Observed support for this suite is not proof for every combination in an opset.
Use ONNX Runtime's
[Core ML operator and option documentation](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
as implementation context, not evidence that a particular graph used ANE.

Completion requires the shared implementation, no acceleration exceptions in
adapters, immutable source bundles, all six model rows and planned cases, agreed
quality qualification, actual ANE evidence, measured startup/memory/fallback,
the performance targets and a reproducible reviewable PR. A missing input,
unsupported operator, CPU-only result, failed quality gate or missed target is
published as incomplete/failed evidence; it does not shrink the goal.

Immediate sequence: preserve a baseline binary; run isolated optimization-level
and Core ML-format screens on development models; improve shared compilation
and fallback policy; implement the registered multi-input and generic-tensor
measurement paths; pin generated inputs and quality choices; freeze; then run
held-out validation and final balanced timing/hardware evidence. The existing
four-model runner can provide early screens but cannot by itself satisfy this
six-model, multi-input, original-graph protocol.

The resumable runner also has a `screen-development` stage. After registration,
it runs fresh CPU A/A controls and ANE candidates on every development input at
the native default thread setting. It never executes the held-out models and
does not contribute records to final comparison statistics. This screen may
reject a candidate before held-out evaluation; source changes require a new
registration rather than modifying an existing snapshot. Its timings remain
exploratory, and every runnable candidate is timed before quality is checked.
