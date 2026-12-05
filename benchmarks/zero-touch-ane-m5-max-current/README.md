# Current generic ONNX backend on M5 Max

The plugin uses `device: ane` with the original ONNX assets. [Final warm timing](#default-and-tuned-ane-timing-confirmation) · [Startup](#guarded-startup-and-shape-specialization) · [Hardware coverage by fixture](#default-ane-hardware-coverage-by-fixture) · [Observed ops and tensor shapes](#observed-graph-contracts) · [Registered suite and quality policy](../../docs/ane-zero-touch-protocol.md) · [CPU controls](../../docs/ane-cpu-controls.md)

## Qualified per-model release matrix

The warm timings compare the default ANE path against each model's fastest task-quality-qualified CPU path on M5 Max. Both arms used the original ONNX bundles. Task checks and hardware activity came from matched replays. Earlier results remain below for comparison.

| Model | Warm CPU | Warm default ANE | Paired speedup (95% CI) | CPU / ANE prediction intervals |
|---|---:|---:|---:|---:|
| Indra | 32.396 ms | 20.791 ms | 1.558× [1.547–1.571] | 0 / 470 |
| CLIP | 43.813 ms | 25.726 ms | 1.703× [1.691–1.728] | 0 / 255 |
| Whisper | 18.023 ms | 11.803 ms | 1.527× [1.519–1.534] | 0 / 67 |
| Depth Anything | 105.691 ms | 63.626 ms | 1.661× [1.653–1.709] | 0 / 200 |
| MobileNetV2 | 1.826 ms | 0.839 ms | 2.176× [2.112–2.280] | 0 / 56 |
| MiniLM | 1.492 ms | 0.916 ms | 1.629× [1.593–1.681] | 0 / 158 |

Whisper's registered timing uses explicit English. Its automatic-language path uses CPU fallback. The first warm timing run had a confidence interval that crossed the release threshold. The longer repeat used the same binary, CPU policy and fixtures, then qualified on the previously evaluated and independent speakers. The first cold production smoke took the CPU fallback after the ANE service reported a missing compiler cache file. A fresh process with the same binary passed the ordinary Core ML smoke.

| Whisper qualification measure | Result |
|---|---:|
| Initial paired speedup (95% CI) | 1.527831× [1.499434–1.558219] |
| Independent timing repeat (95% CI) | 1.526936× [1.518734–1.534346] |
| Registered transcripts matched in repeat | 360 / 360 |
| Independent word errors, tuned CPU / original CPU / ANE | 439 / 439 / 433 |
| Previously correct independent CPU transcripts gaining errors | 0 |
| Neural Engine decoder intervals, CPU / ANE | 0 / 44 |

[Release audit](per-model-default-ane-release-audit.json.gz) · [CLIP, Depth Anything, MobileNetV2 and MiniLM replay](per-model-nonwhisper-current-source-replay.json.gz) · [Indra replay](per-model-indra-parallel-preprocessing-replay.json.gz) · [Indra trace](per-model-indra-parallel-preprocessing-hardware.json.gz) · [Whisper timing repeat](per-model-whisper-default-confidence-fallback-repeat-matched-cpu.json.gz) · [Whisper independent quality](per-model-whisper-default-confidence-fallback-repeat-independent-quality.json.gz) · [Whisper trace](per-model-whisper-default-confidence-fallback-repeat-hardware.json.gz) · [Worktree production smoke](per-model-whisper-default-confidence-fallback-repeat-worktree-production-smoke.json.gz)

## Fixed-suite confirmation

This earlier comparison used the CPU routing implementation at `491217f06913a71cb8ff0607a00d7989a993c478` and static ONNX Runtime `1.24.2`. The benchmark-only Core ML CPU control applied the same generic graph preparation with Core ML restricted to CPU.

| Model | ORT CPU, ms | Core ML CPU-only, ms | Requested CPU+ANE, ms | Fastest fixture-qualified CPU | Speedup | Paired 95% interval |
|---|---:|---:|---:|---|---:|---:|
| Indra | 150.618 | 102.577 | 87.104 | Core ML CPU-only | 1.178× | 1.170–1.194× |
| CLIP | 45.374 | 25.301 | 27.405 | Original ORT | 1.656× | 1.625–1.673× |
| Whisper | 112.144 | 88.302 | 85.532 | Core ML CPU-only | 1.032× | 1.025–1.044× |
| Depth Anything | 106.099 | 82.849 | 77.065 | Original ORT | 1.377× | 1.362–1.390× |
| MobileNetV2 | 7.180 | 5.124 | 3.974 | Core ML CPU-only | 1.289× | 1.276–1.339× |
| MiniLM | 4.001 | 2.039 | 1.961 | Core ML CPU-only | 1.040× | 1.014–1.055× |

| Suite comparison | Warm speedup | Paired 95% interval |
|---|---:|---:|
| Tuned original ORT CPU | 1.634× | 1.625–1.648× |
| Fastest CPU path that passed fixture quality | 1.245× | 1.239–1.252× |
| Sensitivity if faster Depth CPU-only qualifies | 1.194× | 1.190–1.202× |
| Target | ≥1.500× | — |

| Confirmation check | Outcome |
|---|---:|
| Timed cells | 396 / 396 |
| Fixtures and alternating process rounds | 22 fixtures, 6 rounds |
| Requested-path fixture agreement | 132 / 132 |
| MiniLM cross-batch and padding decisions | PASS in all compute policies |
| CLIP prepared CPU-only fixture agreement | 12 / 18 |
| Depth prepared CPU-only independent review | UNPROVEN |
| Common-round bootstrap resamples | 10,000 |

The table uses the median over process medians for each fixture, then equal fixture and model weights. Each CPU engine retained its previously tuned worker count. The requested path used the default worker count. CLIP’s faster prepared CPU-only control changed full label ordering. The original CPU and requested Depth maps matched independently reviewed maps exactly and passed the region checks. Depth’s CPU-only maps still require structural review. The confidence interval for the strongest qualifying CPU comparison remains below the target. This confirmation measures complete-request latency and fixture quality. Whole-suite physical ANE qualification is separate.

### Reserved holdout CPU controls

| Original ONNX holdout | Selected CPU workers | Graph-only warm latency | CPU A/A fixture agreement |
|---|---:|---:|---:|
| ResNet18 | 12 | 5.495 ms | 3 / 3 |
| DistilRoBERTa | 12 | 9.463 ms | 4 / 4 |

Both publisher model files and all prebuilt input tensors matched their recorded hashes. DistilRoBERTa’s retrieval decisions also agreed across the evaluated batch and padding shapes. These CPU controls were recorded before the guarded held-out evaluations below. Graph-only CPU references are separate from the complete-request performance target.

## Initial complete-request screen

| Model | Original ORT CPU, ms | Core ML CPU-only, ms | Requested CPU+ANE, ms | Fastest fixture-qualified CPU | CPU/requested |
|---|---:|---:|---:|---|---:|
| Indra | 211.53 | 133.94 | 111.56 | Core ML CPU-only | 1.201× |
| CLIP | 56.29 | 35.23 | 36.80 | Original ORT | 1.530× |
| Whisper | 135.36 | 109.76 | 105.12 | Core ML CPU-only | 1.044× |
| Depth Anything | 216.70 | 110.43 | 100.68 | Original ORT | 2.152× |
| MobileNetV2 | 8.28 | 6.21 | 4.67 | Core ML CPU-only | 1.329× |
| MiniLM | 4.97 | 2.61 | 2.40 | Core ML CPU-only | 1.090× |

| Suite check | Observed value |
|---|---:|
| Timing cells completed | 132 / 132 |
| Fixtures and balanced fresh-process rounds | 22 fixtures, 2 rounds |
| Warmups and timed requests in each process | 2, 5 |
| Equal-model warm ratio versus original ORT CPU | 1.758× |
| Equal-model warm ratio using reviewed Depth CPU | 1.347× |
| Equal-model warm ratio if the faster Depth CPU-only outputs qualify | 1.204× |
| Warm speedup target | ≥1.500×, missed in this screen |

The warm figures are geometric means of equal-weight case medians, with the two process medians averaged per case. CPU thread counts came from the prior tuning runs. The requested path used the default CPU thread count. A separate compiler job overlapped part of the comparison, so the figures are descriptive. The registered confidence-qualified final run requires additional quiet rounds.

The prepared CLIP CPU-only path changed the full label ranking on the resized scan in both rounds. Depth's requested-path and original CPU maps were bit-identical to the previously independently reviewed maps for every matching case and passed the region-order check. The prepared Depth CPU-only maps passed the region-order check and require a separate structural review. The blocked CPU comparisons remain in the table.

## CLIP and Whisper confirmation

| Model | Original ORT CPU, ms | Core ML CPU-only, ms | Requested CPU+ANE, ms | Fastest fixture-qualified CPU | CPU/requested | Paired 95% interval |
|---|---:|---:|---:|---|---:|---:|
| CLIP | 50.239 | 29.028 | 30.820 | Original ORT | 1.630× | 1.568–1.688× |
| Whisper | 119.600 | 93.804 | 87.231 | Core ML CPU-only | 1.075× | 1.031–1.130× |

| Confirmation check | Result |
|---|---:|
| Timing cells completed | 108 / 108 |
| Balanced fresh-process rounds | 6 |
| CLIP requested fixture agreement | 18 / 18 |
| CLIP CPU-only fixture agreement | 12 / 18 |
| Whisper requested and CPU-only fixture agreement | 18 / 18 each |
| Common-round bootstrap resamples | 10,000 |

Each round measured every original case with unchanged inputs. Warm figures are geometric means of process medians. Paired intervals resample complete rounds. The CLIP CPU-only failures again came from the full label ranking for the resized scan. The requested backend preserved the CLIP ranking and Whisper transcript and was competitive against each fastest fixture-qualified CPU. These results address the initial milestone. The full-suite figures above come from their own run.

## First use and cached process startup

| Requested path | Fixture | Empty plugin cache, ms | Cached fresh process, ms | Peak RSS empty / cached, MiB |
|---|---|---:|---:|---:|
| Indra | `scan` | 18,608.6 | 1,393.0 | 959.5 / 921.8 |
| CLIP | `scan` | 8,484.9 | 1,209.6 | 2,089.1 / 1,674.4 |
| Whisper | `speech-original` | 1,682.3 | 591.3 | 854.5 / 1,075.4 |
| Depth Anything | `scan` | 9,960.3 | 931.7 | 1,988.2 / 2,196.4 |
| MobileNetV2 | `scan` | 525.7 | 145.3 | 161.8 / 120.3 |
| MiniLM | `b1-s32` | 1,067.5 | 320.3 | 756.7 / 365.1 |

Startup includes model load and the initial complete request, without a warmup. Each model used a fresh directory for the empty-cache measurement. A second process reused that directory for the cached measurement. OS and Core ML compiler caches were retained.

## Matched hardware capture

| Fixture | Round | CPU-only predictions during workload | Requested CPU+ANE predictions during workload |
|---|---:|---:|---:|
| Indra `scan` | 1 | 0 | 1,028 |
| CLIP `scan-75pct` | 1 | 0 | 3,769 |
| CLIP `scan-75pct` | 2 | 212 | 3,872 |
| CLIP `scan-75pct` | 3 | 0 | 2,899 |
| Whisper `speech-original` | 1 | 0 | 624 |
| Whisper `speech-original` | 2 | 0 | 624 |

The public xctrace Neural Engine table contains system-wide predictions. Counts use an inset window between the benchmark workload's post-warmup release and output write markers. The Indra pair, two CLIP pairs, and both Whisper pairs corroborate hardware activity. Background activity makes the second CLIP CPU-only capture inconclusive. Process-exclusive attribution and per-operator device time remain unmeasured. The speed comparison uses separate uninstrumented timings. Every requested-output capture passed fixture quality. The CLIP CPU-only captures reproduced the ranking mismatch.

### Additional matched hardware captures

| Fixture | Core ML CPU-only predictions inside window | Requested CPU + ANE predictions inside window | Requested-path task quality |
|---|---:|---:|---|
| Depth Anything scan | 0 | 1,643 | PASS, exact match to independently reviewed map |
| MobileNetV2 scan | 0 | 204 | PASS |
| MiniLM batch 4, sequence 128 | 199 | 5,605 | PASS |
| MiniLM batch 1, sequence 32 | 0 | 0 | PASS |

The captures used the same native executables, original model assets, and fixture inputs as the fixed-suite timing. Counts cover the overlap of the recorded trace and the post-warmup request window. Depth and MobileNet show physical-use corroboration for the scanned image. The Depth CPU-only control still needs independent visual review for use as a quality-qualified timing baseline. The larger MiniLM case showed sustained system-wide activity, with background activity in its CPU-only control that leaves the matched comparison inconclusive. The smaller MiniLM case again showed no Neural Engine activity under either policy. See the [additional hardware evidence](hardware-extension-evidence.json.gz).

## CPU routing and provider dispatches

| Requested fixture | Profiled requests | Graph calls | Whole-graph original CPU routes | ORT CPU kernel events | Core ML provider kernel events |
|---|---:|---:|---:|---:|---:|
| Indra `scan` | 1 | 74 | 0 | 733 | 183 |
| CLIP `scan-75pct` | 12 | 60 | 0 | 120 | 120 |
| Whisper `speech-original` | 1 | 27 | 26 | 10,148 | 1 |

The Whisper decoder accounted for every whole-graph CPU route in its profile. Its encoder used the Core ML provider. The profiled requests recorded no numerical retries. Kernel-event counts show provider dispatches, including CPU work inside mixed graphs. They cannot be converted to latency fractions or ANE utilization.

### Core ML model format comparison

An isolated build selected either of the plugin's existing Core ML compilation formats through the shared graph loader. It used the original model files and the same native executable for both formats and for the ORT CPU reference. The format selection also determines which precision preparation the plugin applies. [ONNX Runtime Core ML options](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html#available-options-new-api)

| Complete request, equal-fixture warm latency | Original ORT CPU | MLProgram CPU-only | NeuralNetwork CPU-only | MLProgram CPU + ANE | NeuralNetwork CPU + ANE | NeuralNetwork CPU + ANE quality |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM | 4.584 ms | 2.212 ms | 16.544 ms | 2.403 ms | 16.281 ms | 8 / 8 PASS |
| Whisper | 143.813 ms | 108.612 ms | 297.291 ms | 99.922 ms | 228.074 ms | 6 / 6 PASS |

| Separate requested-path profile | ORT CPU events, MLProgram → NeuralNetwork | Core ML provider events, MLProgram → NeuralNetwork |
|---|---:|---:|
| MiniLM `b1-s32` | 0 → 34 | 1 → 32 |
| Whisper `speech-original` | 10,148 → 10,174 | 1 → 28 |

The alternative format increased the provider dispatch count and complete-request latency for both workloads. Instrumented runs verified the selected format through the native execution receipts. The [format evidence](coreml-format-evidence.json.gz) retains both fresh process rounds, original asset bindings, and the separate provider profiles.

## Whisper decoder experiments

| Trial | Result |
|---|---|
| Official Core ML execution provider with subgraph processing | Creating the Core ML program for the original decoder failed for both Core ML compute policies because a captured weight did not resolve in a branch. |
| Automatic flattened cached-step copy against original CPU | Original CPU 1.448 ms, flattened CPU 1.437 ms, flattened Core ML CPU-only 1.693 ms, flattened requested CPU+ANE 1.884 ms. |
| Flattened CPU graph tensor equality | Exact all-output agreement for the tested cached step. |
| Flattened requested variant fixture scope | One synthetic cached step. Complete ASR task quality remains unmeasured. |

The flattened candidate was slower. The original ONNX bytes and production decoder route were preserved.

Copying immutable weights into both branch bodies allowed the official execution provider to load the decoder's control flow. The copies were generated from ONNX scoping and initializer metadata. The probe used two synthetic decoder states and the official ONNX Runtime `1.32.0` Python package.

| Decoder path | First-token state, ms | Cached-token state, ms | Synthetic output check |
|---|---:|---:|---|
| Original ORT CPU | 4.361 | 1.240 | Reference |
| Branch-local weights, ORT CPU | 4.179 | 1.220 | Exact for every output |
| Branch-local weights, Core ML CPU-only | 9.134 | 3.901 | Finite, same top token |
| Branch-local weights, requested CPU+ANE | 9.731 | 4.460 | Finite, same top token |

| Separate requested-path profile | ORT CPU kernel events per call | Core ML provider kernel events per call |
|---|---:|---:|
| First-token state | 111 | 27 |
| Cached-token state | 75 | 22 |

The provider fragmented both states into many calls. The localized decoder stays experimental because it was slower on both states. Profiling counts describe dispatches. Full transcription quality and physical placement remain unmeasured for this probe.

## Attention value-projection precision screen

The experiment allowed the generic compiler to lower dynamic probability-weighted MatMul to FP16 while retaining FP32 Softmax and the existing output and normalization rules. Each row is the mean of two process medians from alternating order. This screen retains every timing, including quality failures.

| Fixture | Core ML policy | Current, ms | Candidate, ms | Current quality | Candidate quality |
|---|---|---:|---:|---|---|
| CLIP `scan-75pct` | CPU-only | 26.358 | 30.583 | FAIL | FAIL |
| CLIP `scan-75pct` | Requested CPU+ANE | 32.189 | 33.179 | PASS | PASS |
| Whisper `speech-original` | CPU-only | 87.119 | 104.290 | PASS | PASS |
| Whisper `speech-original` | Requested CPU+ANE | 102.305 | 104.987 | PASS | PASS |
| Depth Anything `scan` | CPU-only | 331.191 | 252.385 | UNPROVEN | FAIL, region order |
| Depth Anything `scan` | Requested CPU+ANE | 244.021 | 197.866 | UNPROVEN | UNPROVEN, review pending |

The candidate built successfully and failed the existing focused test requiring FP32 dynamic reductions. The requested backend was slightly slower for CLIP and Whisper by the observed medians. The observed Depth gain lacks an independent structural review. The experiment remained isolated.

## Quantized projection feasibility

The synthetic screen used the same public FP32 input and output types throughout. Requested mode used CPU and Neural Engine compute units. Each timing is the median of two fresh-process medians. The isolated cross-precision results measure a format trade-off for one projection. Complete-task quality and speed require separate validation. See [Apple’s quantization performance guide](https://apple.github.io/coremltools/docs-guides/source/opt-quantization-perf.html).

| Format | ORT Core ML, 32 rows, requested ms | Direct Core ML, 32 rows, requested ms | Direct Core ML, 512 rows, requested ms | Larger direct projection relative RMS error |
|---|---:|---:|---:|---:|
| FP32 | 0.145 | 0.130 | 1.502 | 0.000% |
| FP16 | 0.177 | 0.074 | 0.392 | 0.038% |
| INT8 weights, FP16 activations | 5.125 | 0.076 | 0.396 | 0.767% |
| INT8 weights and activations | 1.382 | 0.076 | 0.351 | 1.278% |

The official ORT Core ML provider ran quantization or dequantization on CPU in both quantized variants. Its exported Core ML programs contained the projection without the compression operators. Direct MLProgram conversion preserved those operators. The direct compute plans preferred CPU for the small projection and preferred ANE for the larger FP16 and compressed projections. The larger INT8 weight-and-activation format was faster than direct FP16 in both process orders.

| Larger direct INT8 projection hardware control | Predictions inside the workload window |
|---|---:|
| Core ML CPU-only | 0 |
| Core ML CPU and Neural Engine | 1,768 |

The matched xctrace windows corroborate physical ANE activity for the compressed program. The counts are system-wide. Per-operator device time and executed arithmetic precision remain unmeasured.

| Larger direct projection, scale comparison | CPU-only, ms | CPU + ANE, ms |
|---|---:|---:|
| FP16 | 0.831 | 0.393 |
| INT8 with a fixed activation scale | 0.909 | 0.373 |
| INT8 with per-request FP16 maximum and output rescaling | 1.066 | 0.537 |
| INT8 with per-request FP32 maximum and output rescaling | 1.029 | 0.561 |

The scale comparison reused the same synthetic input and weights. Deriving the scale on each request preserved the numerical screen and cost more than the fixed-scale gain. The FP16 scale reduction appeared on ANE in the compute plan, and the FP32 scale reduction appeared on CPU. The experiment leaves automatic scale selection and full-model qualification open.

A separate public Core AI capability check verified that choosing Neural Engine as the preferred device still allows GPU fallback on this host. Core ML’s CPU-and-Neural-Engine policy provided the GPU-free setting for these tests.

## Compression of generated Core ML partitions

This screen used private cache copies and the same plugin binary, original ONNX assets, complete tasks, and CPU + ANE policy as the fixed-suite run. Core ML Tools rebuilt the generated MLPrograms with symmetric INT8 compression. The weight-only variant used a size threshold for constant tensors. The weight-and-activation variant calibrated on the MobileNet math image and measured the scan inputs. Whisper activation calibration failed before compilation, so its activation-quantized variant has no timing.

| Variant | Model and fixture | Existing path, ms | Compressed, ms | Paired speedup | Candidate quality |
|---|---|---:|---:|---:|---|
| INT8 weights | CLIP math | 25.270 | 44.655 | 0.588× | 4 / 4 |
| INT8 weights | CLIP scan | 38.864 | 63.936 | 0.648× | 0 / 4 |
| INT8 weights | CLIP resized scan | 39.951 | 75.390 | 0.519× | 0 / 4 |
| INT8 weights | MobileNetV2 math | 1.422 | 1.591 | 0.925× | 0 / 4 |
| INT8 weights | MobileNetV2 scan | 9.586 | 9.386 | 1.060× | 0 / 4 |
| INT8 weights | MobileNetV2 resized scan | 7.873 | 7.276 | 1.035× | 0 / 4 |
| INT8 weights | Whisper short clip | 88.950 | 92.201 | 0.928× | 4 / 4 |
| INT8 weights | Whisper doubled clip | 117.950 | 126.500 | 1.105× | 4 / 4 |
| INT8 weights | Whisper original | 167.664 | 170.474 | 0.878× | 4 / 4 |
| INT8 weights and activations | MobileNetV2 scan | 12.190 | 12.128 | 0.972× | 0 / 4 |
| INT8 weights and activations | MobileNetV2 resized scan | 11.834 | 13.923 | 0.866× | 0 / 4 |
| INT8 weights and activations | Whisper | — | — | — | Missing activation range at calibration (`KeyError: 'rmin'`) |

Warm latency is the median of process medians. Speedup is the geometric mean of same-round baseline-to-candidate ratios, so it can differ from the ratio of the displayed medians. Host activity varied across rounds. CLIP and MobileNet changed class rankings. Weight-only Whisper preserved the transcripts and had no consistent latency gain. The screen used the registered fixture checks and excluded instrumentation from latency. It combines Core ML Tools' program re-export with compression, so the timing does not isolate the effect of quantization alone.

Moving the initial cache copies changed ONNX Runtime's lookup keys and regenerated uncompressed programs. In the corrected run, the benchmark populated each private cache before the compressed programs were installed. A separate load check for each partition verified the exact compiled path, and the compiled hashes matched after timing. The [compression evidence bundle](partition-compression-evidence.json.gz) retains the successful path checks, file hashes, timing samples and quality outcomes.

### Unquantized re-export control

The control ran the same Core ML Tools re-export pipeline with quantization disabled. Its cache path checks confirmed the benchmark loaded the replacement programs. Each latency ratio is the geometric mean across fixtures and paired process rounds.

| Model | Explicit casts in replaced programs, before → after | Warm speedup over existing path | Candidate quality |
|---|---:|---:|---:|
| CLIP | 1,223 → 170 | 1.019× | 12 / 12 |
| MobileNetV2 | 98 → 1 | 0.963× | 12 / 12 |
| Whisper | 225 → 29 | 0.986× | 12 / 12 |

The re-export reduced the number of serialized casts and preserved all measured task decisions. The warm timings varied across rounds and showed no consistent speed gain. This control did not reproduce the large CLIP slowdown from the weight-compressed programs. The [compression evidence bundle](partition-compression-evidence.json.gz) includes the unquantized samples, program operation counts, cache checks, and fixture results.

## Extended ONNX Runtime graph optimizations

The candidate raised mixed Core ML sessions from basic to extended graph optimization on the same static ONNX Runtime build. It loaded the original ONNX assets. These are exploratory results from a host with concurrent local compilation and variable timings. The ratios are geometric means of same-round process-median ratios.

| Complete-task pilot | Basic, ms | Extended, ms | Paired speedup | Extended quality |
|---|---:|---:|---:|---:|
| Indra scan | 370.526 | 496.882 | 0.680× | 4 / 4 |
| CLIP resized scan | 29.214 | 31.275 | 0.951× | 4 / 4 |
| Whisper original | 127.379 | 111.797 | 1.113× | 4 / 4 |
| Depth Anything scan | 288.511 | 297.043 | 1.016× | 4 / 4, exact match to independently reviewed map |

| Whisper repeat | Extended CPU + ANE vs basic CPU + ANE | Extended CPU + ANE vs basic Core ML CPU-only | Quality across all arms |
|---|---:|---:|---:|
| Short clip | 0.881× | 0.904× | 16 / 16 |
| Doubled clip | 0.754× | 0.965× | 16 / 16 |
| Original clip | 1.106× | 0.966× | 16 / 16 |

The Whisper original clip improved against the basic CPU + ANE path in both exploratory runs. The repeat showed no speedup over the basic CPU-only control on any registered Whisper input. The result does not qualify extended optimization for the default backend. The [optimization evidence](extended-ort-evidence.json.gz) retains the native samples, process order, asset hashes, and binary identities.

The monitored repeat started after local compiler activity subsided. Compiler jobs resumed during the run, and comparisons varied by input and round. Compiler overlap indicates that a host snapshot immediately before or after the cell showed compiler processes using at least a full CPU core. Both repeats remain exploratory.

| Whisper monitored repeat | Extended CPU + ANE vs basic CPU + ANE | Extended CPU + ANE vs basic Core ML CPU-only | Cells with compiler overlap | Quality across all arms |
|---|---:|---:|---:|---:|
| Short clip | 1.220× | 1.117× | 1 / 16 | 16 / 16 |
| Doubled clip | 1.126× | 0.930× | 0 / 16 | 16 / 16 |
| Original clip | 0.941× | 1.179× | 4 / 16 | 16 / 16 |

## Attention layout and query tiling

This operator screen compared equivalent scaled-dot-product attention programs with a common public tensor contract. The compiler used FP16 internally and reported numerical error against a NumPy FP32 reference. The CPU-only and CPU + ANE variants loaded the same compiled artifact for each layout. The requested-mode timings include the same Python prediction boundary. Apple describes per-head layouts for its Core AI authoring path. [Apple Neural Engine authoring notes](https://github.com/apple/coreai-models/blob/main/skills/skills/model-authoring/references/neural_engine_rules.md)

| Attention test | Batched matmul, requested ms | Per-head split, requested ms | Per-head key-major, requested ms | Single fused op, requested ms | Preferred placement of batched matmul |
|---|---:|---:|---:|---:|---|
| Small, query 32 / key 32 | 0.078 | 0.086 | 0.078 | 0.109 | CPU |
| Masked, query 32 / key 128 | 0.072 | 0.068 | 0.075 | 0.133 | CPU |
| Long, query 1,500 / key 1,500 | 4.341 | 5.394 | 6.119 | 4.338 | Neural Engine |

The Core ML Tools conversion did not compile the direct authoring-note einsum equations. The explicit key-major matmul program compiled and passed the numerical screen. Per-head splitting increased long-attention latency in this comparison. Compute-plan preferences describe placement intent. This run collected no physical trace.

| Query-tiling test | Batched matmul, requested ms | Matmul tiled at 256, requested ms | Fused op tiled at 256, requested ms | Relative RMS error for tiled fused op, CPU-only |
|---|---:|---:|---:|---:|
| Long, query 1,500 / key 1,500 | 5.828 | 5.773 | 6.123 | 51.21% |
| Large, query 1,370 / key 1,370 | 3.197 | 3.698 | 3.615 | 52.23% |
| Masked, query 512 / key 768 | 1.115 | 1.476 | 1.314 | 56.31% |

Explicit matmul tiling passed the numerical screen and had no consistent speed advantage. Multiple fused attention calls joined in one program gave repeatably incorrect CPU-only outputs. The individual rectangular fused controls passed with and without an explicit mask. The matching tile position still gave the closest reference output in the failing programs, so tile ordering alone does not account for the discrepancy. The synthetic screen threshold was relative RMS error at most 1%. Concurrent compiler activity affected parts of the timing. The [attention evidence](attention-layout-evidence.json.gz) retains all tile sizes, both compute policies, conversion failures, samples, operation plans, and numerical results.

### Long unmasked attention on original models

A model-independent pass was screened on the generated Core ML programs for the original Whisper and Depth ONNX assets. It matched a long unmasked score matmul, last-axis softmax, and a probability-weighted matmul. We tested moving softmax alone to FP16 and moving both softmax and the value projection to FP16 while preserving the public FP32 boundary. Each timed arm used a private cache and the original plugin binary. Cache load checks verified the exact replacements.

| Long-attention fixture | FP16 softmax only vs existing CPU + ANE | FP16 softmax and value projection vs existing CPU + ANE | Candidate quality |
|---|---:|---:|---|
| Whisper short clip | 0.919× | 1.083× | PASS |
| Whisper doubled clip | 0.860× | 1.162× | PASS |
| Whisper original clip | 0.998× | 1.061× | PASS |
| Depth scan | 1.038× | 1.581× | UNPROVEN |
| Depth resized scan | 0.872× | 1.542× | UNPROVEN |

The combined rewrite was repeated with the fastest previously quality-qualified CPU control for each model. The order was balanced across fresh processes. The benchmark used the original ONNX assets and input fixtures from the fixed-suite run. Both Depth scan outputs passed the region-order checks and differed from the independently reviewed maps, so their task quality still requires an independent review. The small Depth math fixture exercised the unchanged graph.

| Confirmed fixture | Qualified CPU, ms | Existing CPU + ANE, ms | Candidate CPU + ANE, ms | Paired speedup vs existing CPU + ANE (95% CI) | Candidate quality |
|---|---:|---:|---:|---:|---|
| Whisper short clip | 69.12 | 78.80 | 68.59 | 1.148× (1.113–1.180×) | PASS |
| Whisper doubled clip | 120.56 | 119.11 | 106.88 | 1.087× (1.008–1.166×) | PASS |
| Whisper original clip | 88.37 | 97.68 | 74.41 | 1.247× (1.122–1.389×) | PASS |
| Depth math | 26.23 | 18.83 | 18.46 | 1.003× (0.981–1.030×) | PASS |
| Depth scan | 650.48 | 222.74 | 149.86 | 1.366× (1.218–1.493×) | UNPROVEN |
| Depth resized scan | 624.64 | 214.59 | 158.13 | 1.292× (1.167–1.389×) | UNPROVEN |


| Cached program | CPU-preferred matmuls, before → after | ANE-preferred matmuls, before → after | ANE-preferred softmax operations, before → after |
|---|---:|---:|---:|
| Whisper encoder | 4 → 0 | 28 → 32 | 0 → 0 |
| Large Depth partition | 12 → 0 | 84 → 96 | 0 → 12 |

Compute plans show changes in placement preference for the patched programs. Physical hardware traces for these exact variants are pending. The candidate is an isolated compiler experiment. The [attention evidence](attention-layout-evidence.json.gz) includes both exploratory arms, all paired confirmation samples, numerical checks, artifact bindings and compute plans.

### ONNX compiler cross-check and independent depth labels

The same long-attention rewrite was applied to an isolated prepared ONNX cache. ONNX Runtime then generated its Core ML programs through the regular plugin entry point. The publisher ONNX files were used unchanged. Both large scan maps matched the earlier patched-Core ML outputs exactly.

| Depth fixture | Existing requested path, ms | ONNX-compiled rewrite, ms | Paired speedup |
|---|---:|---:|---:|
| Scan | 163.01 | 125.78 | 1.324× |
| Resized scan | 155.93 | 116.81 | 1.328× |


The preregistered labeled check uses a stratified DA-2K sample with aspect-preserving letterboxing. Both points in each annotation were transformed with the same coordinate mapping. This is a fixed-shape sample of the publisher data. [DA-2K dataset](https://huggingface.co/datasets/depth-anything/DA-2K/tree/528f83c26f02a6a7a11c5a036dfc9ee19907ebd9)

| DA-2K sample outcome | Result |
|---|---:|
| Images / annotated pairs | 64 / 125 |
| Original ONNX Runtime CPU correct | 116 / 125 |
| Existing requested CPU + ANE correct | 115 / 125 |
| Rewritten requested CPU + ANE correct | 115 / 125 |
| Decisions changed from existing requested CPU + ANE to rewrite | 0 / 125 |
| Preregistered comparison against original CPU | FAIL |

The existing requested path was scored after the preregistered CPU comparison exposed a disagreement. It independently made the same choice on that pair and agreed with the rewrite on every label decision. The CPU comparison gate remains failed. Runtime shape probing separately found that ONNX Runtime's basic optimization resolved the prepared attention extent before choosing Core ML, while disabling optimization left unknown axes. The [attention evidence](attention-layout-evidence.json.gz) retains the score bindings and both shape probes.

### Native shape-gated prototype

The isolated Rust build runs the rewrite from the normal ONNX plugin entry point. It checks for the unmasked attention pattern, resolves exact tensor dimensions with ONNX Runtime's metadata session, and writes a separate compiled-cache identity for an eligible shape. The original graph supplies fallback. The normal configuration remains a single `device: ane` setting. The [attention evidence bundle](attention-layout-evidence.json.gz) contains the source patch and native records.

| Native check | Precision decision | Output or verification |
|---|---|---|
| Whisper original clip | Long-attention rewrite | Exact match to the measured prototype and existing transcript |
| Depth scan | Long-attention rewrite | Exact match to the measured prototype. Fixed-fixture structural review pending |
| Depth math image | Standard precision | Exact match to the independently reviewed map |
| CLIP resized scan | Standard precision | Exact match to the fixed-suite baseline |
| MobileNetV2 scan | Standard precision | Exact match to the fixed-suite baseline |
| MiniLM short singleton | Standard precision | Exact match to the fixed-suite baseline |
| Rust execution tests | — | 66 passed, 2 ignored |
| Release Clippy | — | PASS |

The native smoke run establishes that the long-attention precision path is reachable with original ONNX assets. Matched hardware capture corroborated physical ANE execution for the native Whisper path.

| Native Whisper original clip | Neural Engine predictions in the request window | Task quality |
|---|---:|---|
| CPU-only control | 0 | PASS |
| Requested CPU + ANE | 364 | PASS |

The physical trace is system-wide and its counts are confined to the paired benchmark request windows. A full strongest-CPU suite comparison, remaining hardware coverage, and fresh held-out validation are pending.

| Native fixed-suite pilot | Candidate speedup vs existing CPU + ANE | Candidate fixture checks |
|---|---:|---|
| CLIP | 0.995× | 6 / 6 PASS |
| Depth | 1.244× | 2 / 6 PASS; 4 UNPROVEN |
| Indra | 1.015× | 12 / 12 PASS |
| MiniLM | 1.020× | 8 / 8 PASS |
| MobileNetV2 | 1.064× | 6 / 6 PASS |
| Whisper | 1.099× | 6 / 6 PASS |
| Equal-model aggregate | 1.070× | — |

The balanced pilot compares the native rewrite against the preceding requested path, using all registered fixed-suite inputs. The host showed compiler activity during part of the run. This pilot does not replace the strongest-CPU suite result. Its paired samples and bindings are in the [attention evidence](attention-layout-evidence.json.gz).

### Preserving more FP32 computation near the depth output

This diagnostic extended the existing public-output precision rule through additional linear projections and the arithmetic between them. It used graph structure and operator semantics to select the retained computations. It ran through the native plugin with the original ONNX weights and the previously registered disparity coordinates.

| Depth diagnostic configuration | Correct label decisions | Previously CPU-correct decisions lost | Maximum map value across the sample |
|---|---:|---:|---:|
| Original ORT CPU | 8 / 10 | 0 | — |
| Existing requested path | 7 / 10 | 1 | 10.25 |
| Long-attention rewrite | 7 / 10 | 1 | 10.24 |
| Rewrite plus one more FP32 projection on each output path | 7 / 10 | 1 | 10.24 |
| Rewrite plus two more | 7 / 10 | 1 | 10.24 |
| Rewrite plus four more | 5 / 10 | 5 | 13,725,446,144 |
| Rewrite plus eight more | 7 / 10 | 1 | 10.22 |

The wider output precision rule failed to recover the disputed decision. The four-projection variant produced finite values on every image, including maps with severe numerical corruption. A matched replay used the same plugin executable, the same input image, and the same derived graph under both Core ML compute policies. A separate ORT CPU run loaded the derived graph directly. The plain ORT CPU reference matched the native original graph map exactly.

| Replay of the first diagnostic image | Maximum depth value | Map RMS error vs original ORT CPU |
|---|---:|---:|
| Original graph, ORT CPU | 10.29 | 0 |
| Derived graph, ORT CPU | 10.29 | 0.000972 |
| Derived graph, plugin Core ML CPU-only | 10.23 | 0.053975 |
| Derived graph, plugin CPU + ANE | 125,381,264 | 3,456,942 |

The requested policy reproduced the earlier corrupted map byte for byte. A standalone Swift replay then fed the captured partition inputs directly into the same compiled Core ML artifact under both policies. Both standalone outputs matched their corresponding native plugin outputs byte for byte. This reproduces the corruption inside the compiled Core ML model, outside the ONNX Runtime inference call. The failing operator and physical placement remain unverified. The [precision guard evidence](depth-precision-guard-evidence.json.gz) retains per-image timing samples, output errors, label checks, derived graph identities, and replay source.

### Combined normalization and output precision guard

The next prototype retained the computation feeding layer normalization in FP32 and kept two additional FP32 projections on each output path. The shared graph pass used operator semantics to select the retained computations. The original model and the long-attention rewrite were used on the registered Depth inputs. The combined guard restored the labeled decision that the earlier requested paths lost.

| Labeled depth sample | Images | Original ORT CPU correct | Guarded CPU + ANE correct | Previously CPU-correct decisions lost |
|---|---:|---:|---:|---:|
| Registered DA-2K sample | 64 | 116 / 125 | 116 / 125 | 0 |
| Disjoint DA-2K sample registered before held-out inference | 32 | 57 / 60 | 57 / 60 | 0 |

Both samples used the same letterbox and coordinate transform. The disjoint sample excluded every image in the registered sample and was scored with the frozen candidate. The corpus runner reused one Depth session and reproduced the fresh-process maps for the shared diagnostic inputs exactly. [Labeled quality records and source](depth-precision-guard-evidence.json.gz)

| Complete fixed Depth request | Original ORT CPU | Existing CPU + ANE | Guarded CPU + ANE | Guarded speedup vs existing | Unambiguous region comparisons preserved per round |
|---|---:|---:|---:|---:|---:|
| Math | 52.951 ms | 38.635 ms | 44.572 ms | 0.867× | 109 / 109 |
| Scan | 1,285.574 ms | 661.951 ms | 363.805 ms | 1.820× | 116 / 116 |
| Resized scan | 1,396.512 ms | 658.401 ms | 418.248 ms | 1.574× | 115 / 115 |
| Equal-fixture geometric mean | 456.392 ms | 256.311 ms | 189.287 ms | 1.354× | — |

The fresh CPU outputs exactly matched the bound CPU references. The guarded maps passed the region tests. The fixture scorer leaves the independent visual verdict open, and the separate labeled check passed on both samples. Timings are exploratory medians from balanced fresh processes. The prototype applied the precision guard even to the small math shape, where the long-attention rewrite was inactive and latency rose. [Complete timing records](depth-precision-guard-evidence.json.gz)

| Matched guarded scan capture | Neural Engine predictions inside the request window | Predictions outside the window |
|---|---:|---:|
| Core ML CPU-only | 0 | 0 |
| Requested CPU + ANE | 763 | 2 |

The requested capture returned the exact map from the uninstrumented scan. The matched system-wide trace corroborates physical ANE activity during the guarded request. [Hardware capture records](depth-precision-guard-evidence.json.gz)

### Selecting the precision guard by input shape

The draft runtime checks which long attention sites qualify under the actual input dimensions. It rebuilds the guarded graph from the original ONNX snapshot when the guarded graph qualifies at the same sites. The result is cached per shape, alongside the existing session cache. The scan's derived ONNX was identical to the labeled prototype after excluding the cache key.

| Native route check | Fixtures | Guarded Core ML compilation | Exact agreement with the bound reference |
|---|---:|---:|---:|
| Large Depth scans | 2 | 2 / 2 | 2 / 2 against the tested guarded prototype |
| Small Depth math image | 1 | 0 / 1 | 1 / 1 against the reviewed existing map |
| Whisper original speech | 1 | 1 / 1 | 1 / 1 against the existing output |
| CLIP resized scan and MiniLM shape checks | 3 | 0 / 3 | 3 / 3 against the existing outputs |

Each run had a fresh cache directory. The compiled artifact paths identified the selected route for the complete native request. The [route evidence](guarded-attention-route-evidence.json.gz) includes the source patch, derived graph hashes, execution settings, and the reference bindings.

| Fixed-suite pilot | Guarded speedup vs existing CPU + ANE | Guarded speedup vs prior quality-qualified CPU |
|---|---:|---:|
| Indra | 0.969× | 1.130× |
| CLIP | 0.939× | 2.486× |
| Whisper | 1.046× | 1.334× |
| Depth Anything | 1.363× | 2.615× |
| MobileNetV2 | 1.063× | 1.419× |
| MiniLM | 0.892× | 1.103× |
| Equal-model aggregate | 1.035× | 1.576× |

The pilot used two balanced fresh-process rounds. Before-and-after outputs matched exactly for every fixture except the large Depth maps. Those maps preserved the fixed region comparisons and matched the guarded maps bound to the independent labeled results. The fixed CPU reference maps matched the earlier reviewed outputs. The pilot uses each model's previously qualified CPU path and leaves the confidence-qualified suite comparison open. [Timing and quality evidence](guarded-attention-route-evidence.json.gz)

| Reserved original ONNX graph | Graph-only CPU | Graph-only requested CPU + ANE | Requested task decisions |
|---|---:|---:|---:|
| DistilRoBERTa | 38.827 ms | 11.146 ms | 4 / 4 PASS |
| ResNet18 | 14.856 ms | 1.199 ms | 3 / 3 PASS |

The reserved inputs and CPU references were bound before the candidate ran. DistilRoBERTa also agreed across batch sizes and padding lengths. These are graph-level checks from the frozen implementation. [Held-out evidence](guarded-attention-route-evidence.json.gz)

| Follow-up CPU control | Prior qualified CPU | Fastest measured guarded CPU-only | Guarded CPU-only fixture check |
|---|---:|---:|---|
| Whisper | 342.747 ms | 275.935 ms | PASS at four workers |
| Depth | 485.073 ms | 290.251 ms | FAIL, fixed scan region ordering |

The follow-up used equal fixture weights and freshly measured CPU requests. The faster quality-passing Whisper result supersedes the prior Whisper control for further qualification. [CPU control evidence](guarded-attention-route-evidence.json.gz)

| Labeled check of the earlier Depth Core ML CPU-only path | Original ORT CPU correct | Core ML CPU-only correct | CPU-correct decisions lost |
|---|---:|---:|---:|
| Registered sample | 116 / 125 | 115 / 125 | 1 |
| Disjoint sample | 57 / 60 | 57 / 60 | 0 |

The resident runner reproduced all fixed maps of the earlier tuned CPU-only control exactly. That control reversed the previously disputed labeled pair on the registered sample. Original ORT CPU remains the quality-qualified Depth denominator. [Labeled CPU control evidence](guarded-attention-route-evidence.json.gz)

| Matched follow-up | Qualified CPU control | Guarded CPU + ANE speedup |
|---|---|---:|
| Depth | Original ORT CPU | 2.805× |
| Whisper | Guarded Core ML CPU-only, four workers | 1.200× |

Both workloads were timed in fresh paired processes with the selected CPU control. Depth reproduced the earlier qualified maps, and Whisper preserved the registered transcripts. A subsequent worker sweep selected the two-worker Whisper CPU control for the six-round confirmation run. [Matched follow-up evidence](guarded-attention-route-evidence.json.gz)

### Guarded implementation confirmation on the static runtime

| Complete request | Selected CPU, ms | Guarded CPU + ANE, ms | Warm speedup, paired 95% interval | Latency gate |
|---|---:|---:|---:|---|
| Indra | 309.81 | 275.65 | 1.1239× [1.0215×, 1.1861×] | PASS |
| CLIP | 193.21 | 67.01 | 2.8834× [2.3117×, 3.4189×] | PASS |
| Whisper | 264.99 | 242.55 | 1.0925× [1.0422×, 1.1146×] | PASS |
| Depth Anything | 472.42 | 176.33 | 2.6792× [2.2391×, 3.1433×] | PASS |
| MobileNetV2 | 14.40 | 10.48 | 1.3742× [1.3332×, 1.4463×] | PASS |
| MiniLM | 8.08 | 6.74 | 1.1991× [1.1008×, 1.3350×] | PASS |
| **Equal-model geometric mean** | — | — | **1.5812× [1.5008×, 1.6337×]** | **PASS against 1.5000×** |

The selected CPU arm used original ORT CPU for CLIP and Depth, and Core ML CPU-only for Indra, Whisper, MobileNetV2, and MiniLM. The guarded arm used the plugin default worker count. The evidence includes per-fixture latency, pooled tail latency, serial throughput, cached process startup, peak RSS, exact commands, and the output checks. Depth outputs matched anchors from the independent structural review or labeled evaluation and passed the region comparisons. MiniLM preserved retrieval decisions across the registered shapes. [Confirmation evidence](guarded-six-round-evidence.json.gz)

| Confirmation detail | Result |
|---|---:|
| Static ONNX Runtime version | 1.24.2 |
| Fresh process rounds / registered fixtures | 6 / 22 |
| Successful process cells | 264 / 264 |
| Task quality, guarded / selected CPU | 132 / 132 for each arm |
| Suite speedup after excluding the third request as well | 1.5852× [1.5118×, 1.6333×] |
| Cells with compiler activity at or above one logical core at either sampled endpoint | 0 / 264 |
| Partial host samples | 27 |
| Sampled CPU use outside the timing driver’s direct benchmark children, median / range | 284.1% / 186.7–667.7% |
| Sampled memory counters, pageouts / swapins / swapouts | 0 / 708 / 0 pages |

The driver recorded three warmup requests with the same timers and task work as the measured requests. The primary table uses requests three through seven to reproduce the protocol’s two excluded warmups. The original recorded window uses requests four through eight. The paired interval clears the suite gate narrowly, and the sampled host was busy. The result establishes the warm timing and fixture quality gates for the selected static-runtime controls. [Timing and host audit](guarded-six-round-evidence.json.gz)

### Guarded worker sweep

| Model | Default workers | Selected workers | Default, ms | Selected, ms |
|---|---:|---:|---:|---:|
| Indra | 4 | 8 | 268.79 | 255.29 |
| CLIP | 4 | 1 | 54.23 | 49.38 |
| Whisper | 4 | 18 | 229.27 | 224.91 |
| Depth Anything | 4 | 1 | 178.51 | 164.87 |
| MobileNetV2 | 4 | 1 | 10.26 | 9.78 |
| MiniLM | 4 | 12 | 4.22 | 4.16 |

| Screen detail | Result |
|---|---:|
| Worker counts tested | 1, 2, 4, 8, 12, 18 |
| Timed cells passing task quality | 132 / 132 |
| Excluded warmups / measured requests per fresh process | 2 / 3 |
| Cells with compiler activity at or above one logical core at a sampled endpoint | 0 / 132 |

Each row uses the geometric mean of the registered fixture medians. The sweep selects worker counts for the benchmark. [Worker samples, task checks and output bindings](guarded-worker-screen-evidence.json.gz)

### Default and tuned ANE timing confirmation

| Complete request | Qualified CPU, ms | Default ANE, ms | Default speedup and paired 95% interval | Tuned ANE, ms | Tuned speedup and paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Indra | 297.90 | 255.36 | 1.167× [1.102–1.185] | 257.59 | 1.156× [1.105–1.190] |
| CLIP | 174.72 | 54.17 | 3.225× [2.719–4.016] | 54.88 | 3.184× [2.567–4.103] |
| Whisper | 269.61 | 245.31 | 1.099× [1.034–1.138] | 237.71 | 1.134× [1.086–1.209] |
| Depth Anything | 464.87 | 183.86 | 2.528× [2.181–3.190] | 162.59 | 2.859× [2.425–3.048] |
| MobileNetV2 | 13.64 | 10.22 | 1.335× [1.301–1.391] | 10.25 | 1.330× [1.267–1.376] |
| MiniLM | 7.46 | 5.98 | 1.248× [0.987–1.369] | 6.14 | 1.215× [0.978–1.353] |
| **Equal-model geometric mean** | — | — | **1.610× [1.547–1.665]** | — | **1.638× [1.530–1.693]** |

| Timing and quality gate | Result |
|---|---:|
| Suite speedup target | ≥1.500×, PASS for default and tuned |
| Models within the regression limit | 6 / 6 for default and tuned |
| Registered fixtures / fresh-process rounds | 22 / 6 |
| Excluded warmups / measured complete requests per process | 2 / 5 |
| Process cells passing task quality | 396 / 396 |
| Task-quality outcomes per arm | 132 / 132 for CPU, default ANE, and tuned ANE |
| Cells with compiler CPU at or above one logical core at a sampled endpoint | 0 / 396 |
| Host samples | 42 |
| CPU use outside direct benchmark children, median and range | 212.9% and 170.8–505.4% |
| Host pageouts / swapins / swapouts over the sampled interval | 0 / 387 / 0 pages |

The default column uses the ordinary `device: ane` path. The tuned column uses the worker settings selected by the sweep. The matched CPU controls used the static ONNX Runtime with original ORT CPU for CLIP and Depth, and Core ML CPU-only for Indra, Whisper, MobileNetV2, and MiniLM. Each fixture used all process rounds and each process order appeared equally often. The archive retains case medians, tail latency, serial throughput, cached process startup, RSS, exact commands, and audited quality checks. [Final timing and quality evidence](guarded-final-timing-evidence.json.gz) · [Hardware coverage by fixture](#default-ane-hardware-coverage-by-fixture)

### Guarded startup and shape specialization

| Default requested path | Empty plugin cache, ms | Cached fresh process, ms | Peak RSS empty / cached, MiB |
|---|---:|---:|---:|
| Indra `scan` | 33,579.5 | 3,187.9 | 958.5 / 924.7 |
| CLIP `scan` | 18,794.6 | 2,424.2 | 2,147.0 / 1,682.0 |
| Whisper `speech-original` | 8,125.0 | 2,462.9 | 966.7 / 901.6 |
| Depth Anything `scan` | 20,739.0 | 4,935.3 | 1,670.5 / 1,437.4 |
| MobileNetV2 `scan` | 853.5 | 291.8 | 161.8 / 120.9 |
| MiniLM `b1-s32` | 1,546.1 | 470.1 | 760.7 / 370.6 |

| Populated cache with a new input shape | First new shape, ms | Fresh process reusing shape, ms | Peak RSS new / reused, MiB |
|---|---:|---:|---:|
| Depth Anything `math` → `scan` | 20,276.2 | 4,854.0 | 1,671.3 / 1,443.4 |
| MiniLM `b1-s32` → `b4-s128` | 3,368.2 | 494.0 | 499.4 / 432.0 |

Startup includes model load and the first complete request without warmup. Each cell is a single fresh process. The empty-cache processes used separate plugin cache directories, with OS and global Core ML caches retained. Both new shapes produced a new compiled artifact in their seeded plugin cache. All requests reproduced the corresponding uninstrumented confirmation outputs exactly. [Startup, memory, and cache evidence](guarded-startup-evidence.json.gz)

### Observed graph contracts

| Original bundle | ONNX opset | Input dtypes and ranks | Output dtypes and ranks | Declared axes | Additional coverage |
|---|---|---|---|---|---|
| Indra | 17 | FP32 ranks 3–4 / INT64 rank 1 / bool rank 2 | FP32 ranks 2–4 / INT64 ranks 1–3 | Fixed and symbolic | Multi-graph OCR bundle |
| CLIP | 11, 14 | FP32 rank 4 / INT64 rank 2 | FP32 rank 2 | Fixed and symbolic | Separate text and vision graphs |
| Whisper | 14 | FP32 ranks 3–4 / INT64 rank 2 / bool rank 1 | FP32 ranks 3–4 | Fixed and symbolic | Merged decoder with `If` and cache outputs |
| Depth Anything | 21 / `com.microsoft` 1 | FP32 rank 4 | FP32 rank 3 | Fixed and symbolic | External ONNX tensor file |
| MobileNetV2 | 12 | FP32 rank 4 | FP32 rank 2 | Fixed and symbolic | Complete classification request |
| MiniLM | 11 | INT64 rank 2 | FP32 rank 3 | Fixed and symbolic | Batch and padding cases |
| ResNet18 | 16 | FP32 rank 4 | FP32 rank 2 | Fixed | Held-out graph API |
| DistilRoBERTa | 11 | INT64 rank 2 | FP32 rank 3 | Fixed and symbolic | Held-out graph API |

The inventory lists every graph in each bound bundle, including graphs that a fixture may leave idle. It retains each declared input and output name, dimension, dtype, initializer count, original file hash, external tensor hash, and operator list. The registered fixtures supply concrete tensors at their declared names. Hardware placement is established separately for the partitions that execute. [Original graph inventory and reader source](observed-graph-contracts.json.gz)

| Contract or failure mode | Shared backend behavior and evidence |
|---|---|
| Named symbolic dimensions | Positive, consistent values can select a shape-specific cache entry. Depth and MiniLM measured new artifacts and reuse after the shape changed. |
| Anonymous dimensions or inputs that cannot specialize | The specialization selector keeps the dynamic session. These bundle declarations have fixed or named axes, so the full task suite leaves anonymous axes unmeasured. |
| External weights | Preparation checks data locations and byte ranges, and includes external bytes in the cache identity. The integration tests exercised a publisher-independent model with external weights and verified cache invalidation despite a reused cache key. |
| Nested control flow and unverified operator semantics | The replay check routes the original graph to CPU when deterministic replay cannot be established. Whisper includes a nested decoder. Provider and routing receipts determine the work executed on each device. |
| Integer-only graph and nonfinite candidate output | The integer-only fixture executed original CPU. A nonfinite candidate output marks that shape for CPU in the resident graph and triggers original-CPU replay. The receipt records whether replay recovered a finite result. |
| External path traversal or out-of-range data | Preparation rejects traversal, absolute paths, symbolic links that escape the model directory, and invalid tensor byte ranges. The execution tests cover these cases. |

The replay gate requires one registered standard opset within its supported range, known deterministic operators, and checkable public outputs. It also recognizes specific versioned Microsoft attention and normalization operators. Those conditions describe eligibility for preparation and original-CPU recovery. The observed suite above establishes coverage only for its actual graph contracts. [Execution and integration test records](guarded-attention-route-evidence.json.gz)

### Guarded Depth hardware and fallback evidence

| Depth Anything `scan` on the frozen confirmation binary | Core ML CPU-only capture | Original ORT CPU diagnostic | Requested CPU + ANE |
|---|---:|---:|---:|
| System-wide Neural Engine predictions wholly inside the request window | 0 | — | 477 |
| Predictions outside that window in the captured trace | 0 | — | 0 |
| ORT profile events on Core ML | — | 0 | 3 |
| ORT profile events on CPU | — | 738 | 0 |
| Whole-graph calls in the bound diagnostic receipt | — | 3 | 3 |
| Whole-graph CPU routes in the bound diagnostic receipt | — | 3 | 0 |
| Nonfinite candidate retries in the bound diagnostic receipt | — | — | 0 |

The hardware control used Core ML CPU-only with the same binary, image, model files, worker count and request loop. The requested capture reproduced the qualified Depth map exactly. The separate provider and routing control used original ORT CPU, as in the latency comparison. The hardware counts corroborate physical ANE execution for this fixture, and the diagnostic counters describe only the profiled requests. [Matched trace, profiles and routing receipts](guarded-depth-hardware-evidence.json.gz)

| Executed Core ML partition and compute plan | Count |
|---|---:|
| Executed partitions joined to their compiled plan | 1 / 1 |
| Reported preferred ANE / CPU / GPU placement | 309 / 225 / 0 |
| Constants without device-usage metadata | 1,111 |
| Casts without device-usage metadata | 260 |

The configured Core ML policy permits CPU and ANE. The plan leaves some operations unassigned. Operation counts and prediction intervals do not measure elapsed device time. [Compiled plan and exact partition identity](guarded-depth-hardware-evidence.json.gz)

### Guarded Whisper hardware and decoder routing

| Whisper `speech-original` on the frozen confirmation binary | Core ML CPU-only capture | Original ORT CPU diagnostic | Requested CPU + ANE |
|---|---:|---:|---:|
| System-wide Neural Engine predictions wholly inside the request window | 0 | — | 288 |
| Predictions outside that window in the captured trace | 0 | — | 0 |
| ORT profile events on Core ML | — | 0 | 3 |
| ORT profile events on CPU | — | 30,978 | 30,444 |
| Whole-graph calls in the bound diagnostic receipts | — | 81 | 81 |
| Whole-graph CPU routes in the bound diagnostic receipts | — | 81 | 78 |
| Nonfinite candidate retries in the bound diagnostic receipts | — | — | 0 |

The matched captures reproduced the uninstrumented transcript and used the same worker count. The requested encoder used Core ML and its executed partition joined to its compiled plan. Every merged-decoder call routed directly to original CPU, consistent with its `If` control flow. This identifies where ANE participated in the request. Call and event counts do not measure the share of elapsed time on either device. [Matched trace, profiles and routing receipts](guarded-whisper-hardware-evidence.json.gz)

| Executed Whisper encoder partition and compute plan | Count |
|---|---:|
| Executed partitions joined to their compiled plan | 1 / 1 |
| Reported preferred ANE / CPU / GPU placement | 131 / 76 / 0 |
| Operations without device-usage metadata | 688 |

### Guarded CLIP hardware and partition coverage

| CLIP `scan-75pct` on the frozen confirmation binary | Core ML CPU-only capture | Original ORT CPU diagnostic | Requested CPU + ANE |
|---|---:|---:|---:|
| System-wide Neural Engine predictions inside the request window | 0 | — | 3,303 |
| Predictions outside that window | 0 | — | 0 |
| ORT profile events on Core ML / CPU | — | 0 / 10,248 | 30 / 30 |
| Whole-graph CPU routes / attempted calls | — | 15 / 15 | 0 / 15 |
| Nonfinite candidate retries | — | — | 0 |
| Executed Core ML partitions joined to a compiled plan | — | — | 4 / 4 |
| Reported preferred ANE / CPU / GPU placement | — | — | 414 / 740 / 0 |
| Operations without device-usage metadata | — | — | 3,925 |

The requested run reproduced the qualified ranking, and both the vision and text encoders executed Core ML partitions. The matched hardware control used identical inputs and worker settings with Core ML restricted to CPU. The latency comparison and the CPU provider diagnostic used original ORT CPU. The requested profile includes CPU operator work even though no whole-graph fallback occurred. [Matched trace, profiles and routing receipts](guarded-clip-hardware-evidence.json.gz)

### Guarded Indra hardware and partition coverage

| Indra `scan` on the frozen confirmation binary | Core ML CPU-only capture | Original ORT CPU diagnostic | Requested CPU + ANE |
|---|---:|---:|---:|
| System-wide Neural Engine predictions inside the request window | 0 | — | 902 |
| Predictions outside that window | 0 | — | 1 |
| ORT profile events on Core ML / CPU | — | 0 / 23,862 | 549 / 2,199 |
| Whole-graph CPU routes / attempted calls | — | 225 / 225 | 0 / 222 |
| Nonfinite candidate retries | — | — | 0 |
| Executed Core ML partitions joined to a compiled plan | — | — | 106 / 106 |
| Reported preferred ANE / CPU / GPU placement | — | — | 2,430 / 2,952 / 0 |
| Operations without device-usage metadata | — | — | 20,406 |

The requested run reproduced the qualified OCR output. The executed partitions span detection, ordering, orientation, script classification, and recognition. The diagnostic ORT CPU control establishes provider attribution. The complete-request timing comparison used the separately qualified Core ML CPU-only path. [Matched trace, profiles and routing receipts](guarded-indra-hardware-evidence.json.gz)

### Guarded MobileNetV2 hardware and fallback evidence

| MobileNetV2 `scan` on the frozen confirmation binary | Core ML CPU-only capture | Original ORT CPU diagnostic | Requested CPU + ANE |
|---|---:|---:|---:|
| System-wide Neural Engine predictions inside the request window | 0 | — | 317 |
| Predictions outside that window | 0 | — | 0 |
| ORT profile events on Core ML / CPU | — | 0 / 177 | 3 / 3 |
| Whole-graph CPU routes / attempted calls | — | 3 / 3 | 0 / 3 |
| Nonfinite candidate retries | — | — | 0 |
| Executed Core ML partitions joined to a compiled plan | — | — | 1 / 1 |
| Reported preferred ANE / CPU / GPU placement | — | — | 99 / 2 / 0 |
| Operations without device-usage metadata | — | — | 564 |

The requested capture reproduced the full classification output exactly. The paired capture isolated the Core ML compute policy with the same binary, input and worker count. The separate original ORT CPU diagnostic supplies the provider and routing control. [Matched trace, profiles and routing receipts](guarded-mobilenet-hardware-evidence.json.gz)

### Guarded MiniLM hardware across shapes

| MiniLM `b4-s128` on the frozen confirmation binary | Core ML CPU-only capture | Original ORT CPU diagnostic | Requested CPU + ANE |
|---|---:|---:|---:|
| System-wide Neural Engine predictions inside the request window | 0 | — | 7,072 |
| Predictions outside that window | 0 | — | 6 |
| ORT profile events on Core ML / CPU | — | 0 / 549 | 3 / 0 |
| Whole-graph CPU routes / attempted calls | — | 3 / 3 | 0 / 3 |
| Nonfinite candidate retries | — | — | 0 |
| Executed Core ML partitions joined to a compiled plan | — | — | 1 / 1 |
| Reported preferred ANE / CPU / GPU placement | — | — | 189 / 83 / 0 |
| Operations without device-usage metadata | — | — | 855 |

The requested capture reproduced the qualified embeddings. Both hardware arms received the same batch and padding length, and the requested diagnostic calls joined to the same executed Core ML partition. The measured shape has corroborated physical ANE work. [Matched trace, profiles and routing receipts](guarded-minilm-b4-hardware-evidence.json.gz)

| MiniLM `b1-s32` on the frozen confirmation binary | Core ML CPU-only capture | Original ORT CPU diagnostic | Requested CPU + ANE |
|---|---:|---:|---:|
| System-wide Neural Engine predictions inside the request window | 0 | — | 0 |
| Predictions outside that window | 0 | — | 0 |
| ORT profile events on Core ML / CPU | — | 0 / 549 | 3 / 0 |
| Whole-graph CPU routes / attempted calls | — | 3 / 3 | 0 / 3 |
| Nonfinite candidate retries | — | — | 0 |
| Executed Core ML partitions joined to a compiled plan | — | — | 1 / 1 |
| Reported preferred ANE / CPU / GPU placement | — | — | 0 / 272 / 0 |
| Operations without device-usage metadata | — | — | 855 |

Both hardware captures reproduced the qualified embeddings for the shorter input. The requested path still executed a Core ML partition, and every reported placement preferred CPU. The matched traces showed no Neural Engine predictions for this shape. Whole-graph routing counters track requests handed back to original ORT CPU. The compute plan describes placement within Core ML. [Matched short-shape trace, profiles and routing receipts](guarded-minilm-b1-hardware-evidence.json.gz)

### Grouped trace calibration on the final build

| Fixture at the default worker setting | CPU-only predictions | Requested-path predictions | Executed partitions joined to a plan | Requested whole-graph CPU routes |
|---|---:|---:|---:|---:|
| CLIP `scan-75pct` | 0 | 500 | 4 / 4 | 0 / 15 |
| Depth Anything `math` | 0 | 1,128 | 1 / 1 | 0 / 3 |

| Recording check | Result |
|---|---:|
| Recorded duration | 14.422 s |
| Disjoint, fully recorded request windows | 4 / 4 |
| System-wide predictions outside the request windows | 11 |
| Requested outputs matching the final timing run exactly | 2 / 2 |

The capture warmed each process before recording, waited for Instruments to signal readiness, and released the matched workloads serially. CLIP reproduces the positive control from the individual capture. The smaller Depth fixture also showed physical ANE activity. The archive preserves the raw intervals, request markers, diagnostic receipts, and the earlier grouped attempt that returned a permission error before saving its trace. [Grouped calibration evidence](guarded-grouped-calibration-evidence.json.gz)

### Default ANE hardware coverage by fixture

These matched captures used the frozen timing binary, original fixtures, and the default `device: ane` settings. The trace control changes only the Core ML compute policy to CPU-only. Warm speedup uses a separate, uninstrumented comparison against the fastest quality-qualified CPU path for each model.

Prediction counts include system-wide events fully contained in each warmed request window. The matching provider profiles join executed Core ML partitions to compiled plans. Whole-graph CPU routes count graph calls sent to original ORT CPU. CPU operations inside a Core ML partition are recorded separately in the plans and provider profiles.

| Fixture | CPU-only predictions | Requested predictions | Joined partitions | Whole-graph CPU routes | Warm speedup | Hardware evidence |
|---|---:|---:|---:|---:|---:|---|
| `clip/scan` | 0 | 425 | 4 | 0 / 15 | 2.839× | CORROBORATED |
| `clip/math` | 0 | 644 | 4 | 0 / 15 | 3.455× | CORROBORATED |
| `clip/scan-75pct` | 0 | 500 | 4 | 0 / 15 | 3.420× | CORROBORATED |
| `depth/scan` | 0 | 477 | 1 | 0 / 3 | 3.050× | CORROBORATED |
| `depth/math` | 0 | 1128 | 1 | 0 / 3 | 1.732× | CORROBORATED |
| `depth/scan-75pct` | 0 | 75 | 1 | 0 / 3 | 3.059× | CORROBORATED |
| `indra/scan` | 0 | 902 | 106 | 0 / 222 | 1.045× | CORROBORATED |
| `indra/math` | 0 | 241 | 15 | 0 / 21 | 1.714× | CORROBORATED |
| `indra/scan-75pct` | 0 | 157 | 108 | 0 / 219 | 1.089× | CORROBORATED |
| `indra/scan-125pct` | 0 | 158 | 115 | 0 / 219 | 1.082× | CORROBORATED |
| `indra/scan-90deg` | 0 | 158 | 106 | 0 / 222 | 1.076× | CORROBORATED |
| `indra/scan-180deg` | 0 | 158 | 106 | 0 / 222 | 1.111× | CORROBORATED |
| `minilm/b1-s32` | 0 | 0 | 1 | 0 / 3 | 1.232× | NO OBSERVED ANE |
| `minilm/b1-s128` | 0 | 0 | 1 | 0 / 3 | 1.069× | NO OBSERVED ANE |
| `minilm/b4-s32` | 0 | 0 | 1 | 0 / 3 | 1.068× | NO OBSERVED ANE |
| `minilm/b4-s128` | 0 | 7072 | 1 | 0 / 3 | 1.727× | CORROBORATED |
| `mobilenet/scan` | 0 | 317 | 1 | 0 / 3 | 1.110× | CORROBORATED |
| `mobilenet/math` | 0 | 356 | 1 | 0 / 3 | 1.838× | CORROBORATED |
| `mobilenet/scan-75pct` | 0 | 76 | 1 | 0 / 3 | 1.165× | CORROBORATED |
| `whisper/speech-original` | 0 | 288 | 1 | 78 / 81 | 1.141× | CORROBORATED |
| `whisper/speech-3sec` | 0 | 54 | 1 | 42 / 45 | 1.105× | CORROBORATED |
| `whisper/speech-double` | 0 | 36 | 1 | 144 / 147 | 1.052× | CORROBORATED |

The shorter MiniLM inputs returned the qualified embeddings through Core ML. Their plans reported CPU as the only preferred device and their matched request windows showed no Neural Engine predictions. The larger MiniLM input did show ANE activity. Whisper used ANE in the encoder, with the merged decoder routed to original ORT CPU.

The fixture manifest links each verdict to its trace archive. The grouped archive retains commands, original asset and input hashes, window markers, raw trace exports, compute plans, provider profiles, routing receipts, and the capture and verification scripts. [Fixture manifest](guarded-default-shape-coverage.json) · [Grouped hardware evidence](guarded-grouped-final-shapes-evidence.json.gz)

### Batching inputs with matching shapes

The graph-level pilot compared one batch with four individual calls for the same rows on each execution policy. It used four CLIP label prompts and synthetic OCR crops of the same padded width, with different valid widths supplied to the two Indra graphs. The table reports the geometric mean of the paired speedups across two rounds.

| Original ONNX graph | Original CPU | Core ML CPU Only | Requested CPU + ANE | Requested-mode output comparison |
|---|---:|---:|---:|---|
| CLIP text encoder | 1.44× | 1.32× | 1.71× | Embeddings differed |
| Indra CJK recognizer | 1.12× | 1.28× | 1.24× | Exact |
| Indra script classifier | 1.60× | 2.50× | 2.42× | Exact |

These OCR sample rows retained their graph outputs under the requested policy. Both CPU controls also benefited from batching. This pilot measured warm graph calls and did not collect hardware traces. The [batching evidence](same-shape-batch-evidence.json.gz) preserves timings, invocations, output comparisons, and selected execution policies.

### Complete CLIP ranking with batched labels

An isolated build grouped the four registered label inputs into one call to the original text encoder. Both arms ran image preprocessing, the original vision encoder, tokenization, normalization, and complete ranking for each request. The test alternated single-call and batched arms across four process rounds and reused the registered CPU worker settings.

| Policy | Individual label calls, ms | Batched labels, ms | Speedup within policy | Full ranking agreement, individual / batched |
|---|---:|---:|---:|---|
| Original ORT CPU | 45.976 | 36.964 | 1.244× | 12 / 12, 12 / 12 |
| Core ML CPU-only | 25.543 | 21.857 | 1.169× | 8 / 12, 8 / 12 |
| Requested CPU + ANE | 27.471 | 19.929 | 1.378× | 12 / 12, 12 / 12 |

| Comparison | Result |
|---|---:|
| Batched CPU + ANE vs batched original ORT | 1.855× |
| Maximum batched CPU + ANE cosine difference vs original ORT | 0.001813 |

The prepared CPU-only path changed the full resized-scan ranking with both forms. The timing comparison sampled no concurrent compiler activity. A separate trace used the same batched build, scan and model assets for both policies.

| Batched CLIP scan | Neural Engine predictions inside the request window | Ranking agreement |
|---|---:|---|
| Core ML CPU-only | 0 | PASS |
| Requested CPU + ANE | 5,310 | PASS |

The system-wide trace corroborates physical use during the complete request. It does not resolve the contribution from each encoder. The [complete-request evidence](clip-label-batching-evidence.json.gz) contains the isolated build patch, invocation records, input bindings, timing samples, scores, and trace exports.

### Complete Indra OCR with batched recognition

An isolated build grouped line-recognition calls when they used the same recognizer and had the same padded dimensions. Each input retained its original valid width. Script classification, token decoding, and page ordering used the existing logic. The comparison covered all registered OCR images and their selected CPU worker settings.

| Policy | Individual calls, ms | Batched recognition, ms | Speedup within policy | Fixture agreement, individual / batched |
|---|---:|---:|---:|---|
| Original ORT CPU | 182.133 | 199.839 | 0.911× | 12 / 12, 12 / 12 |
| Core ML CPU-only | 116.115 | 116.331 | 0.998× | 12 / 12, 12 / 12 |
| Requested CPU + ANE | 96.102 | 187.088 | 0.514× | 12 / 12, 12 / 12 |

Every scan variant regressed under CPU + ANE. The math fixture had little repeated recognition work and was flat. The timed comparison encountered compiler activity during some cells, and the regression recurred in cells with no compiler activity at the sampled boundaries.

| Separate scan profile across three requests | Individual calls | Batched recognition |
|---|---:|---:|
| CJK recognizer calls | 90 | 54 |
| CJK recognizer time inside Core ML provider calls | 303.859 ms | 925.551 ms |
| CJK recognizer time inside ORT CPU provider calls | 41.985 ms | 40.541 ms |
| Whole-graph CPU routes reported by the finite guard | 0 | 0 |
| Mean Core ML provider time per CJK call at padded width 976 | 3.82 ms at batch 1 | 65.13 ms at batch 4 |

The profile locates the largest increase inside the Core ML partitions for batched recognition. These provider timings include host and accelerator work. The [OCR batching evidence](indra-line-batching-evidence.json.gz) contains the isolated build patch, benchmark rows, and scan profiles.

### Scheduling independent Core ML predictions

This direct runtime screen preserved every individual tensor shape and fed the same compiled partition through serial prediction, the public batch API, and bounded async prediction. The Indra inputs came from captured crops of the fixed scan. Their internal partition inputs were materialized separately through the prepared graph on CPU. The CLIP inputs were the registered text prompts. Each prediction's complete output was copied before the timer stopped.

| Core ML partition and policy | Serial, ms | Batch API, ms | Async with four in flight, ms | Async speedup vs serial |
|---|---:|---:|---:|---:|
| Indra CJK, CPU-only | 17.405 | 9.667 | 7.983 | 2.164× |
| Indra CJK, requested CPU + ANE | 13.473 | 7.716 | 7.290 | 1.852× |
| CLIP text, CPU-only | 14.752 | 7.833 | 8.162 | 1.807× |
| CLIP text, requested CPU + ANE | 14.898 | 7.960 | 8.194 | 1.814× |

| Scheduling check | Result |
|---|---:|
| Requests per group | 4 |
| Timed output groups with exact equality to serial | 1,080 / 1,080 |

The latencies are medians of process-round medians. The speedups use paired ratios. The screen measures compiled partitions under configured compute policies. [Scheduling evidence](independent-prediction-evidence.json.gz) [Apple's Core ML async prediction guide](https://developer.apple.com/videos/play/wwdc2023/10049/)

### Reusing Core ML output buffers

A Swift test requested caller-owned output buffers through `MLPredictionOptions.outputBackings`. It ran the same compiled partitions on captured Whisper audio features, Indra crops, and CLIP prompts. The test checked the address, shape, type, and strides of the returned buffers and compared all output bytes with the default prediction. The copy arm materialized every output before the timer stopped. The backed arm timed synchronous delivery into the preallocated buffers. [Apple's output backing API](https://developer.apple.com/documentation/coreml/mlpredictionoptions/outputbackings)

| Compiled partition and configured policy | Output bytes per prediction | Predict and copy | Predict into supplied buffers | Prediction-only control | Paired backed speedup |
|---|---:|---:|---:|---:|---:|
| Whisper encoder, CPU-only | 2,304,000 | 206.813 ms | 215.042 ms | 207.639 ms | 0.962× |
| Whisper encoder, CPU + ANE | 2,304,000 | 112.721 ms | 108.808 ms | 108.713 ms | 1.008× |
| Indra CJK, CPU-only | 11,469,952 | 14.384 ms | 13.797 ms | 11.763 ms | 1.051× |
| Indra CJK, CPU + ANE | 11,469,952 | 13.062 ms | 13.690 ms | 11.843 ms | 0.954× |
| CLIP text, CPU-only | 79,156 | 20.327 ms | 20.283 ms | 20.273 ms | 0.987× |
| CLIP text, CPU + ANE | 79,156 | 20.738 ms | 20.093 ms | 20.380 ms | 1.044× |

| Check | Result |
|---|---:|
| Timed predictions with exact output agreement | 5,184 / 5,184 |
| Timed backed predictions that honored every supplied buffer | 1,728 / 1,728 |

Displayed times are medians of round medians. Speedup uses paired round ratios. The mixed results leave a shared latency benefit unproven. The [output backing evidence](coreml-output-backing-evidence.json.gz) includes individual predictions, pinned compiled artifacts, the native Whisper input capture, and the Swift source.

### Complete Indra OCR with concurrent single-crop calls

An isolated build grouped independent recognizer calls after script classification. Each worker ran the existing recognizer at the crop's original tensor shape and restored the original line order. The staged serial control used the same grouping with one worker. The other arms used independent ORT sessions and reused their compiled caches.

| Complete OCR, equal-fixture warm latency | Original serial, ms | Staged serial, ms | Two workers, ms | Four workers, ms | Four-worker quality |
|---|---:|---:|---:|---:|---:|
| Original ORT CPU | 156.984 | 160.972 | 118.366 | 101.470 | 12 / 12 PASS |
| Core ML CPU-only | 105.247 | 106.275 | 87.514 | 75.174 | 12 / 12 PASS |
| Requested CPU + ANE | 89.380 | 89.221 | 70.418 | 61.317 | 12 / 12 PASS |

| Four-worker requested path | Result |
|---|---:|
| Speedup vs the original requested path | 1.458× |
| Speedup vs the fastest qualified CPU arm | 1.226× |
| Peak RSS, original requested | 1,092.59 MiB |
| Peak RSS, four-worker requested | 1,410.05 MiB |
| Complete requests with quality agreement across all timed cells | 144 / 144 cells |

The timing screen reused the registered worker settings per session and covered every fixed OCR image. The prototype has a larger resident working set. The comparison is warm and descriptive.

| Matched four-worker scan trace | Predictions inside the request window | Predictions outside the window | Fixture quality |
|---|---:|---:|---|
| Core ML CPU-only | 0 | 0 | PASS |
| Requested CPU + ANE | 1,828 | 6 | PASS |

The system-wide trace supports physical ANE use during the parallel request. The [complete OCR evidence](parallel-recognition-evidence.json.gz) retains the build patch, timing cells, output checks, and trace exports.

### Running the CLIP image and text encoders concurrently

An isolated build ran the image encoder in parallel with the text encoder. The experiment paired serial and concurrent encoder schedules with both individual label calls and the existing batched-label prototype. It used the registered images and original ONNX files for every arm. Each concurrent run returned the exact scores of the matching serial schedule.

| Policy | Exact matched score vectors with individual labels | Exact matched score vectors with batched labels | Registered ranking agreement across schedules |
|---|---:|---:|---:|
| Original ORT CPU | 12 / 12 | 12 / 12 | 48 / 48 |
| Core ML CPU-only | 12 / 12 | 12 / 12 | 32 / 48 |
| Requested CPU + ANE | 12 / 12 | 12 / 12 | 48 / 48 |

Core ML CPU-only retained its existing ranking difference on the resized scan. External compiler activity overlapped both timing runs. The scores support concurrency as a candidate for this workload. Its speedup remains unconfirmed. The [encoder scheduling evidence](clip-encoder-overlap-evidence.json.gz) retains all timings, host activity samples, output comparisons, and the isolated build patch.

### MiniLM placement across input shapes

The shape screen used the original MiniLM graph and the registered sentences. It varied batch size and the number of masked padding tokens while preserving the valid tokens in each row. The timings measure graph execution and complete output materialization. Retrieval agreement compares each query in the cell with the same original CPU gallery.

| Batch × sequence length | Original ORT CPU, ms | Core ML CPU-only, ms | Requested CPU + ANE, ms | Operations with ANE preference |
|---|---:|---:|---:|---:|
| 1 × 16 | 1.010 | 0.388 | 0.404 | 0 |
| 1 × 32 | 1.354 | 0.530 | 0.534 | 0 |
| 1 × 48 | 1.987 | 0.925 | 0.949 | 0 |
| 1 × 64 | 2.230 | 1.084 | 1.122 | 0 |
| 1 × 96 | 3.054 | 1.652 | 1.649 | 0 |
| 1 × 128 | 3.786 | 1.995 | 1.979 | 0 |
| 2 × 32 | 2.168 | 0.991 | 0.980 | 0 |
| 4 × 32 | 3.680 | 1.668 | 1.685 | 0 |
| 4 × 128 | 11.958 | 6.842 | 5.880 | 189 |

| Check in the shape screen | Result |
|---|---:|
| Cells with full CPU gallery order agreement | 81 / 81 |
| ANE-preferred matrix multiplications in the 4 × 128 plan | 42 / 48 |
| CPU-preferred layer normalizations in the 4 × 128 plan | 13 / 13 |

Singleton padding increased latency beyond the original short shape while the plans still preferred CPU. A fresh matched trace corroborated physical ANE use for the larger registered batch.

| MiniLM 4 × 128 trace | Predictions inside the request window | Predictions outside the window | Complete fixture check |
|---|---:|---:|---|
| Core ML CPU-only | 0 | 0 | PASS |
| Requested CPU + ANE | 4,815 | 7 | PASS |

The trace is system-wide. The [shape evidence](minilm-shape-placement-evidence.json.gz) includes named tensors, per-process samples, operation preferences, and hardware capture records.

### Layer normalization placement with an FP16 source

The tested Core ML rewrite applies instance normalization to a reshaped tensor to normalize each token over its hidden features, then applies the original affine parameters in FP32. The guarded variant requires a rank-three tensor, normalization over its last axis, compatible constant affine parameters, and an explicit FP16-to-FP32 upstream cast. The variant reuses that half-precision source. Both candidates were tested in isolated compiled caches with the original ONNX file and native MiniLM request boundary.

| MiniLM 4 × 128 complete request | Core ML CPU-only, ms | Requested CPU + ANE, ms | Requested fixture agreement | Normalizations with ANE preference |
|---|---:|---:|---:|---:|
| Original cache | 7.435 | 6.242 | 6 / 6 | 0 / 13 |
| Re-export control | 7.099 | 6.198 | 6 / 6 | 0 / 13 |
| Guarded instance normalization | 7.103 | 6.087 | 6 / 6 | 13 / 13 |

| Paired comparison of guarded requested path | Speedup | Descriptive 95% interval |
|---|---:|---:|
| Against original requested path | 1.027× | 1.012–1.041× |
| Against re-exported requested path | 1.041× | 1.017–1.077× |

An unrestricted FP32-to-FP16 input cast erased variation below one FP16 step in the stress test. The guarded test used inputs exactly representable in FP16, including tiny, constant, and large finite values. The isolated normalization stress graph was CPU-preferred. The larger full MiniLM partition supplied the ANE preference evidence for the candidate. Captures for the preceding section were taken with the original partition.

| Guarded pattern in retained Core ML export | Eligible normalizations |
|---|---:|
| MiniLM, per tested partition | 13 / 13 |
| Whisper encoder | 9 / 9 |
| CLIP vision | 25 / 25 |
| CLIP text | 24 / 24 |
| Depth Anything, per inspected shape | 5 / 28 |
| Maximum relative RMS error on nonzero guarded stress outputs | 0.0217% |

The direct Core ML screen also timed both channel-axis layer-normalization variants, which changed retrieval rankings. The rewrite remains an isolated compiler experiment. The [normalization evidence](minilm-normalization-layout-evidence.json.gz) includes both precision screens, complete paired measurements, cache canaries, and the cross-model pattern inventory. [Core ML normalization parameters](https://apple.github.io/coremltools/source/coremltools.converters.mil.mil.ops.defs.html#normalization-ios-17)

### Guarded normalization on Whisper, CLIP, and Depth Anything

The same rewrite ran through the ordinary plugin entry point on original ONNX bundles with separately compiled caches. Both controls ran the same requests. The re-export control passed the same eligible partitions through the Core ML serialization and compilation steps. Cache load canaries verified the replaced paths before timing.

| Complete request | Original cache, ms | Re-export control, ms | Guarded normalization, ms | Guarded quality |
|---|---:|---:|---:|---|
| Whisper | 86.744 | 86.946 | 86.475 | 9 / 9 PASS |
| CLIP | 27.788 | 27.606 | 27.942 | 6 / 9 PASS |
| Depth Anything | 82.077 | 92.853 | 84.263 | 9 / 9 UNPROVEN |

The table uses equal-fixture geometric means of process medians. Whisper's transcripts agreed. CLIP's resized scan changed label ordering, and the guarded Depth maps passed the region checks but changed from the previously independently reviewed maps. The original-cache and re-export controls passed quality on every fixture.

| CLIP resized scan, selective rewrite | Median request, ms | Ranking agreement |
|---|---:|---:|
| Text encoder only | 28.511 | 4 / 4 |
| Vision encoder only | 28.545 | 0 / 4 |

The vision-only rewrite reproduced the swap between the two lowest-scoring labels. On the previously sealed DA-2K labels, guarded normalization agreed with the current requested path on every decision, including the pair on which both differed from original CPU.

| DA-2K reference or candidate | Correct labeled pairs |
|---|---:|
| Original ONNX on CPU | 116 / 125 |
| Current requested path | 115 / 125 |
| Guarded normalization | 115 / 125 |
| Guarded decisions changed from current requested path | 0 / 125 |

The registered zero-CPU-correct-loss criterion failed. The labeled observations do not replace independent structural review of the fixed-suite maps.

### Ordinary ONNX compilation of the normalization rewrite

An isolated prototype applied the same structural rewrite to cache-derived ONNX graphs before ordinary Core ML compilation. Original publisher artifacts and public tensor contracts were held fixed. Shape proofs came from ONNX inference and ORT's CPU metadata session.

| Complete request, requested CPU + ANE | Original cache, ms | Rewritten ONNX cache, ms | Fixture agreement | Instance normalizations preferred on ANE |
|---|---:|---:|---:|---:|
| MiniLM, batch 4 and length 128 | 6.379 | 6.064 | 3 / 3 | 13 / 13 |
| Whisper, original clip | 83.246 | 82.754 | 3 / 3 | 9 / 9 |

The ordinary ONNX Runtime exporter serialized epsilon in FP16 for these rewrites. The constant-input probe exercised the same emitted operator and confirmed a numerical failure when epsilon rounded to zero.

| Constant-input probe | ONNX epsilon | Emitted FP16 epsilon | Nonfinite values in compiled output | Nonfinite CPU retries |
|---|---:|---:|---:|---:|
| Tiny epsilon | 1e-12 | 0 | 196,608 | 1 |
| Representable epsilon | 1e-5 | 1.00136e-5 | 0 | 0 |

The finite guard recovered the probe on the CPU path. The FP16 underflow and the CLIP ranking failure rule out this rewrite as a general default. The [cross-model evidence](normalization-cross-model-evidence.json.gz) retains the timings, full quality checks, compilation plans, artifact bindings, and stress-probe outputs. [ONNX InstanceNormalization specification](https://onnx.ai/onnx/operators/onnx__InstanceNormalization.html)

## Native runtime package comparison

The release executables use the same Rust source and previously selected worker settings. One links the existing static ONNX Runtime package and the other links the authenticated Microsoft dynamic package. The screen used the original models and every registered fixture, and checked both CPU policies with the same frozen output gates. Package version and build and linkage differences are grouped in this comparison. [ONNX Runtime release notes](https://github.com/microsoft/onnxruntime/releases?raw=true)

| Complete request | Existing CPU + ANE, ms | Newer CPU + ANE, ms | Newer package speedup vs existing requested path | Newer requested fixture checks |
|---|---:|---:|---:|---:|
| Indra | 93.507 | 97.093 | 0.963× | 12 / 12 PASS |
| CLIP | 27.426 | 27.630 | 0.993× | 6 / 6 PASS |
| Whisper | 86.083 | 87.243 | 0.987× | 6 / 6 PASS |
| Depth Anything | 79.437 | 84.378 | 0.941× | 6 / 6 PASS |
| MobileNetV2 | 3.971 | 3.917 | 1.014× | 6 / 6 PASS |
| MiniLM | 2.019 | 1.970 | 1.025× | 8 / 8 PASS |

| Package comparison | Result |
|---|---:|
| Existing static ONNX Runtime version | 1.24.2 |
| Tested dynamic ONNX Runtime version | 1.32.0 |
| Completed timing cells | 264 / 264 |
| Fresh process rounds | 2 |
| Existing package vs fastest observed fixture-qualified CPU across both packages | 1.240× |
| Newer package vs that same CPU selection | 1.223× |
| Fixed-suite goal | 1.500× |

The timings are equal-fixture geometric means of process medians. The newer package's original ORT CPU control was faster for CLIP and passed its complete ranking gate. Its faster Depth CPU measurements still need independent review. These are descriptive package-screen results. The six-round confirmation above remains the fixed-suite baseline, and the screen did not include fresh physical hardware traces.

The newer package moved some input casts inside the compiled Core ML programs. The matched MiniLM shapes retained the same operation counts and device preferences under both packages. The package comparison does not isolate the latency attributable to the casts.

| Sampled Core ML partition | Existing floating input type | Newer floating input type | Compiled casts, existing → newer |
|---|---|---|---:|
| Whisper encoder | FP16 | FP32 | 225 → 226 |
| CLIP vision | FP16 | FP32 | 613 → 624 |
| Depth scan pixels | FP16 | FP32 | 406 → 407 |
| Indra CJK crop at width 976 | FP16 | FP32 | 3 → 4 |

| Constant-input underflow probe | Existing runtime | Newer runtime |
|---|---:|---:|
| Emitted epsilon from an ONNX epsilon of 1e-12 | 0 | 0 |
| Nonfinite values from the emitted compiled graph | 196,608 | 196,608 |
| Finite-guard CPU recoveries | 1 | 1 |

The [runtime comparison evidence](runtime-package-comparison-evidence.json.gz) retains both packages' timings, quality results, compile plans, inputs, and the constant-input probe.

### Paired CPU package recheck before final timing

| Complete request | CPU policy | Static ORT 1.24.2, ms | Dynamic ORT 1.32.0, ms | Selected runtime |
|---|---|---:|---:|---|
| CLIP | Original ORT CPU | 229.42 | 266.47 | Static |
| Indra | Core ML CPU-only | 335.46 | 339.82 | Static |
| MiniLM | Core ML CPU-only | 7.14 | 7.89 | Static |
| MobileNetV2 | Core ML CPU-only | 14.63 | 15.30 | Static |

| Recheck detail | Result |
|---|---:|
| Registered fixtures / alternating fresh-process rounds | 16 / 2 |
| Timed cells that passed their task checks | 64 / 64 |
| Cells with compiler activity at or above one logical core at a sampled endpoint | 0 / 64 |

The recheck used the same input fixtures and CPU worker settings within each pair. The table uses the geometric mean of the per-fixture medians. Both MiniLM runtimes preserved retrieval decisions across the registered shapes. The static build was faster in this paired recheck and remains the CPU control for these models. [Paired CPU timing and quality evidence](guarded-cpu-package-recheck-evidence.json.gz)

| Depth Anything original ORT CPU retest | Static ORT 1.24.2 | Dynamic ORT 1.32.0 |
|---|---:|---:|
| Equal-fixture warm geometric mean | 555.18 ms | 1,246.35 ms |
| Registered regional order checks | 6 / 6 PASS | 6 / 6 PASS |
| Independent quality qualification | PASS, exact match to reviewed CPU outputs | UNPROVEN |

The Depth retest used the original graph and external weights under both runtimes. The static runtime remains the CPU control. The predefined additional labeled evaluation applied only if the alternate runtime was faster in the paired timing. [Depth CPU timing and quality checks](guarded-depth-cpu-recheck-evidence.json.gz)

The earlier static implementation missed the stronger CPU comparison target. Its process samples, startup results, timing window audit, and native artifact hashes are in the [original evidence bundle](evidence.json.gz). The guarded implementation has a separate [timing and quality confirmation](#guarded-implementation-confirmation-on-the-static-runtime). Full-suite hardware attribution remains open. Prior captures documented MiniLM input shapes that produced no observable ANE work. [Retained MiniLM observations](../zero-touch-ane-m5-max-v14/hardware-observations/README.md)
