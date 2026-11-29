# Native default ANE confirmation

Prospective supplemental default confirmation; original tuned/default screens are retained.
Original CPU uses selected workers; ANE has no worker flag, shape override or model-specific configuration.
Complete native task timing, not graph-only, HTTP latency or concurrent capacity.
All slower, failed, changed-output and incorrect cells retained; no quality-based skipping.
No missing-case/model dropping from aggregates; bootstrap resamples common paired rounds across all cases/models.
Fixture checks do not establish broad task accuracy. Depth independent review and matched hardware proof remain required.
Speed claim UNPROVEN until the exact default configuration has matched hardware and final task-quality/depth evidence.

Target point verdict: FAIL. Paired-round confidence verdict: FAIL. Speed claim: UNPROVEN.

| Model | CPU/ANE ratio | Paired 95% CI | Quality | Hardware / depth |
|---|---:|---|---|---|
| indra | 1.304 | [1.207237576233833, 1.363488129210205] | PASS | UNPROVEN |
| clip | 1.010 | [0.9510536716647274, 1.2650645077315836] | PASS | UNPROVEN |
| whisper | 1.147 | [1.097292774658723, 1.219746232768283] | PASS | UNPROVEN |
| depth | 0.885 | [0.8268048888707733, 1.0126774424549634] | UNPROVEN | UNPROVEN |
| mobilenet | 1.724 | [1.644253841514712, 1.800497990624343] | PASS | UNPROVEN |
| minilm | 1.492 | [1.4476659633828566, 1.619212221292008] | PASS | UNPROVEN |

Equal-six-model geometric mean: 1.228; paired 95% CI: [1.2163630554204514, 1.2870176469036723]. Missing models/cases are never removed.

| Model / case | CPU median / p95 ms | Default ANE median / p95 ms | CPU workers / native ANE | CPU/ANE [95% CI] | Quality |
|---|---:|---:|---|---|---|
| indra/scan | 174.242 / 200.530 | 158.463 / 177.973 | 8 / 4 (flag omitted) | 1.100 [1.0258162627433478, 1.1571249449322298] | PASS |
| indra/math | 11.534 / 13.334 | 5.267 / 6.236 | 8 / 4 (flag omitted) | 2.190 [2.060712181048549, 2.506161658181072] | PASS |
| indra/scan-75pct | 177.263 / 202.017 | 140.415 / 149.226 | 8 / 4 (flag omitted) | 1.262 [1.0922347637699275, 1.338096067956804] | PASS |
| indra/scan-125pct | 195.793 / 235.486 | 177.276 / 207.892 | 8 / 4 (flag omitted) | 1.104 [1.0046448862074213, 1.2782990181988274] | PASS |
| indra/scan-90deg | 190.213 / 248.222 | 164.535 / 178.616 | 8 / 4 (flag omitted) | 1.156 [1.103475997278891, 1.3449188366869305] | PASS |
| indra/scan-180deg | 201.073 / 228.934 | 158.850 / 265.319 | 8 / 4 (flag omitted) | 1.266 [0.9897733494226606, 1.3735890351081845] | PASS |
| clip/scan | 54.023 / 62.509 | 51.860 / 55.976 | 4 / 4 (flag omitted) | 1.042 [0.9699487448667162, 1.236059898554129] | PASS |
| clip/math | 41.610 / 62.852 | 42.213 / 47.381 | 4 / 4 (flag omitted) | 0.986 [0.9132215382015827, 1.305295652547795] | PASS |
| clip/scan-75pct | 47.205 / 73.245 | 46.983 / 51.438 | 4 / 4 (flag omitted) | 1.005 [0.9504166221671659, 1.3140744607334196] | PASS |
| whisper/speech-original | 197.305 / 219.735 | 170.295 / 191.003 | 8 / 4 (flag omitted) | 1.159 [1.1273659491535806, 1.1730561672480309] | PASS |
| whisper/speech-3sec | 184.109 / 211.369 | 159.095 / 175.372 | 8 / 4 (flag omitted) | 1.157 [1.0542355727330892, 1.351225108132177] | PASS |
| whisper/speech-double | 239.796 / 507.331 | 213.259 / 255.086 | 8 / 4 (flag omitted) | 1.124 [1.0282839662515695, 1.1998053575166172] | PASS |
| depth/scan | 268.560 / 362.322 | 334.630 / 404.982 | 12 / 4 (flag omitted) | 0.803 [0.7228689100114104, 1.00065783470525] | UNPROVEN |
| depth/math | 27.285 / 32.326 | 24.117 / 28.838 | 12 / 4 (flag omitted) | 1.131 [1.0698375233253647, 1.2908493961818883] | UNPROVEN |
| depth/scan-75pct | 236.546 / 307.301 | 310.297 / 362.747 | 12 / 4 (flag omitted) | 0.762 [0.694657049575521, 0.9621911844435538] | UNPROVEN |
| mobilenet/scan | 11.208 / 14.206 | 9.230 / 9.905 | 12 / 4 (flag omitted) | 1.214 [1.1310117141894775, 1.3472972730344641] | PASS |
| mobilenet/math | 3.609 / 5.563 | 1.177 / 2.029 | 12 / 4 (flag omitted) | 3.066 [2.762603282103512, 3.209773944225038] | PASS |
| mobilenet/scan-75pct | 7.871 / 9.033 | 5.722 / 6.720 | 12 / 4 (flag omitted) | 1.376 [1.344092440199548, 1.4451161923811255] | PASS |
| minilm/b1-s32 | 1.408 / 1.564 | 0.561 / 0.635 | 4 / 4 (flag omitted) | 2.508 [2.421035021191167, 2.566425657731248] | PASS |
| minilm/b1-s128 | 4.000 / 4.419 | 3.505 / 4.193 | 4 / 4 (flag omitted) | 1.141 [1.0739959970504582, 1.241971500054389] | PASS |
| minilm/b4-s32 | 4.102 / 5.352 | 4.653 / 5.071 | 4 / 4 (flag omitted) | 0.882 [0.8063810438348341, 1.1435726542422417] | PASS |
| minilm/b4-s128 | 13.338 / 15.202 | 6.791 / 7.723 | 4 / 4 (flag omitted) | 1.964 [1.7619756684853678, 2.19490761431935] | PASS |

Every native snapshot, failure, timing, startup/RSS metric, quality decision and hash is retained in JSON/native checkpoints. Valid-configuration metrics use the frozen runner; retained_measured_rounds also exposes invalid timed cells. No quality result filters timing collection.
