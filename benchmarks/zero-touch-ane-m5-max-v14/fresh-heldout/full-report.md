# Fresh held-out graph-only supplement

Fresh model identities were reserved before candidate evaluation; the original publisher graphs are unchanged.
Graph-only named prebuilt inputs through extraction/copy of every original output. Input preparation and task postprocessing are excluded.
This graph-only supplement is never merged with the primary six-model complete-task aggregate.
Fixture decision agreement is not corpus accuracy or general task-quality noninferiority. Numeric drift is diagnostic; no tolerance is introduced.
Input images are existing normalized RGB fixture tensors, not an ImageNet accuracy corpus.
Shared compiled cache is separate per model and stage, initially empty; case/device/process reuse is documented. OS/global caches are not flushed.
Execution counters include warmups and timed Graph calls, including attempts/errors; retries may execute both paths. Counts are not device time.
ANE hardware attribution and qualified speed remain UNPROVEN until separate matched capture. No goal completion is declared.

| Supplement metric | Result |
|---|---|
| Observed equal-model CPU/ANE ratio | 1.8616 |
| Common paired-round interval | [1.6969660732922691, 1.8704626648528933] |
| Configuration-qualified ratio | 1.8616 |
| Fixture quality | PASS |
| Qualified speed / hardware attribution | UNPROVEN / UNPROVEN |
| Primary aggregate inclusion / goal complete | False / False |

| Model | Observed CPU/ANE ratio | Paired interval | Selection / ratio status | Fixture quality |
|---|---:|---|---|---|
| resnet50 | 1.1624 | [0.941127488234716, 1.172931354214539] | True / BOUND_GRAPH_TIMINGS | PASS |
| minilm-l12 | 2.9812 | [2.7254491291170626, 3.05983396500984] | True / BOUND_GRAPH_TIMINGS | PASS |

| Model/case | CPU warm median ms | Default ANE warm median ms | Observed ratio | Paired interval | Quality |
|---|---:|---:|---:|---|---|
| resnet50/scan | 16.2575 | 12.7475 | 1.2753 | [1.025994786407884, 1.3187731929856685] | PASS |
| resnet50/math | 16.9082 | 15.6079 | 1.0833 | [0.9075829349959552, 1.1280395355081452] | PASS |
| resnet50/scan-75pct | 17.8797 | 15.7269 | 1.1369 | [0.8951872744213466, 1.1569240817879523] | PASS |
| minilm-l12/b1-s32 | 8.2305 | 1.7246 | 4.7723 | [3.8082930369651713, 5.036857989764205] | PASS |
| minilm-l12/b1-s128 | 15.7084 | 7.1416 | 2.1996 | [1.91695877746554, 2.4462573543015727] | PASS |
| minilm-l12/b4-s32 | 16.1380 | 5.4842 | 2.9426 | [2.3890172028659538, 3.510179829155035] | PASS |
| minilm-l12/b4-s128 | 41.4923 | 16.2262 | 2.5571 | [2.3300993154140333, 2.6999267651918375] | PASS |

| Model/case/device | Measured processes | First plugin-empty load+first ms | Plugin-nonempty load+first median ms | Attempted / CPU routes / retries / recoveries |
|---|---:|---:|---:|---|
| resnet50/scan/cpu | 6 | 94.4217 | 150.5290 | 42 / 0 / 0 / 0 |
| resnet50/scan/ane | 6 | 1555.5005 | 567.9323 | 42 / 0 / 0 / 0 |
| resnet50/math/cpu | 6 | UNPROVEN | 141.5931 | 42 / 0 / 0 / 0 |
| resnet50/math/ane | 6 | UNPROVEN | 590.6851 | 42 / 0 / 0 / 0 |
| resnet50/scan-75pct/cpu | 6 | UNPROVEN | 146.1263 | 42 / 0 / 0 / 0 |
| resnet50/scan-75pct/ane | 6 | UNPROVEN | 581.3159 | 42 / 0 / 0 / 0 |
| minilm-l12/b1-s32/cpu | 6 | 68.7127 | 111.1892 | 42 / 0 / 0 / 0 |
| minilm-l12/b1-s32/ane | 6 | 1626.2033 | 624.3026 | 42 / 0 / 0 / 0 |
| minilm-l12/b1-s128/cpu | 6 | UNPROVEN | 126.0439 | 42 / 0 / 0 / 0 |
| minilm-l12/b1-s128/ane | 6 | UNPROVEN | 607.3221 | 42 / 0 / 0 / 0 |
| minilm-l12/b4-s32/cpu | 6 | UNPROVEN | 124.3594 | 42 / 0 / 0 / 0 |
| minilm-l12/b4-s32/ane | 6 | UNPROVEN | 583.6371 | 42 / 0 / 0 / 0 |
| minilm-l12/b4-s128/cpu | 6 | UNPROVEN | 144.5443 | 42 / 0 / 0 / 0 |
| minilm-l12/b4-s128/ane | 6 | UNPROVEN | 660.8028 | 42 / 0 / 0 / 0 |

| Tuning / A/A process | CPU workers | Observed warm median ms | Quality | Timing/configuration status and exact error |
|---|---:|---:|---|---|
| tune-cpu/resnet50/scan/r1 | 1 | 13.9490 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r1 | 1 | 13.8082 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r1 | 1 | 13.9608 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r1 | 2 | 11.2862 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r1 | 2 | 11.6579 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r1 | 2 | 14.9074 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r1 | 4 | 13.1516 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r1 | 4 | 10.6249 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r1 | 4 | 11.0846 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r1 | 8 | 10.3344 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r1 | 8 | 10.3994 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r1 | 8 | 10.1738 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r1 | 12 | 10.6312 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r1 | 12 | 10.4180 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r1 | 12 | 10.3315 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r1 | 18 | 19.5862 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r1 | 18 | 19.8202 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r1 | 18 | 20.4575 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r1 | 1 | 6.3401 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r1 | 1 | 50.2373 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r1 | 1 | 34.8806 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r1 | 1 | 185.7280 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r1 | 2 | 6.8211 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r1 | 2 | 26.4545 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r1 | 2 | 36.1830 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r1 | 2 | 166.5614 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r1 | 4 | 6.7455 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r1 | 4 | 23.3461 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r1 | 4 | 26.6513 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r1 | 4 | 141.0788 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r1 | 8 | 8.2800 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r1 | 8 | 39.3443 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r1 | 8 | 30.2171 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r1 | 8 | 124.5666 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r1 | 12 | 8.3845 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r1 | 12 | 26.6862 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r1 | 12 | 17.6432 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r1 | 12 | 38.8828 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r1 | 18 | 5.7233 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r1 | 18 | 10.9423 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r1 | 18 | 10.2616 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r1 | 18 | 27.8599 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r2 | 18 | 11.0524 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r2 | 18 | 11.1964 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r2 | 18 | 11.2535 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r2 | 12 | 10.7248 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r2 | 12 | 11.1717 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r2 | 12 | 10.7858 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r2 | 8 | 10.2190 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r2 | 8 | 11.3351 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r2 | 8 | 10.7311 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r2 | 4 | 10.9681 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r2 | 4 | 12.3815 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r2 | 4 | 11.4938 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r2 | 2 | 11.6648 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r2 | 2 | 15.3116 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r2 | 2 | 39.4737 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan/r2 | 1 | 24.4494 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/math/r2 | 1 | 25.7225 | PASS | measured; UNPROVEN; [] |
| tune-cpu/resnet50/scan-75pct/r2 | 1 | 22.5790 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r2 | 18 | 8.2279 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r2 | 18 | 15.5879 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r2 | 18 | 15.3560 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r2 | 18 | 42.6422 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r2 | 12 | 7.0652 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r2 | 12 | 15.0884 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r2 | 12 | 15.2891 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r2 | 12 | 40.0559 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r2 | 8 | 5.5743 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r2 | 8 | 15.2737 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r2 | 8 | 36.4703 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r2 | 8 | 92.2382 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r2 | 4 | 5.3205 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r2 | 4 | 16.0311 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r2 | 4 | 15.5388 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r2 | 4 | 48.0955 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r2 | 2 | 4.9674 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r2 | 2 | 16.3790 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r2 | 2 | 16.7348 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r2 | 2 | 57.4393 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s32/r2 | 1 | 4.3393 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b1-s128/r2 | 1 | 18.7196 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s32/r2 | 1 | 18.1730 | PASS | measured; UNPROVEN; [] |
| tune-cpu/minilm-l12/b4-s128/r2 | 1 | 75.7190 | PASS | measured; UNPROVEN; [] |
| aa/resnet50/scan/r1 | 8 | 17.5589 | PASS | measured; UNPROVEN; [] |
| aa/resnet50/math/r1 | 8 | 17.0992 | PASS | measured; UNPROVEN; [] |
| aa/resnet50/scan-75pct/r1 | 8 | 17.1482 | PASS | measured; UNPROVEN; [] |
| aa/minilm-l12/b1-s32/r1 | 18 | 9.1452 | PASS | measured; UNPROVEN; [] |
| aa/minilm-l12/b1-s128/r1 | 18 | 16.1666 | PASS | measured; UNPROVEN; [] |
| aa/minilm-l12/b4-s32/r1 | 18 | 14.3207 | PASS | measured; UNPROVEN; [] |
| aa/minilm-l12/b4-s128/r1 | 18 | 39.9195 | PASS | measured; UNPROVEN; [] |
| aa/resnet50/scan/r2 | 8 | 17.2915 | PASS | measured; UNPROVEN; [] |
| aa/resnet50/math/r2 | 8 | 15.4089 | PASS | measured; UNPROVEN; [] |
| aa/resnet50/scan-75pct/r2 | 8 | 18.0959 | PASS | measured; UNPROVEN; [] |
| aa/minilm-l12/b1-s32/r2 | 18 | 7.9628 | PASS | measured; UNPROVEN; [] |
| aa/minilm-l12/b1-s128/r2 | 18 | 15.6954 | PASS | measured; UNPROVEN; [] |
| aa/minilm-l12/b4-s32/r2 | 18 | 13.7785 | PASS | measured; UNPROVEN; [] |
| aa/minilm-l12/b4-s128/r2 | 18 | 38.6609 | PASS | measured; UNPROVEN; [] |

| Retained comparison process | CPU workers | Observed warm median ms | Quality | Timing status | Exact error / configuration errors |
|---|---:|---:|---|---|---|
| resnet50/scan/r1-cpu | 8 | 9.9440 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r2-cpu | 8 | 12.7985 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r3-cpu | 8 | 14.7497 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r4-cpu | 8 | 17.7653 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r5-cpu | 8 | 17.8175 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r6-cpu | 8 | 18.9430 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r1-ane | 4 | 11.0231 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r2-ane | 4 | 11.1432 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r3-ane | 4 | 11.1844 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r4-ane | 4 | 14.3106 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r5-ane | 4 | 15.6195 | PASS | measured | UNPROVEN; [] |
| resnet50/scan/r6-ane | 4 | 16.1599 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r1-cpu | 8 | 9.7480 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r2-cpu | 8 | 11.8052 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r3-cpu | 8 | 16.4405 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r4-cpu | 8 | 17.3759 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r5-cpu | 8 | 18.2195 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r6-cpu | 8 | 17.5707 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r1-ane | 4 | 11.5135 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r2-ane | 4 | 12.2343 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r3-ane | 4 | 15.5066 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r4-ane | 4 | 15.8424 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r5-ane | 4 | 15.8854 | PASS | measured | UNPROVEN; [] |
| resnet50/math/r6-ane | 4 | 15.7092 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r1-cpu | 8 | 9.3935 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r2-cpu | 8 | 11.5973 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r3-cpu | 8 | 18.1526 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r4-cpu | 8 | 18.3355 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r5-cpu | 8 | 17.7215 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r6-cpu | 8 | 18.0378 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r1-ane | 4 | 11.2703 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r2-ane | 4 | 12.1783 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r3-ane | 4 | 15.7286 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r4-ane | 4 | 15.7990 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r5-ane | 4 | 15.7253 | PASS | measured | UNPROVEN; [] |
| resnet50/scan-75pct/r6-ane | 4 | 15.7399 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r1-cpu | 18 | 4.9098 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r2-cpu | 18 | 6.7307 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r3-cpu | 18 | 8.1489 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r4-cpu | 18 | 8.3121 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r5-cpu | 18 | 8.6262 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r6-cpu | 18 | 8.4455 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r1-ane | 4 | 1.0524 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r2-ane | 4 | 1.3363 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r3-ane | 4 | 2.3984 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r4-ane | 4 | 1.8811 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r5-ane | 4 | 1.7118 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s32/r6-ane | 4 | 1.7375 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r1-cpu | 18 | 10.7448 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r2-cpu | 18 | 11.9533 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r3-cpu | 18 | 16.2628 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r4-cpu | 18 | 16.4850 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r5-cpu | 18 | 15.6993 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r6-cpu | 18 | 15.7176 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r1-ane | 4 | 3.8011 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r2-ane | 4 | 5.9514 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r3-ane | 4 | 7.0089 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r4-ane | 4 | 7.4081 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r5-ane | 4 | 7.2743 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b1-s128/r6-ane | 4 | 8.9903 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r1-cpu | 18 | 10.3128 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r2-cpu | 18 | 13.7646 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r3-cpu | 18 | 16.1205 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r4-cpu | 18 | 16.2637 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r5-cpu | 18 | 16.2733 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r6-cpu | 18 | 16.1555 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r1-ane | 4 | 3.3376 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r2-ane | 4 | 3.9213 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r3-ane | 4 | 7.1527 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r4-ane | 4 | 5.5265 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r5-ane | 4 | 5.4419 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s32/r6-ane | 4 | 6.3429 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r1-cpu | 18 | 25.2595 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r2-cpu | 18 | 32.7982 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r3-cpu | 18 | 42.2470 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r4-cpu | 18 | 42.2148 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r5-cpu | 18 | 41.2592 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r6-cpu | 18 | 41.7254 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r1-ane | 4 | 11.4209 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r2-ane | 4 | 13.4955 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r3-ane | 4 | 15.6357 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r4-ane | 4 | 16.8167 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r5-ane | 4 | 17.0628 | PASS | measured | UNPROVEN; [] |
| minilm-l12/b4-s128/r6-ane | 4 | 17.0707 | PASS | measured | UNPROVEN; [] |

In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".

