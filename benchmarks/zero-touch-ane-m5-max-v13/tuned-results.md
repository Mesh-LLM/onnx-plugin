# Zero-touch ONNX CPU / ANE comparison

Complete native task timings; original pinned FP32 bundles, generic mixed precision on ANE. Hardware proof is pending. All six models and every registered case remain in the report.

| Model | CPU case GM ms | ANE case GM ms | CPU/ANE [95% CI] | Task quality | Hardware |
|---|---:|---:|---|---|---|
| indra | 114.38 | 88.17 | 1.30× [1.25, 1.37] | PASS | PENDING |
| clip | 46.27 | 48.41 | 0.96× [0.94, 1.80] | PASS | PENDING |
| whisper | 192.69 | 170.48 | 1.13× [1.08, 1.18] | PASS | PENDING |
| depth | 112.10 | 102.54 | 1.09× [1.07, 1.39] | UNPROVEN | PENDING |
| mobilenet | 6.77 | 3.79 | 1.79× [1.76, 1.90] | PASS | PENDING |
| minilm | 4.04 | 2.72 | 1.49× [1.46, 1.61] | PASS | PENDING |

| Suite metric | Result |
|---|---|
| Equal-model geometric mean CPU/ANE | 1.264× |

Speed claim: UNPROVEN until task quality and separately collected, matched ANE hardware evidence qualify the exact configuration.

Full per-case p95, startup, RSS, thread/default tracks, quality diagnostics and failures: `20261129T025749.620295Z.json`.

| Model / case | CPU median / p95 ms | ANE median / p95 ms | Threads CPU / ANE | Process peak RSS MiB CPU / ANE | Task quality |
|---|---:|---:|---|---:|---|
| indra / scan | 171.94 / 323.45 | 150.08 / 245.68 | 8 / 8 | 516.37 / 1004.55 | PASS |
| indra / math | 11.78 / 18.72 | 5.39 / 7.85 | 8 / 8 | 201.93 / 160.05 | PASS |
| indra / scan-75pct | 176.89 / 303.71 | 142.63 / 223.59 | 8 / 8 | 489.16 / 1012.95 | PASS |
| indra / scan-125pct | 205.91 / 584.39 | 164.68 / 268.14 | 8 / 8 | 541.66 / 1090.87 | PASS |
| indra / scan-90deg | 174.35 / 478.87 | 161.67 / 255.18 | 8 / 8 | 515.85 / 1007.07 | PASS |
| indra / scan-180deg | 173.99 / 347.38 | 152.82 / 436.17 | 8 / 8 | 515.61 / 1003.77 | PASS |
| clip / scan | 51.01 / 172.24 | 53.33 / 57.04 | 4 / 8 | 982.04 / 2298.85 | PASS |
| clip / math | 41.25 / 82.43 | 43.14 / 48.99 | 4 / 8 | 968.63 / 2291.38 | PASS |
| clip / scan-75pct | 47.08 / 162.48 | 49.30 / 57.84 | 4 / 8 | 983.02 / 2294.23 | PASS |
| whisper / speech-original | 189.76 / 284.25 | 166.32 / 180.52 | 8 / 12 | 808.16 / 774.72 | PASS |
| whisper / speech-3sec | 170.36 / 194.74 | 148.86 / 224.44 | 8 / 12 | 807.04 / 774.76 | PASS |
| whisper / speech-double | 221.31 / 318.87 | 200.14 / 232.90 | 8 / 12 | 809.17 / 775.10 | PASS |
| depth / scan | 231.05 / 850.04 | 218.41 / 892.94 | 12 / 8 | 1436.66 / 1135.46 | UNPROVEN |
| depth / math | 25.87 / 82.88 | 23.25 / 53.42 | 12 / 8 | 267.41 / 668.92 | UNPROVEN |
| depth / scan-75pct | 235.65 / 1077.50 | 212.28 / 640.01 | 12 / 8 | 1436.77 / 1123.03 | UNPROVEN |
| mobilenet / scan | 11.07 / 15.93 | 8.68 / 9.51 | 12 / 12 | 108.46 / 128.16 | PASS |
| mobilenet / math | 3.61 / 4.15 | 1.17 / 1.23 | 12 / 12 | 90.21 / 121.10 | PASS |
| mobilenet / scan-75pct | 7.76 / 8.21 | 5.38 / 5.63 | 12 / 12 | 91.57 / 127.12 | PASS |
| minilm / b1-s32 | 1.45 / 1.61 | 0.55 / 0.63 | 4 / 12 | 190.47 / 535.23 | PASS |
| minilm / b1-s128 | 3.85 / 7.20 | 3.43 / 4.66 | 4 / 12 | 197.65 / 527.60 | PASS |
| minilm / b4-s32 | 3.92 / 4.12 | 4.60 / 5.18 | 4 / 12 | 197.76 / 523.51 | PASS |
| minilm / b4-s128 | 12.20 / 13.30 | 6.35 / 6.89 | 4 / 12 | 238.02 / 584.67 | PASS |

Startup is load + first complete request, in seconds. First comparison process uses its case's initially empty plugin cache; OS/global caches are not flushed.

| Model / case | CPU first / later cached median s | ANE first / later cached median s |
|---|---:|---:|
| indra / scan | 0.40 / 0.26 | 25.39 / 1.48 |
| indra / math | 0.15 / 0.08 | 3.42 / 0.37 |
| indra / scan-75pct | 0.38 / 0.25 | 23.58 / 1.51 |
| indra / scan-125pct | 0.46 / 0.27 | 24.44 / 1.60 |
| indra / scan-90deg | 0.45 / 0.26 | 21.80 / 1.50 |
| indra / scan-180deg | 0.39 / 0.26 | 24.61 / 1.52 |
| clip / scan | 0.81 / 0.34 | 20.01 / 1.60 |
| clip / math | 0.59 / 0.34 | 25.62 / 1.62 |
| clip / scan-75pct | 0.90 / 0.35 | 23.91 / 1.63 |
| whisper / speech-original | 0.81 / 0.44 | 2.08 / 0.67 |
| whisper / speech-3sec | 0.42 / 0.41 | 2.29 / 0.66 |
| whisper / speech-double | 0.68 / 0.47 | 2.01 / 0.70 |
| depth / scan | 0.50 / 0.35 | 37.20 / 1.14 |
| depth / math | 0.24 / 0.08 | 9.04 / 0.70 |
| depth / scan-75pct | 1.10 / 0.33 | 29.97 / 1.13 |
| mobilenet / scan | 0.04 / 0.03 | 0.45 / 0.11 |
| mobilenet / math | 0.02 / 0.02 | 0.37 / 0.11 |
| mobilenet / scan-75pct | 0.02 / 0.02 | 0.38 / 0.10 |
| minilm / b1-s32 | 0.05 / 0.05 | 0.83 / 0.27 |
| minilm / b1-s128 | 0.05 / 0.05 | 1.55 / 0.29 |
| minilm / b4-s32 | 0.05 / 0.05 | 1.57 / 0.29 |
| minilm / b4-s128 | 0.06 / 0.06 | 1.81 / 0.29 |
