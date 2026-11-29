# Failed generic projection-coalescing screen

The candidate remains isolated and unintegrated. The captured smallest-input ANE hypothesis failed: the matched ANE-requested workload had no observed NE predictions. The full generic actual-ANE goal remains incomplete.

| Scope and evidence | Result |
|---|---|
| Runtime source | `48b1b4c183a7e0578c64ffea28cc8dcb22131245e1780e48b23e02aa204096e3` |
| Candidate executable | `3f60f34ac04f39feda5a6130c6f925802853e312a7a63c0ac6240bfc74bf4cb8` |
| Validation | 160 library tests passed; 19 ignored; clippy and release build passed |
| Timing screen | 8 CPU A/A controls + 40 comparison cells; 2 warmups and 5 timed samples per process |
| Fixture quality | All 48 pilot records and both hardware records PASS; every initial/changed snapshot retained |
| Cross-batch/padding fixture checks | PASS for all 5 variants |
| Hardware | CPU 0 NE intervals; ANE 0 NE intervals; fully gated ANE predictions 0 |
| Exact timing-cache plan | 1 model; 1,098 operations; CPU preferred 398; usage unavailable 700; ANE preferred 0 |
| Plan operators | Conv 24; channel Slice 18 |
| Qualified speed / physical screen / full goal | UNPROVEN / UNPROVEN / incomplete |

The table uses milliseconds and the median of the two process medians. All scheduled variants and cases remain present. “ANE” identifies the request, not verified device execution. Instrumented timings are excluded.

| Case | Parent CPU4 | Parent ANE default4 | Failed Conv | Corridor | Coalesced | Fixture quality |
|---|---:|---:|---:|---:|---:|---|
| b1-s32 | 1.530125000 | 0.576937500 | 0.628875000 | 0.556687500 | 0.558250000 | PASS |
| b1-s128 | 4.131333500 | 2.090271000 | 3.262104500 | 3.276187500 | 3.365062000 | PASS |
| b4-s32 | 3.993312500 | 2.045291500 | 3.517416500 | 1.973375500 | 3.205979500 | PASS |
| b4-s128 | 12.995229000 | 6.223562500 | 6.349188000 | 6.267208000 | 6.176979000 | PASS |

| Controller attempt | Retained outcome |
|---|---|
| Initial hardware controller | "[Errno 2] No such file or directory: '/Users/jdumay/code/onnx-plugin/build/zero-touch-ane/experiments/generic-projection-coalescing/pilot-controller-state.json'" |
| Explicit second controller | finished; return code 0 |

The initial controller failed before native capture because its pilot-state file did not yet exist. Its launch, driver, log and terminal failure remain beside the separately launched successful attempt. No initial failure is replaced or presented as a quality-based timing omission.

The CPU worker setting is inherited for a short pilot, without fresh tuning or a full-suite speed proof. Caches start empty per variant/case and are shared across rounds; CPU A/A shares its CPU comparison cache. OS caches are not flushed. Quality is fixed-fixture decision agreement, not corpus accuracy or general noninferiority.

Raw XML, recorded clock metadata and seals remain exact. Historical ns filesystem mtimes are recorded in the seals; Git checkout does not preserve them. Wall-clock alignment assumes an unchanged host clock. System-wide intervals lack PID attribution, and recorder launch is not instrument-readiness confirmation. Full executed-provider/modelID joins are UNPROVEN. Compute-plan preferences describe anticipated placement; unavailable usage is unassigned, not CPU, ANE, zero cost or evidence of non-execution. Operation counts are not device time.

The source proposal and its unformatted inventory are historical. The formatted validation registration is authoritative for the executed source; candidate-formatted.patch and the reviewed Rust files are included without byte or EOF normalization. Original models and inputs remain unchanged.

All local driver and support scripts are included. external-references.json lists registered source, frozen helpers, binding checkers, interpreters, tools, models, inputs, binaries and cache files that were not copied; these are local dependencies, not a claim that the archive is standalone. Full raw timing tensor payloads are fingerprinted but remain local. Both complete instrumented engine outputs are archived as deterministic gzip with decompressed hashes. Binary traces, executables and compiler caches remain local. The parent evidence-index checksum update is separate.

In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".
