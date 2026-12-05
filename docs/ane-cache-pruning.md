# Prepared-cache storage cleanup

Generic ONNX preparation can leave an original initializer unused after creating a converted alias. The cache writer removes only dense initializer entries with no proven reference. Public defaults/outputs, all node inputs and metadata associations remain intact; unsupported functions, nested scopes, sparse/quantization structures and ambiguous contracts retain their storage. Original model files, tensor arithmetic and CPU replay are unchanged.

The focused integration changes only `src/execution/cache.rs`; its existing source-based cache fingerprint separates new artifacts. The independently audited fixture establishes exact node/public-contract/remaining-tensor preservation. It does not establish faster warm inference, cold startup, compiler-cache hits, total filesystem savings, physical ANE execution or goal completion.

| Historical evidence | Result |
|---|---|
| Main baseline | bca11fac6bb820aea5258fa8ab4b22db7187c079 |
| Validated pruning source | b31049441a882b5ccfbcb5a57a0af035afa4f9cd159a73dff2cd0fa24d1cbf1e |
| Prepared logical bytes | 135545686 → 45301743 |
| Initializers | 189 → 102 |
| Saved complete-task cells / fixture checks | 10 / all PASS |

See [the retained measurements and limits](https://github.com/Mesh-LLM/onnx-plugin/blob/190d6c8afe6daadca2ce5608ab7f844f548c45c0/benchmarks/ane-cache-pruning/README.md) and [validation bindings](https://github.com/Mesh-LLM/onnx-plugin/blob/190d6c8afe6daadca2ce5608ab7f844f548c45c0/benchmarks/ane-cache-pruning/validation.json). The initial structural-parser failure remains retained beside its independent corrective appendix. Earlier CPU-control validation is historical evidence for the stated baseline, not a proof for any new head. Timings and quality remain independent; keep slower and failed-quality observations.
