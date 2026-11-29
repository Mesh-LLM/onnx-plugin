# Integrated generic candidate validation

The candidate adds validated contrib attention/skip normalization lowering,
explicit precision obligations, independent Softmax dtype inference, and a
shared request-owned FFT workspace. Original model artifacts remain unchanged.
Both CPU and ANE use the same audio frontend. No final speedup is claimed here.

| Check | Result |
|---|---|
| Formatting, default/Core ML tests and clippy, default/release builds | PASS |
| Precision and bitwise audio oracle checks | PASS |
| Fixed-suite/default proof protocol checks | PASS |
| Evidence collector synthetic integrity checks | PASS after fixture path correction |
| Exact integrated task quality / timing | Pending |
| Physical ANE / CPU routing / independent depth review | Pending |

`manifest.json` binds compressed and decompressed logs. Initial failed checks
remain included with their corrections. The first collector mock run rejected
its noncanonical macOS fixture path before reaching downstream tests; only the
fixture was corrected. Production path validation remains intact.

The earlier V13 comparison remains the latest completed CPU-versus-ANE proof.
Its missed targets are retained in `../zero-touch-ane-m5-max-v13/`.
