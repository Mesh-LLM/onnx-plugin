# Review status

An independent read-only patch review found no concrete runtime correctness, original-snapshot cache, public API or finite-replay blocker to a draft PR. It identified misleading target wording in the report generator. The generator now records performance target FAIL separately from incomplete hardware and quality qualification. The historical reports are retained unchanged; the package README states their failed target explicitly.

The runtime checkpoint is `9958ce6`. Recorded local default/Core ML tests, clippy and builds passed; exact command outputs are in [checks](checks/). Real Core ML overflow recovery and arbitrary-name generic API checks passed on the local Mac. Cross-platform CI is still required.

This patch does not satisfy the active performance goal. The original tuned result and the default-settings confirmation both miss the target; default depth regresses. Matched physical hardware evidence and quantified execution fallback remain incomplete for this candidate. The independent blinded tuned-depth supplement establishes fixture structural agreement only. Full raw native outputs remain local and hashed, not included in this package.

Subsequent optimization candidates run separately in isolated source copies. Their outcomes cannot be substituted into these registered comparisons.

Large JSON records and exact check logs use lossless gzip compression. Decompress them to inspect the original bytes; checksums include both stored and uncompressed identities.
