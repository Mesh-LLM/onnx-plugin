# Independent claims review

A read-only reviewer independently checked all 48 decompressed round outputs,
source and executable hashes, round medians, quality comparisons, numerical
errors and all four paired bootstrap intervals. It rejoined ORT traces to every
compute plan and verified provider totals, trace/plan hashes, GPU exclusion and
absence of unmatched partitions. All eight hardware XML summaries match their
JSON and the registered executable, fixtures and CPU thread settings. All 26
current model assets match registered sizes and hashes.

The reviewer found no native-code or measurement blocker after these fixes:
original CPU memory-pattern behavior is preserved; external paths are confined;
diagnostic compiled caches include content identity. Collector asset checks,
renderer source/executable-integrity guards and matching capture-mode checks
were added. The initial noisy CLIP control and timed-out capture remain visible.

Indra is the only qualified warm-latency improvement under the strict declared
output policy. Whisper regresses. CLIP/depth numerical differences are retained
with unqualified timing results rather than relabelled as approved accuracy.
