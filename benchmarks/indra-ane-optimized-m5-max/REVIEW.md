# Independent claims review

Read-only reviewer independently recomputed round medians, the paired bootstrap,
content/finite flags, source/binary and bundle checksums, hardware XML summaries,
and the trace-to-plan partition join. All agreed with the report: 1.434x warm
speedup, six exact quality cases, 1800 ANE predictions versus CPU0, 765 ANE-preferred
convolutions and no GPU placement. No blocking native runtime issue was found
for the pinned graphs.

Reporting corrections applied: quality/placement gate the speed verdict; quality
failures return an error after retaining every timing; external-storage wording
is scoped to FP32; CPU preparation's writable-cache requirement is disclosed.
Capture release timing is measured from recorder launch. The original capture
producer script is preserved as trace_indra_at_capture.py; hardware JSON contains
a clarifying timing note. These wording corrections do not alter measurements.
