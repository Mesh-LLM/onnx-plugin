# Read-only placement closure and negative results

This appendix reuses the exact registered collector and pure assessment helper. It launches no inspector, inference, compiler, recorder or subprocess. Original registrations, raw inspections, failed reporting attempt and prior summaries remain unchanged. Preparation validation is AST/source-only; imports and synthetic tests are PENDING.

| Result field | Meaning |
|---|---|
| `audit_integrity: PASS` / `verdict: PASS` | Complete sealed evidence recomputes consistently and all before/after inventory checks hold |
| `placement_qualification: UNPROVEN` | At least one real Boolean static placement gate is false; integrity PASS cannot promote it |
| Hardware / speed / task quality / internal CPU time | Independently UNPROVEN |
| Per-case coverage | Exact registered suite; no missing, duplicate, extra, failed or partial inspection checkpoints |
| Static contract | Exact seven Boolean gates, including retained false values |
| Integrity contract | Separate exact seven assessment-integrity gates, all true |
| Original report failure | Immutable collect-attempt log bound by bytes and SHA; never overwritten |
| Summary correction | Separate checkpoint-derived JSON; canonical JSON comparison handles tuple/list serialization identity only |
| Inspection repeat | None |

The original collector's report used Python equality for recomputed tuples against stored JSON lists. This appendix compares canonical JSON encodings while retaining all values and ordering. A changed value, missing operation, renamed path, nonboolean check, mismatched raw assessment or false integrity gate still fails the audit. It preserves negative static gates and validates their corresponding UNPROVEN placement verdict. In particular, audit integrity PASS must never be treated as qualified placement or complete-suite success.

Before recomputation it checks every original CPU/ANE diagnostic and placement inventory, each complete inspection checkpoint and raw output, and every compiled model/path inventory. Each case is also checked immediately before and after its pure assessment. A final full-suite snapshot catches late changes after an earlier case was processed. Sources, binaries, tools, interpreter, environment, original summary, registration and report/failure fingerprints are checked on both sides. No bound source or model is imported as a device program; only the hash-bound collector's Python helpers are loaded.

If `--summary` is omitted, the appendix reconstructs a separate `corrected-summary.json` from all sealed checkpoints, binds the exact original error log, and revalidates every assessment against its raw output. Inspector elapsed times and all negative outcomes remain in that summary. The audit table lists every case and any false static gates. Known anticipated CPU/ANE plan-operation inventories and unassigned inventories remain separate and are not device times, percentages or proof of individual operation execution.

`verify_audit_artifact(path)` returns a dict with `verdict == audit_integrity == "PASS"` only if its own integrity hash, every explicit fingerprint, all original/compiled/inspection inventory seals, case/path coverage and live runtime source inventory remain unchanged. It also returns the separate `placement_qualification`. Mutations raise `AuditError`. It calls no device tool and imports no registered helper. Callers seeking qualified placement must additionally require `placement_qualification == "BOUND_PARTIAL_PLACEMENT"`; a negative closure must never produce the all-suite qualified-summary binding.

Use the original registered interpreter/environment, after the device owner permits read-only validation. These commands were not run during preparation:

```sh
python3 -m unittest discover -s build/zero-touch-ane/placement-usage-final-audit-proposed -p test_audit_placement_usage.py -v
python3 build/zero-touch-ane/placement-usage-final-audit-proposed/audit_placement_usage.py --out build/zero-touch-ane/v14-placement-usage-final-audit
```

The second command defaults to the registered collector/output and the original failed collect-attempt log. A successful existing immutable summary can instead be provided through `--summary PATH`. Every audit output must be new and outside the original evidence/source/cache directories. The appendix writes an immutable `audit.json`/integrity sidecar, an audit table, and a separate corrected summary when needed; it never repairs an old file in place.

| Source artifact | Purpose |
|---|---|
| `audit_placement_usage.py` | Closure producer and reusable hash/inventory verifier |
| `test_audit_placement_usage.py` | Pure synthetic mutation/protocol/negative-outcome/serialization rejection tests; native Popen forbidden |
| `source-provenance.json` | Exact registered collector/source identities and initial report failure |
| `source-validation.json` | AST/source audit and PENDING executable status |
| `proposal-manifest.json` | Final source/test/documentation hashes |

In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".
