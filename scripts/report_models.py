#!/usr/bin/env python3
"""Render native CPU/ANE task metrics and independent placement/hardware evidence."""
import argparse
import json
import math
from pathlib import Path
import statistics

TASKS = ("indra", "clip", "whisper", "depth")
NAMES = {"indra": "Indra OCR", "clip": "CLIP ViT-B/32", "whisper": "Whisper Tiny", "depth": "Depth Anything V2 Small"}


def read_optional(path):
    try:
        return json.loads(path.read_text()), None
    except (OSError, ValueError) as error:
        return None, f"{path.name}: {error.__class__.__name__}"


def number(value, digits=1):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f"{value:,.{digits}f}"
    return "—"


def pair(cpu, ane, key, scale=1, digits=1):
    values = [row.get(key) for row in (cpu, ane)]
    return " / ".join(number(value / scale if isinstance(value, (int, float)) else None, digits) for value in values)


def prediction_count(report):
    """Prefer the public table; internal can be a duplicate, so never sum them."""
    if not isinstance(report, dict):
        return None
    schemas = report.get("schemas", {})
    table = schemas.get("ane-hw-intervals")
    if table is None:
        table = schemas.get("ane-hw-intervals-internal")
    if not isinstance(table, dict):
        return None
    value = table.get("prediction_intervals")
    return value if isinstance(value, int) and value >= 0 else None


def evidence(task, directory, plan, configurations):
    placement, placement_error = read_optional(directory / task / "placement-summary.json")
    reports = {}
    errors = []
    for device in ("cpu", "ane"):
        reports[device], error = read_optional(directory / task / f"hardware-{device}" / "hardware-summary.json")
        if error:
            errors.append(f"{device} {error}")
    if placement_error:
        errors.append(placement_error)
    counts = {device: prediction_count(report) for device, report in reports.items()}
    result = {"counts": counts, "classification": "PENDING", "notes": errors}
    if placement is None or any(value is None for value in counts.values()):
        return result
    expected_binary = plan.get("binary_sha256")
    if not expected_binary:
        result["notes"].append("registered executable hash is unavailable")
        return result
    invalid = []
    for device, report in reports.items():
        if report.get("task") != task or report.get("device") != device:
            invalid.append(f"{device} task/device mismatch")
        if expected_binary and report.get("binary_sha256") != expected_binary:
            invalid.append(f"{device} executable mismatch")
        for fixture in ("image_sha256", "audio_sha256"):
            if plan.get(fixture) and report.get(fixture) != plan[fixture]:
                invalid.append(f"{device} {fixture} mismatch")
        threads = configurations.get(device, {}).get("cpu_threads")
        if threads is not None and report.get("cpu_threads") != threads:
            invalid.append(f"{device} CPU thread mismatch")
    modes = [reports[device].get("recording_mode", "coreml") for device in ("cpu", "ane")]
    if modes[0] != modes[1]:
        invalid.append("CPU/ANE recording mode mismatch")
    preferred = placement.get("executed_preferred_device_counts", {})
    placement_valid = (
        placement.get("task") == task
        and placement.get("binary_sha256") == expected_binary
        and placement.get("cpu_only") is True
        and bool(placement.get("executed_coreml_partitions"))
        and preferred.get("ane", 0) > 0
        and placement.get("gpu_ops") == 0
        and placement.get("unexpected_providers") == []
        and not placement.get("unmatched_executed_partitions")
        and placement.get("join_pass", True)
    )
    if invalid:
        result["classification"] = "ambiguous"
        result["notes"].extend(invalid)
    elif counts["cpu"] > 0:
        result["classification"] = "ambiguous"
        result["notes"].append("CPU control contains system-wide ANE prediction activity")
    elif counts["ane"] == 0:
        result["classification"] = "none observed"
    elif not placement_valid:
        result["classification"] = "ambiguous"
        result["notes"].append("hardware activity lacks a clean joined ANE-preferred execution plan")
    else:
        result["classification"] = "observed"
    return result


def quality_details(task, rows):
    ane_rows = [row for row in rows if row.get("device") == "ane"]
    if not ane_rows:
        return "No ANE quality comparison available."
    if task == "clip":
        ordered = all(row.get("label_order_exact") is True for row in ane_rows)
        errors = [row.get("score_errors", {}).get("max_abs") for row in ane_rows]
        errors = [value for value in errors if isinstance(value, (int, float))]
        return f"Ordered labels {'match' if ordered else 'differ'}; worst absolute score difference {number(max(errors) if errors else None, 6)}."
    if task == "depth":
        structure = all(row.get("structure_exact") is True for row in ane_rows)
        errors = [row.get("value_errors", {}).get("range_normalized_rmse") for row in ane_rows]
        errors = [value for value in errors if isinstance(value, (int, float))]
        absolute = [row.get("value_errors", {}).get("max_abs") for row in ane_rows]
        absolute = [value for value in absolute if isinstance(value, (int, float))]
        return f"Dimensions/units {'match' if structure else 'differ'}; worst range-normalized RMSE {number(max(errors) if errors else None, 6)}; worst absolute value difference {number(max(absolute) if absolute else None, 6)}."
    if task == "whisper":
        exact = all(all(row.get(field) is True for field in ("text_exact", "language_exact", "generated_tokens_exact")) for row in ane_rows)
        return f"Complete text, language and generated-token count {'match exactly' if exact else 'differ'}."
    return "Exact complete page text, Markdown, ordered lines, block kinds and orientation are required."


def first_use(config):
    values = config.get("fresh_process_load_plus_first_ms", [])
    if not values:
        return "—"
    cached = statistics.median(values[1:]) if len(values) > 1 else None
    return f"{number(values[0] / 1000, 3)} / {number(cached / 1000 if cached is not None else None, 3)}"


def verdict(row, proof, integrity=True):
    if not integrity:
        return "UNQUALIFIED: source/executable integrity failed; timings remain diagnostic."
    if row.get("status") != "measured":
        return "INCOMPLETE: failed configurations retain their exact errors and any runnable timings."
    if not row.get("quality_exact"):
        return "Unqualified under the exact-output contract; timing differences remain diagnostic."
    if proof["classification"] != "observed":
        return "UNPROVEN ANE attribution; timing differences remain diagnostic."
    ci = row.get("paired_round_bootstrap_ci95", [])
    if len(ci) != 2:
        return "UNPROVEN timing comparison: paired-round interval unavailable."
    if ci[0] > 1.02:
        return "PASS: warm latency improved for the declared fixture with exact outputs and corroborated ANE activity."
    if ci[1] < 1 / 1.02:
        return "Regressed: warm latency is slower despite exact outputs and corroborated ANE activity."
    return "Inconclusive: paired-round interval does not establish the registered practical latency improvement."


def render(comparison, evidence_dir):
    summary = json.loads((comparison / "summary.json").read_text())
    plan, _ = read_optional(comparison / "plan.json")
    plan = plan or {}
    models = summary.get("models", {})
    integrity = summary.get("binary_unchanged") is True and summary.get("sources_unchanged") is True
    lines = [
        "# Native ONNX CPU / ANE comparison", "",
        "All latency numbers below are **engine-timed complete native requests**, not HTTP/client latency. “ANE requested” permits CPU fallback; hardware evidence is reported separately. Ratios are CPU median / ANE-requested median, so values above one favor the ANE-requested path.", "",
        "| Model | CPU threads CPU / ANE | CPU p50 / p95 ms | ANE requested p50 / p95 ms | CPU / ANE ratio [95% CI] | Peak RSS MiB CPU / ANE | Strict quality | ANE predictions CPU / ANE | Hardware |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    if not integrity:
        lines[2:2] = ["**UNQUALIFIED RUN:** source/executable integrity was not established; all timing values below remain diagnostic.", ""]
    proofs = {}
    for task in TASKS:
        row = models.get(task)
        if row is None:
            lines.append(f"| {NAMES[task]} | — | — | — | — | — | NOT RUN | — | PENDING |")
            continue
        configurations = row.get("configurations", {})
        cpu, ane = (configurations.get(device, {}) for device in ("cpu", "ane"))
        proofs[task] = evidence(task, evidence_dir, plan, configurations)
        proof = proofs[task]
        interval = row.get("paired_round_bootstrap_ci95", [])
        ratio = number(row.get("cpu_over_ane_ratio"), 2)
        if len(interval) == 2:
            ratio += f" [{number(interval[0], 2)}–{number(interval[1], 2)}]"
        quality = "PASS" if row.get("quality_exact") else "FAIL (exact)"
        if row.get("status") != "measured":
            quality = "INCOMPLETE"
        latency = lambda config: f"{number(config.get('median_ms'))} / {number(config.get('pooled_p95_ms'))}"
        counts = " / ".join(str(proof["counts"][device]) if proof["counts"][device] is not None else "—" for device in ("cpu", "ane"))
        lines.append(f"| {NAMES[task]} | {pair(cpu, ane, 'cpu_threads', digits=0)} | {latency(cpu)} | {latency(ane)} | {ratio} | {pair(cpu, ane, 'median_peak_rss_bytes', scale=1024**2, digits=0)} | {quality} | {counts} | {proof['classification']} |")
    lines.extend([
        "", "p50 is the median of round medians; p95 pools the measured requests and is descriptive. The 95% interval resamples paired rounds, not individual requests. Peak RSS is the median process high-water mark across rounds, including loading/warmup and harness allocations; it excludes memory in external Core ML services and does not represent whole-device RAM.", "",
        "## First-use cost and sequential rate", "",
        "| Model | CPU load + first request s: first / cached | ANE load + first request s: first / cached | Sequential requests/s CPU / ANE | Whisper RTF CPU / ANE |",
        "|---|---:|---:|---:|---:|",
    ])
    for task in TASKS:
        row = models.get(task)
        if row is None:
            lines.append(f"| {NAMES[task]} | — | — | — | — |")
            continue
        cpu, ane = (row.get("configurations", {}).get(device, {}) for device in ("cpu", "ane"))
        rtf = pair(cpu, ane, "real_time_factor", digits=4) if task == "whisper" else "—"
        lines.append(f"| {NAMES[task]} | {first_use(cpu)} | {first_use(ane)} | {pair(cpu, ane, 'sequential_requests_per_second', digits=2)} | {rtf} |")
    lines.extend([
        "", "“First” is the first registered process; “cached” is the median of subsequent fresh-process observations. These include session loading and the first request, rather than only warm inference. They are empty-plugin-cache measurements only when the run plan established a dedicated empty cache; OS and global compiler caches are not flushed. Requests/s is 1000 / warm median milliseconds for sequential requests, not concurrent serving capacity. Whisper RTF is complete transcription latency / audio duration, with lower values better.", "",
        "## Quality and claim qualification", "",
    ])
    for task in TASKS:
        row = models.get(task)
        if row is None:
            lines.append(f"- **{NAMES[task]}:** NOT RUN.")
            continue
        proof = proofs[task]
        lines.append(f"- **{NAMES[task]}:** {quality_details(task, row.get('quality_comparisons', []))} {verdict(row, proof, integrity)}")
        if proof["notes"]:
            lines.append(f"  Evidence notes: {'; '.join(proof['notes'])}.")
    lines.extend([
        "", "Numeric agreement is descriptive: matching label order or a small depth error does not turn an exact-output failure into an approved tolerance. Changed-output candidates and slower candidates retain their measured timings.", "",
        "## Boundaries and limitations", "",
        "- Inputs, model artifacts, thread settings, source and executable hashes, round order and quality policy are registered in `plan.json`; per-process JSON and logs preserve raw results and failures.",
        "- File reads and image decoding are excluded. Whisper WAV decoding and feature extraction are included in its complete transcription timer. Session loading is reported separately. Snapshot construction and JSON serialization are excluded.",
        "- The same original FP32 model assets are used for both paths. Indra uses its adapter-specific FP16 recognition policy; generic Core ML can use lower precision internally. This is a disclosed precision trade-off, not a bitwise arithmetic-equivalence claim.",
        "- One fixture per task is a regression/measurement workload, not an OCR, classification, speech or depth-accuracy corpus. Local desktop load and clocks are uncontrolled.",
        "- Hardware counts come from separate post-warmup system-wide captures. The public ANE table is used when available; its internal counterpart is only a fallback, never added to it. A zero-count CPU control plus ANE predictions and joined ANE-preferred executed partitions corroborate activity; this is not process-exclusive utilization telemetry.",
        "- Missing evidence is PENDING/UNPROVEN. ANE-requested configuration alone, Core ML provider execution, or a favorable timing ratio cannot qualify an ANE speedup.",
        "", "This report is generated from the retained native summaries and separate evidence by `scripts/report_models.py`.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(args.comparison, args.evidence))


if __name__ == "__main__":
    main()
