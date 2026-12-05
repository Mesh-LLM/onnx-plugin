#!/usr/bin/env python3
"""Prospective fixture task checks from docs/ane-zero-touch-protocol.md.

Numeric errors are diagnostics. These small regression fixtures do not establish
general task accuracy. Depth additionally requires independent structural review.
"""
import argparse
import json
import math
from pathlib import Path

from benchmark_models import numeric_errors


def words(value):
    return "".join(c.lower() if c.isalnum() else " " for c in value).split()


def depth_regions(content):
    width, height, values = content["width"], content["height"], content["values"]
    if width < 4 or height < 4 or len(values) != width * height:
        raise ValueError("depth map cannot supply the registered complete region grid")
    return [math.fsum(values[y * width + x]
                     for y in range(j * height // 4, (j + 1) * height // 4)
                     for x in range(i * width // 4, (i + 1) * width // 4)) /
            (((j + 1) * height // 4 - j * height // 4) *
             ((i + 1) * width // 4 - i * width // 4))
            for j in range(4) for i in range(4)]


def page_fields(content):
    page = content.get("page")
    if not isinstance(page, dict) or not all(key in page for key in
            ("page_index", "rotation", "vertical", "text", "markdown", "source", "lines", "blocks")):
        raise ValueError("complete OCR Page snapshot missing")
    for name in ("lines", "blocks"):
        if not isinstance(page[name], list):
            raise ValueError(f"OCR {name} snapshot missing")
        for value in page[name]:
            if not isinstance(value.get("text"), str):
                raise ValueError(f"OCR {name} text missing")
            box = value.get("bbox")
            if not isinstance(box, list) or len(box) != 4 or not all(
                    type(x) in (int, float) and math.isfinite(x) for x in box):
                raise ValueError(f"OCR {name} geometry nonfinite/incomplete")
            if name == "lines" and not (type(value.get("confidence")) in (int, float)
                                          and math.isfinite(value["confidence"])):
                raise ValueError("OCR line confidence nonfinite/missing")
            if name == "blocks" and not isinstance(value.get("label"), str):
                raise ValueError("OCR block label missing")
    if any(content.get(key) != page[key] for key in ("text", "markdown", "rotation", "vertical")) or (
            content.get("lines") != [line["text"] for line in page["lines"]] or
            content.get("block_kinds") != [block["label"] for block in page["blocks"]]):
        raise ValueError("OCR Page and legacy summary fields disagree")
    return page


def compare(task, reference, repeat, candidate, aa_contents=None):
    checks, diagnostics = {}, {}
    if task == "indra":
        expected, actual = page_fields(reference), page_fields(candidate)
        checks["normalized_words_per_line"] = (
            [words(line["text"]) for line in expected["lines"]] ==
            [words(line["text"]) for line in actual["lines"]])
        checks["ordered_block_content"] = (
            [(block["label"], words(block["text"])) for block in expected["blocks"]] ==
            [(block["label"], words(block["text"])) for block in actual["blocks"]])
        checks["page_identity"] = all(expected[key] == actual[key] for key in ("page_index", "source"))
        checks["finite_geometry_and_confidence"] = True  # page_fields validates every value.
        for field in ("block_kinds", "rotation", "vertical"):
            checks[field] = reference[field] == candidate[field]
        diagnostics["exact_text"] = reference["text"] == candidate["text"]
        diagnostics["exact_markdown"] = reference["markdown"] == candidate["markdown"]
        for kind in ("lines", "blocks"):
            if len(expected[kind]) == len(actual[kind]):
                diagnostics[kind + "_geometry_errors"] = numeric_errors(
                    [x for value in expected[kind] for x in value["bbox"]],
                    [x for value in actual[kind] for x in value["bbox"]])
        if len(expected["lines"]) == len(actual["lines"]):
            diagnostics["confidence_errors"] = numeric_errors(
                [line["confidence"] for line in expected["lines"]],
                [line["confidence"] for line in actual["lines"]])
    elif task == "clip":
        expected = reference["scores"]
        actual = candidate["scores"]
        labels = [r["label"] for r in expected]
        by_label = {r["label"]: r["score"] for r in actual}
        checks["complete_unique_labels"] = len(by_label) == len(actual) == len(labels) and set(by_label) == set(labels)
        if checks["complete_unique_labels"]:
            checks["ordered_labels"] = labels == [r["label"] for r in actual]
            diagnostics["score_errors"] = numeric_errors([r["score"] for r in expected], [by_label[label] for label in labels])
    elif task == "whisper":
        checks["normalized_transcript"] = words(reference["text"]) == words(candidate["text"])
        checks["language"] = reference["language"] == candidate["language"]
        checks["completed_before_token_cap"] = 0 <= candidate["generated_tokens"] < 128
        diagnostics["generated_tokens"] = candidate["generated_tokens"]
        diagnostics["exact_text"] = reference["text"] == candidate["text"]
    elif task == "depth":
        checks["map_structure"] = all(reference[k] == candidate[k] for k in ("width", "height", "units"))
        diagnostics["value_errors"] = numeric_errors(reference["values"], candidate["values"])
        if checks["map_structure"] and diagnostics["value_errors"].get("finite"):
            ref, actual = map(depth_regions, (reference, candidate))
            span = max(reference["values"]) - min(reference["values"])
            floor = max(abs(a - b) for current in (aa_contents or [repeat])
                        for a, b in zip(ref, depth_regions(current)))
            pairs = [(i, j) for i in range(16) for j in range(i + 1, 16)
                     if abs(ref[i] - ref[j]) > max(0.01 * span, 2 * floor)]
            wrong = [(i, j) for i, j in pairs if (ref[i] - ref[j]) * (actual[i] - actual[j]) <= 0]
            diagnostics.update({"unambiguous_region_pairs": len(pairs), "changed_region_pairs": wrong,
                                "aa_max_region_mean_error": floor, "reference_range": span})
            checks["region_order"] = bool(pairs) and not wrong
    else:
        raise ValueError(f"unsupported task quality adapter: {task}")
    return {"checks": checks, "diagnostics": diagnostics,
            "task_decisions_pass": bool(checks) and all(checks.values())}


def snapshots(record):
    if record.get("finite_outputs") is not True:
        raise ValueError("native finite-output check failed/missing")
    changed, exact = record.get("changed_outputs"), record.get("repeat_content_exact")
    if not isinstance(changed, list) or type(exact) is not bool or exact != (not changed):
        raise ValueError("repeat flag/history missing or inconsistent")
    total = len(record.get("warmup_ms", [])) + len(record.get("samples_ms", []))
    if total <= 0 or not isinstance(record.get("content"), dict):
        raise ValueError("initial output/request count missing")
    result, seen = [record["content"]], set()
    for row in changed:
        iteration = row.get("iteration")
        if type(iteration) is not int or not 0 < iteration < total or iteration in seen or not isinstance(row.get("content"), dict):
            raise ValueError("invalid/duplicate changed-output iteration")
        seen.add(iteration)
        result.append(row["content"])
    return result


def compare_records(task, reference, repeat, candidate):
    """Every CPU and candidate snapshot participates; unreliable CPU is UNPROVEN."""
    role = "CPU A/A"
    try:
        if reference.get("device") != "cpu" or repeat.get("device") != "cpu":
            raise ValueError("CPU controls required")
        if any(record.get("task") != task for record in (reference, repeat)):
            raise ValueError("CPU task identity mismatch")
        cpu = snapshots(reference) + snapshots(repeat)
        aa = [compare(task, cpu[0], cpu[0], content, aa_contents=cpu) for content in cpu]
        if not all(row["task_decisions_pass"] for row in aa):
            return {"verdict": "UNPROVEN", "reason": "CPU A/A task decisions changed", "cpu_aa": aa}
        role = "candidate"
        if candidate.get("task") != task:
            raise ValueError("candidate task identity mismatch")
        rows = [compare(task, cpu[0], cpu[0], content, aa_contents=cpu) for content in snapshots(candidate)]
        passed = all(row["task_decisions_pass"] for row in rows)
        return {"verdict": "FAIL" if not passed else "UNPROVEN" if task == "depth" else "PASS",
                "cpu_aa": aa, "candidate_checks": rows,
                "limits": "Fixture task decisions only; depth needs independent structural review; no general accuracy claim."}
    except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as error:
        return {"verdict": "UNPROVEN" if role == "CPU A/A" else "FAIL", "reason": f"{role} integrity: {error}"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("indra", "clip", "whisper", "depth"), required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--reference-repeat", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    reference, repeat, candidate = [json.loads(path.read_text()) for path in
                                    (a.reference, a.reference_repeat, a.candidate)]
    report = {"task": a.task, **compare_records(a.task, reference, repeat, candidate),
              "protocol": "docs/ane-zero-touch-protocol.md",
              "limits": "Fixture task-decision agreement only, not broad accuracy equivalence. Depth requires separately recorded independent structural review.",
              "inputs": {"reference": str(a.reference), "reference_repeat": str(a.reference_repeat), "candidate": str(a.candidate)}}
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{a.task}: {report['verdict']} ({a.output})")


if __name__ == "__main__":
    main()
