#!/usr/bin/env python3
"""Prospective default-ANE confirmation, separate from tuned comparisons.

The original CPU uses the registered selected CPU workers. The requested ANE
candidate uses the native default (no --cpu-threads), resolved to the base
protocol's already-fixed four workers. All 22 complete-task cases and six paired
fresh-process rounds are retained. No native execution occurs in register,
report or self-test. Existing tuned/default screens remain evidence.
"""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "build/zero-touch-ane"
STAGE = "default-proof"
MODELS = ("indra", "clip", "whisper", "depth", "mobilenet", "minilm")
ORDER = [["cpu", "ane"] if i % 2 == 0 else ["ane", "cpu"] for i in range(6)]
LIMITS = ["Prospective supplemental default confirmation; original tuned/default screens are retained.",
          "Original CPU uses selected workers; ANE has no worker flag, shape override or model-specific configuration.",
          "Complete native task timing, not graph-only, HTTP latency or concurrent capacity.",
          "All slower, failed, changed-output and incorrect cells retained; no quality-based skipping.",
          "No missing-case/model dropping from aggregates; bootstrap resamples common paired rounds across all cases/models.",
          "Fixture checks do not establish broad task accuracy. Depth independent review and matched hardware proof remain required.",
          "Speed claim UNPROVEN until the exact default configuration has matched hardware and final task-quality/depth evidence."]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load_runner(run):
    require(digest(run / "plan.json") == read(run / "plan-integrity.json")["plan_sha256"], "base plan changed")
    plan = read(run / "plan.json")
    freeze = plan.get("source_freeze", {})
    require(freeze.get("kind") in {"explicit_source_hash", "source_commit"} and
            freeze.get("sha256") == plan.get("source_sha256"), "explicit frozen source/commit required")
    require(freeze.get("kind") != "source_commit" or bool(freeze.get("commit")), "source commit identity missing")
    require(digest(Path(__file__)) == plan["source_files_sha256"].get("scripts/benchmark_default_ane.py"),
            "collector must match the prospectively frozen source")
    require(Path.cwd().resolve() == REPO == Path(plan["repository"]).resolve(), "invoke from actual registered repository")
    helper = run / "source/scripts/benchmark_zero_touch.py"
    require(digest(helper) == plan["source_files_sha256"]["scripts/benchmark_zero_touch.py"], "frozen runner helper changed")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("default_ane_frozen_runner", helper)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.REPO = REPO  # Snapshot's own parent is not the actual repository.
    require(runner.load_plan(run) == plan, "frozen plan validation failed")
    return runner, plan


def selection(runner, out, plan):
    return runner.load_selection(out, plan, complete=True)


def request(task, case, device, round_number, selected):
    return {"stage": STAGE, "task": task, "case": case["case"], "device": device,
            "cpu_threads": selected["models"][task]["cpu"]["cpu_threads"] if device == "cpu" else 4,
            "warmups": 2, "iterations": 5, "thread_mode": "registered" if device == "cpu" else "native_default"}


def verify_controls(runner, out, plan, selected):
    """Bind every A/A reference and MiniLM gallery before checker reads it."""
    manifest = {}
    plan_sha = digest(out / "plan.json")
    registration = out / "aa-registration.json"
    require(registration.is_file() and digest(registration) == read(out / "aa-registration-integrity.json")["sha256"], "A/A registration missing or changed")
    require(read(registration) == runner.aa_registration(out, plan), "A/A registration differs from plan/CPU selection")
    events = []
    for path in sorted((out / "stage-events").glob("*.json")):
        event = read(path)
        if (event.get("stage") == "aa" and event.get("completed") is True and event.get("error") is None and
                event.get("plan_sha256") == plan_sha and event.get("thread_selection_sha256") == digest(out / "thread-selection.json") and
                event.get("aa_registration_sha256") == digest(registration) and
                event.get("before", {}).get("valid") and event.get("after", {}).get("valid")):
            events.append({"path": str(path.relative_to(out)), "sha256": digest(path)})
    require(events, "completed, bound A/A stage required before default registration")
    manifest["aa_stage"] = {"registration_sha256": digest(registration), "completed_events": events}
    for task in MODELS:
        for case in plan["cases"][task]:
            for repeat in (1, 2):
                path = out / "aa" / task / case["case"] / f"cpu-{repeat}"
                expected = dict(request(task, case, "cpu", repeat, selected), stage="aa")
                row = runner.verify_record(path, expected, plan_sha)
                command = runner.native_command(plan, out, task, case, "cpu", expected["cpu_threads"], 2, 5, path / "native.json")
                require(row.get("command") == command, f"A/A command differs from CPU selection: {path}")
                manifest[str(path.relative_to(out))] = {"status": row["status"],
                    "record_sha256": digest(path / "record.json"), "record_integrity_sha256": digest(path / "record-integrity.json"),
                    "native_sha256": digest(path / "native.json.gz") if (path / "native.json.gz").is_file() else None}
    return manifest


def registration_value(args, runner, plan, selected):
    require(plan["default_cpu_threads"] == 4 and plan["rounds"] == 6 and plan["warmups"] == 2 and
            plan["iterations"] == 5 and plan["round_order"] == ORDER and sum(len(rows) for rows in plan["cases"].values()) == 22,
            "base prospective default/suite/schedule changed")
    controls = verify_controls(runner, args.out, plan, selected)
    source = [{"path": str(args.out / "source" / name), "sha256": sha} for name, sha in plan["source_files_sha256"].items()]
    binaries = {name: runner.fingerprint(args.out / item["artifact"]) for name, item in plan["binaries"].items()}
    return {"schema": "mesh-onnx.default-proof-plan.v1", "plan_sha256": digest(args.out / "plan.json"),
            "thread_selection_sha256": digest(args.out / "thread-selection.json"), "source_sha256": plan["source_sha256"],
            "repository": str(REPO), "default_cpu_threads": 4, "rounds": 6, "warmups": 2, "iterations": 5,
            "models": list(MODELS), "cases": plan["cases"], "round_order": ORDER,
            "candidate_mode": "native default ANE; --cpu-threads omitted, resolved cpu_threads must equal 4",
            "cpu_mode": "original CPU at complete-task selected worker count; --cpu-threads explicit",
            "cpu_workers": {task: selected["models"][task]["cpu"]["cpu_threads"] for task in MODELS},
            "collector": runner.fingerprint(Path(__file__)), "source_files": source, "binaries": binaries,
            "inputs": plan["input_files"], "assets": plan["asset_files"],
            "quality_reference_manifest": controls,
            "quality_reference_stage": "aa", "minilm_gallery": "base aa/minilm/b4-s{sequence_length}/cpu-{1,2}",
            "cache": "run/cache/default-proof/task/case; initially empty; shared across devices/rounds as frozen runner; OS/global caches not flushed",
            "bootstrap": {"draws": 10000, "seed": 0, "unit": "common paired process rounds; all cases/models kept together"},
            "target": {"suite_geomean_min": 1.5, "per_model_ratio_min": 1 / 1.05}, "limits": LIMITS}


def verify_registration(args, runner, plan, selected):
    path = args.out / "default-proof-registration.json"
    require(path.is_file(), "register default-proof before collecting or reporting")
    require(digest(path) == read(args.out / "default-proof-registration-integrity.json")["sha256"], "default registration changed")
    registered = read(path)
    require(registered == registration_value(args, runner, plan, selected), "default registration/source/reference fingerprints changed")
    snapshot = args.out / "default-proof-collector.py"
    require(digest(snapshot) == digest(Path(__file__)) == read(args.out / "default-proof-collector-integrity.json")["sha256"],
            "default collector snapshot changed")
    return registered


def register(args, runner, plan, selected):
    bound = runner.guard(plan, args.out, full=True)
    require(bound["valid"], f"base registration integrity failed: {bound['failures']}")
    value = registration_value(args, runner, plan, selected)
    path = args.out / "default-proof-registration.json"
    if not path.exists():
        require(not (args.out / STAGE).exists() and not (args.out / "cache" / STAGE).exists(),
                "default-proof cells/cache predate registration; refusing retrospective registration")
    runner.same_or_new(path, value, args.resume)
    runner.same_or_new(args.out / "default-proof-registration-integrity.json", {"sha256": digest(path)}, args.resume)
    snapshot = args.out / "default-proof-collector.py"
    if snapshot.exists():
        require(args.resume and digest(snapshot) == digest(Path(__file__)), "collector snapshot exists or changed")
    else:
        with snapshot.open("xb") as stream:
            stream.write(Path(__file__).read_bytes())
    runner.same_or_new(args.out / "default-proof-collector-integrity.json", {"sha256": digest(snapshot)}, args.resume)
    return value


def replace_json(path, value, runner):
    """Latest summaries only; registration, native cells and archives stay immutable."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(runner.encoded(runner.json_safe(value)))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def collect(args, runner, plan, selected, registered):
    before = runner.guard(plan, args.out, full=True)
    require(before["valid"], f"integrity failed before default confirmation: {before['failures']}")
    event = {"schema": "mesh-onnx.default-proof-collection.v1", "registration_sha256": digest(args.out / "default-proof-registration.json"),
             "utc_started": datetime.now(timezone.utc).isoformat(), "bindings_before": before,
             "completed": False, "stage_complete": False, "error": None}
    try:
        for round_number, order in enumerate(ORDER, 1):
            for task in MODELS:
                for case in plan["cases"][task]:
                    for device in order:
                        require(digest(Path(__file__)) == registered["collector"]["sha256"], "collector changed during collection")
                        requested = request(task, case, device, round_number, selected)
                        runner.run_cell(args, plan, STAGE, task, case, device, requested["cpu_threads"],
                                        f"r{round_number}-{device}", 2, 5, default=(device == "ane"))
        event["completed"] = event["stage_complete"] = True
    except BaseException as error:
        event["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        event["bindings_after"] = runner.guard(plan, args.out, full=True)
        event["utc_finished"] = datetime.now(timezone.utc).isoformat()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        runner.write_new(args.out / "default-proof-events" / f"{stamp}.json", event)
        replace_json(args.out / "default-proof-collection.json", event, runner)
        replace_json(args.out / "default-proof-collection-integrity.json", {"sha256": digest(args.out / "default-proof-collection.json")}, runner)
    require(event["bindings_after"]["valid"], "integrity changed during default confirmation; all evidence retained")


def summarize(args, runner, plan, registered, records, qualities, collection, current_integrity):
    models = {}
    for task in MODELS:
        cases = {}
        for case in plan["cases"][task]:
            name = case["case"]
            keys = {device: [f"{STAGE}/{task}/{name}/r{i}-{device}" for i in range(1, 7)] for device in ("cpu", "ane")}
            devices = {device: runner.metrics([records.get(key) for key in keys[device]], 6) for device in keys}
            complete = all(value["complete"] for value in devices.values())
            cases[name] = {"devices": devices, "complete": complete,
                "cpu_over_ane_ratio": devices["cpu"]["median_ms"] / devices["ane"]["median_ms"] if complete else None,
                "quality": runner.verdict([qualities[key]["verdict"] for group in keys.values() for key in group]),
                "retained_measured_rounds": {device: [{"round": i, "samples_ms": records[key]["native"].get("samples_ms"),
                    "configuration_valid": records[key]["configuration_valid"], "error": records[key]["error"]}
                    for i, key in enumerate(keys[device], 1) if records.get(key) and records[key]["status"] == "measured"] for device in keys},
                "hardware": "UNPROVEN"}
        complete = all(case["complete"] for case in cases.values())
        models[task] = {"cases": cases, "complete": complete,
            "cpu_over_ane_ratio": runner.geomean(case["cpu_over_ane_ratio"] for case in cases.values()) if complete else None,
            "quality": runner.verdict([case["quality"] for case in cases.values()]), "hardware": "UNPROVEN"}
    # Fixed common paired round draws; incomplete cases never shrink denominators.
    rng = random.Random(0)
    model_distributions = {task: [] for task in MODELS}
    case_distributions = {(task, name): [] for task in MODELS for name in models[task]["cases"]}
    suite = []
    for _ in range(10000):
        indices = [rng.randrange(6) for _ in range(6)]
        model_ratios = []
        for task in MODELS:
            ratios = []
            for name, case in models[task]["cases"].items():
                if not case["complete"]:
                    continue
                cpu, ane = (case["devices"][device]["round_medians_ms"] for device in ("cpu", "ane"))
                ratio = statistics.median(cpu[i] for i in indices) / statistics.median(ane[i] for i in indices)
                ratios.append(ratio)
                case_distributions[task, name].append(ratio)
            if len(ratios) == len(models[task]["cases"]):
                ratio = runner.geomean(ratios)
                model_distributions[task].append(ratio)
                model_ratios.append(ratio)
        if len(model_ratios) == 6:
            suite.append(runner.geomean(model_ratios))
    ci = lambda values: [runner.percentile(values, p) for p in (.025, .975)] if values else None
    for task, model in models.items():
        model["paired_round_bootstrap_ci95"] = ci(model_distributions[task])
        interval = model["paired_round_bootstrap_ci95"]
        model["no_more_than_5_percent_slower"] = "UNPROVEN" if not interval or interval[0] < 1 / 1.05 <= interval[1] else "PASS" if interval[0] >= 1 / 1.05 else "FAIL"
        for name, case in model["cases"].items():
            case["paired_round_bootstrap_ci95"] = ci(case_distributions[task, name])
    signatures = {}
    for key, value in qualities.items():
        if "/minilm/" in key:
            for signature in [value.get("decision_signature"), *[row.get("decision_signature") for row in value.get("snapshot_decisions", [])]]:
                if signature:
                    for query, neighbors in zip(signature.get("query_sentence_indices", []), signature.get("ordered_neighbors", [])):
                        signatures.setdefault(query, set()).add(tuple(neighbors))
    cross_case = {"verdict": "FAIL" if any(len(value) > 1 for value in signatures.values()) else "PASS" if set(signatures) == {0, 1, 2, 3} and models["minilm"]["complete"] else "UNPROVEN",
                  "decision_variants_by_query": {str(key): [list(row) for row in sorted(value)] for key, value in signatures.items()}}
    models["minilm"]["quality"] = runner.verdict([models["minilm"]["quality"], cross_case["verdict"]])
    complete = all(model["complete"] for model in models.values())
    aggregate = runner.geomean(model["cpu_over_ane_ratio"] for model in models.values()) if complete else None
    suite_ci = ci(suite)
    point = bool(complete and aggregate >= 1.5 and all(model["cpu_over_ane_ratio"] >= 1 / 1.05 for model in models.values()))
    intervals = [suite_ci, *[model["paired_round_bootstrap_ci95"] for model in models.values()]]
    thresholds = [1.5] + [1 / 1.05] * 6
    ci_verdict = ("UNPROVEN" if not complete or any(value is None for value in intervals) else
                  "PASS" if all(value[0] >= threshold for value, threshold in zip(intervals, thresholds)) else
                  "FAIL" if any(value[1] < threshold for value, threshold in zip(intervals, thresholds)) else "UNPROVEN")
    protocol_integrity = bool(complete and collection.get("completed") and collection.get("error") is None and
        collection.get("bindings_before", {}).get("valid") and collection.get("bindings_after", {}).get("valid") and current_integrity["valid"])
    task_quality = runner.verdict([model["quality"] for model in models.values()])
    manifest = {key: {"record_sha256": digest(args.out / key / "record.json"),
                     "record_integrity_sha256": digest(args.out / key / "record-integrity.json"),
                     "native_sha256": digest(args.out / key / "native.json.gz") if (args.out / key / "native.json.gz").exists() else None}
                for key, row in records.items() if row is not None}
    return {"schema": "mesh-onnx.default-proof-summary.v1", "plan_sha256": digest(args.out / "plan.json"),
        "registration_sha256": digest(args.out / "default-proof-registration.json"), "source_sha256": plan["source_sha256"],
        "thread_selection_sha256": registered["thread_selection_sha256"], "default_cpu_threads": 4,
        "candidate_mode": registered["candidate_mode"], "models": models, "all_six_models_complete": complete,
        "completed": collection.get("completed", False), "stage_complete": collection.get("stage_complete", False), "error": collection.get("error", "collection event missing"),
        "bindings_before": collection.get("bindings_before"), "bindings_after": collection.get("bindings_after"),
        "current_integrity": current_integrity, "comparison_protocol_integrity": protocol_integrity,
        "suite_geomean_cpu_over_ane": aggregate, "suite_paired_round_bootstrap_ci95": suite_ci,
        "target_point_estimates_met": point, "target_point_verdict": "PASS" if point else "FAIL" if complete else "UNPROVEN",
        "target_confidence_intervals_met": ci_verdict == "PASS", "target_ci_verdict": ci_verdict,
        "quality": task_quality, "minilm_cross_case_quality": cross_case,
        "hardware_attribution": "UNPROVEN", "fallback_proof": "UNPROVEN", "depth_review": "UNPROVEN",
        "performance_target_verdict": "UNPROVEN" if not protocol_integrity else "PASS" if point else "FAIL",
        "speed_claim": "FAIL: registered performance target missed; quality/hardware remain separate" if protocol_integrity and not point else
            "FAIL: task quality failed; hardware, fallback and depth proof remain separate" if protocol_integrity and task_quality == "FAIL" else
            "UNPROVEN: exact default configuration requires matched hardware, fallback and final depth/task-quality review",
        "record_manifest": manifest, "record_quality": qualities, "records": records, "bootstrap": registered["bootstrap"], "limits": LIMITS}


def markdown(summary, registered):
    """Every displayed statistic belongs to a table, including startup/cache/RSS."""
    def fmt(value):
        return f"{value:.3f}" if value is not None else "INCOMPLETE"
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["# Native default ANE confirmation", "", *LIMITS, "",
        "| Suite metric / gate | Result |", "|---|---|",
        f"| Equal-model geometric mean CPU/ANE | {fmt(summary['suite_geomean_cpu_over_ane'])} |",
        f"| Common paired-round bootstrap CI | {summary['suite_paired_round_bootstrap_ci95']} |",
        f"| Suite ratio target | {registered['target']['suite_geomean_min']} |",
        f"| Per-model ratio minimum | {registered['target']['per_model_ratio_min']} |",
        f"| Performance target | {summary['performance_target_verdict']} |",
        f"| Target point verdict | {summary['target_point_verdict']} |",
        f"| Paired-round confidence verdict | {summary['target_ci_verdict']} |",
        f"| Task quality | {summary['quality']} |",
        f"| Physical ANE attribution | {summary['hardware_attribution']} |",
        f"| Fallback proof | {summary['fallback_proof']} |",
        f"| Independent depth review | {summary['depth_review']} |",
        f"| Qualified speed claim | {summary['speed_claim']} |",
        f"| Paired process rounds / warmups / timed requests | {registered['rounds']} / {registered['warmups']} / {registered['iterations']} |",
        f"| Bootstrap draws / seed | {registered['bootstrap']['draws']} / {registered['bootstrap']['seed']} |", "",
        "| Model | CPU/ANE ratio | Paired CI | Quality | No more than allowed slowdown |",
        "|---|---:|---|---|---|"]
    for task, model in summary["models"].items():
        lines.append(f"| {task} | {fmt(model['cpu_over_ane_ratio'])} | {model['paired_round_bootstrap_ci95']} | {model['quality']} | {model['no_more_than_5_percent_slower']} |")
    lines += ["", "Missing models and cases are never removed from aggregates.", "",
        "| Model / case | CPU median / p95 ms | Default ANE median / p95 ms | CPU workers / native ANE | CPU/ANE [paired CI] | Quality |",
        "|---|---:|---:|---|---|---|"]
    for task, model in summary["models"].items():
        for name, case in model["cases"].items():
            cpu, ane = (case["devices"][device] for device in ("cpu", "ane"))
            lines.append(f"| {task}/{name} | {fmt(cpu['median_ms'])} / {fmt(cpu['pooled_p95_ms'])} | {fmt(ane['median_ms'])} / {fmt(ane['pooled_p95_ms'])} | {registered['cpu_workers'][task]} / {registered['default_cpu_threads']} (flag omitted) | {fmt(case['cpu_over_ane_ratio'])} {case['paired_round_bootstrap_ci95']} | {case['quality']} |")
    lines += ["", "Startup is load plus first complete request; OS/global caches are not flushed. Process RSS excludes external Core ML services. Cache flags describe the per-case plugin cache immediately before the process.", "",
        "| Model / case / device | Measured / valid processes | First startup ms | Later cached startup median ms | First cache empty | Median peak RSS bytes | Sequential requests/s |",
        "|---|---:|---:|---:|---|---:|---:|"]
    for task, model in summary["models"].items():
        for name, case in model["cases"].items():
            for device, value in case["devices"].items():
                lines.append(f"| {task}/{name}/{device} | {value['measured_processes']} / {value['valid_processes']} | {fmt(value['first_process_load_plus_first_ms'])} | {fmt(value['cached_fresh_process_load_plus_first_median_ms'])} | {value['first_process_plugin_cache_empty']} | {fmt(value['median_peak_rss_bytes'])} | {fmt(value['sequential_requests_per_second'])} |")
    lines += ["", "Every timed outcome remains below, including failed configuration and quality checks. Native snapshots, exact errors, commands, hashes, timeout evidence and owned process-group cleanup remain in checkpoints. Quality never filters timing collection.", "",
        "| Cell | Status / configuration | Samples ms | Warmups ms | Load ms | Peak RSS bytes | Cache empty | Wall seconds | Quality | Error |",
        "|---|---|---|---|---:|---:|---|---:|---|---|"]
    for key, row in summary["records"].items():
        native = row.get("native", {}) if row else {}
        values = [key, f"{row['status']} / {row['configuration_valid']}" if row else "MISSING",
                  native.get("samples_ms"), native.get("warmup_ms"), native.get("load_ms"), native.get("peak_rss_bytes"),
                  row.get("plugin_cache_empty_before") if row else None, row.get("wall_seconds") if row else None,
                  summary["record_quality"][key]["verdict"], row.get("error") if row else "missing cell"]
        lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    return lines + [""]


def report(args, runner, plan, selected, registered):
    # Validate helper/dependency hashes before importing the task checkers.
    for name in ("benchmark_models.py", "check_zero_touch_quality.py", "check_heldout_quality.py"):
        require(digest(args.out / "source/scripts" / name) == plan["source_files_sha256"]["scripts/" + name], f"frozen quality helper changed: {name}")
    require(verify_controls(runner, args.out, plan, selected) == registered["quality_reference_manifest"], "quality references/gallery changed")
    helpers = {"tasks": runner.load_helper(args.out, "check_zero_touch_quality.py"), "heldout": runner.load_helper(args.out, "check_heldout_quality.py")}
    records, qualities = {}, {}
    for task in MODELS:
        for case in plan["cases"][task]:
            for round_number in range(1, 7):
                for device in ("cpu", "ane"):
                    key = f"{STAGE}/{task}/{case['case']}/r{round_number}-{device}"
                    directory = args.out / key
                    expected = request(task, case, device, round_number, selected)
                    row = runner.verify_record(directory, expected, digest(args.out / "plan.json")) if directory.exists() else None
                    records[key] = row
                    if row:
                        command = runner.native_command(plan, args.out, task, case, device, expected["cpu_threads"], 2, 5, directory / "native.json", default=(device == "ane"))
                        require(row["command"] == command, f"cell command differs from registered default mode: {key}")
                    qualities[key] = runner.quality(args, plan, task, case, directory, runner.read(directory / "native.json.gz"), helpers) if row and row["status"] == "measured" else {"verdict": "UNPROVEN", "reason": row["error"] if row else "missing cell"}
    collection = {}
    if (args.out / "default-proof-collection.json").exists():
        require(digest(args.out / "default-proof-collection.json") == read(args.out / "default-proof-collection-integrity.json")["sha256"], "collection event changed")
        collection = read(args.out / "default-proof-collection.json")
        require(collection["registration_sha256"] == digest(args.out / "default-proof-registration.json"), "collection event belongs to another registration")
    summary = summarize(args, runner, plan, registered, records, qualities, collection, runner.guard(plan, args.out, full=True, live_sources=True))
    lines = markdown(summary, registered)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archive = args.out / "default-proof-reports" / stamp
    runner.write_new(archive / "summary.json", runner.json_safe(summary))
    (archive / "summary.md").write_text("\n".join(lines))
    runner.write_new(archive / "integrity.json", {"sha256": digest(archive / "summary.json"), "markdown_sha256": digest(archive / "summary.md")})
    replace_json(args.out / "default-proof-summary.json", summary, runner)
    temporary = args.out / (".default-proof-summary-" + stamp + ".md")
    temporary.write_text("\n".join(lines))
    temporary.replace(args.out / "default-proof-summary.md")
    replace_json(args.out / "default-proof-summary-integrity.json", {"sha256": digest(args.out / "default-proof-summary.json"), "markdown_sha256": digest(args.out / "default-proof-summary.md")}, runner)
    print(args.out / "default-proof-summary.md")


def self_test(runner, base):
    selected = {"models": {task: {"cpu": {"cpu_threads": 2, "selection_valid": True}} for task in MODELS}}
    commands = []
    for task in MODELS:
        case = base["cases"][task][0]
        for device in ("cpu", "ane"):
            wanted = request(task, case, device, 1, selected)
            command = runner.native_command(base, ROOT / "synthetic-run", task, case, device, wanted["cpu_threads"], 2, 5, Path("/tmp/synthetic-output.json"), default=device == "ane")
            require(("--cpu-threads" in command) == (device == "cpu"), "default candidate unexpectedly needs CPU workers flag")
            commands.append(command)
    captured = []
    old_run_cell, old_guard, old_popen = runner.run_cell, runner.guard, subprocess.Popen
    try:
        subprocess.Popen = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("self-test forbids native subprocesses"))
        runner.guard = lambda *_args, **_kwargs: {"valid": True, "failures": []}
        runner.run_cell = lambda *args, **kwargs: captured.append((args, kwargs))
        with tempfile.TemporaryDirectory(prefix="default-ane-synthetic-") as temporary, redirect_stdout(io.StringIO()):
            out = Path(temporary)
            args = SimpleNamespace(out=out, resume=False)
            runner.write_new(out / "default-proof-registration.json", {})
            registered = {"collector": {"sha256": digest(Path(__file__))}, "thread_selection_sha256": "synthetic", "candidate_mode": "synthetic",
                          "bootstrap": {"draws": 10000, "seed": 0}, "rounds": 6, "warmups": 2, "iterations": 5,
                          "default_cpu_threads": 4, "cpu_workers": {task: 2 for task in MODELS},
                          "target": {"suite_geomean_min": 1.5, "per_model_ratio_min": 1 / 1.05}}
            collect(args, runner, base, selected, registered)
            require(len(captured) == 264, "fixed 22 cases × six rounds × two devices not collected")
            require(all(kwargs["default"] == (values[5] == "ane") and values[2] == STAGE and values[8:] == (2, 5)
                        for values, kwargs in captured), "frozen run_cell invocation differs")
            require([values[5] for values, _ in captured[:2]] == ["cpu", "ane"] and
                    [values[5] for values, _ in captured[44:46]] == ["ane", "cpu"], "round order is unbalanced")
            # Synthetic checkpoints exercise frozen verify_record and refusal of partial cells.
            plan_sha = "synthetic"
            expected = request("indra", base["cases"]["indra"][0], "ane", 1, selected)
            directory = out / "synthetic-checkpoint"
            record = {"requested": expected, "plan_sha256": plan_sha, "files": {}, "status": "NOT RUN"}
            runner.write_new(directory / "record.json", record)
            runner.write_new(directory / "record-integrity.json", {"sha256": digest(directory / "record.json")})
            require(runner.verify_record(directory, expected, plan_sha) == record, "completed failed checkpoint cannot resume")
            resume_out = out / "resume-check"
            runner.write_new(resume_out / "plan.json", {})
            resume_args = SimpleNamespace(out=resume_out, resume=True)
            resume_directory = resume_out / "default-proof/indra/scan/r1-ane"
            resume_record = dict(record, plan_sha256=digest(resume_out / "plan.json"))
            runner.write_new(resume_directory / "record.json", resume_record)
            runner.write_new(resume_directory / "record-integrity.json", {"sha256": digest(resume_directory / "record.json")})
            require(old_run_cell(resume_args, base, STAGE, "indra", base["cases"]["indra"][0], "ane", 4,
                                 "r1-ane", 2, 5, default=True) == resume_record,
                    "frozen run_cell retried a completed failed cell")
            partial = out / "partial"
            partial.mkdir()
            rejected = False
            try:
                runner.verify_record(partial, expected, plan_sha)
            except RuntimeError:
                rejected = True
            require(rejected, "partial checkpoint accepted")
            # Keep all six models when one failed/missing cell makes ratios unavailable.
            records, qualities = {}, {}
            for task in MODELS:
                for case in base["cases"][task]:
                    for round_number in range(1, 7):
                        for device in ("cpu", "ane"):
                            key = f"{STAGE}/{task}/{case['case']}/r{round_number}-{device}"
                            row = {"requested": request(task, case, device, round_number, selected), "status": "measured", "configuration_valid": True,
                                   "error": None, "integrity": {"before": {"valid": True}, "after": {"valid": True}},
                                   "native": {"samples_ms": [2. if device == "cpu" else 1.] * 5, "warmup_ms": [1., 1.], "load_ms": 1.}, "plugin_cache_empty_before": round_number == 1}
                            records[key], qualities[key] = row, {"verdict": "FAIL" if task == "depth" else "PASS"}
                            runner.write_new(out / key / "record.json", row)
                            runner.write_new(out / key / "record-integrity.json", {"sha256": digest(out / key / "record.json")})
            runner.write_new(out / "plan.json", {})
            event = read(out / "default-proof-collection.json")
            full = summarize(args, runner, base, registered, records, qualities, event, {"valid": True})
            require(full["all_six_models_complete"] and full["target_point_estimates_met"] and full["target_ci_verdict"] == "PASS" and
                    full["quality"] == "FAIL" and full["speed_claim"].startswith("FAIL: task quality failed"),
                    "quality failure filtered timing or failed to reject the qualified speed claim")
            require(full["hardware_attribution"] == full["fallback_proof"] == full["depth_review"] == "UNPROVEN",
                    "missing independent proof was promoted to PASS")
            lines = markdown(full, registered)
            require(any("Median peak RSS bytes" in line for line in lines) and any("Later cached startup" in line for line in lines) and
                    any("Equal-model geometric mean" in line and line.startswith("|") for line in lines),
                    "startup/RSS/suite statistics missing from tables")
            unreviewed = summarize(args, runner, base, registered, records,
                {key: {"verdict": "UNPROVEN"} for key in qualities}, event, {"valid": True})
            require(unreviewed["quality"] == "UNPROVEN" and unreviewed["speed_claim"].startswith("UNPROVEN") and
                    unreviewed["performance_target_verdict"] == "PASS", "unreviewed proof was treated as a known quality failure")
            no_collection = summarize(args, runner, base, registered, records, qualities, {}, {"valid": True})
            require(no_collection["performance_target_verdict"] == "UNPROVEN" and no_collection["speed_claim"].startswith("UNPROVEN"),
                    "missing collection proof qualified performance")
            slower_records = json.loads(json.dumps(records))
            for row in slower_records.values():
                row["native"]["samples_ms"] = [1.] * 5
            slower = summarize(args, runner, base, registered, slower_records, qualities, event, {"valid": True})
            require(slower["performance_target_verdict"] == "FAIL" and slower["speed_claim"].startswith("FAIL"),
                    "missed performance target hidden behind hardware UNPROVEN")
            missing_key = next(iter(records))
            records[missing_key] = None
            incomplete = summarize(args, runner, base, registered, records, qualities, event, {"valid": True})
            require(len(incomplete["models"]) == 6 and incomplete["suite_geomean_cpu_over_ane"] is None and incomplete["target_ci_verdict"] == "UNPROVEN",
                    "missing model/case was dropped from aggregate")
    finally:
        runner.run_cell, runner.guard = old_run_cell, old_guard
        subprocess.Popen = old_popen
    print("PASS: synthetic default commands, all 264 cells/order/modes, completed failed checkpoint verification, partial refusal, fixed-seed bootstrap, six-model retention, quality-failure timing retention; no native/device execution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("register", "collect", "report", "self-test"))
    parser.add_argument("--out", type=Path, required=True, help="explicit base frozen run; default-proof is a separate stage inside it")
    parser.add_argument("--resume", action="store_true", help="verify completed cells, including failures; never restart partial cells")
    args = parser.parse_args()
    args.out = args.out.resolve()
    runner, plan = load_runner(args.out)
    if args.stage == "self-test":
        self_test(runner, plan)
        return
    with runner.locked(args.out):
        selected = selection(runner, args.out, plan)
        if args.stage == "register":
            register(args, runner, plan, selected)
            return
        registered = verify_registration(args, runner, plan, selected)
        if args.stage == "collect":
            collect(args, runner, plan, selected, registered)
        report(args, runner, plan, selected, registered)


if __name__ == "__main__":
    main()
