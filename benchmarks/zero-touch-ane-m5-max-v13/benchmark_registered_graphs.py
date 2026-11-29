#!/usr/bin/env python3
"""Supplemental generic tensor API measurements, separate from complete tasks.

No model execution occurs without --stage collect. Examples:
  python3 build/zero-touch-ane/benchmark_registered_graphs.py --stage self-test
  python3 build/zero-touch-ane/benchmark_registered_graphs.py --stage collect
  python3 build/zero-touch-ane/benchmark_registered_graphs.py --stage report

The collector shares the registered runner lock and refuses execution while its
detached driver is live. Completed cells can be verified with --resume; partial
cells are retained and never retried. Raw errors have no quality threshold.
"""
import argparse
import copy
from contextlib import redirect_stdout
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "build/zero-touch-ane"
BINARY = ROOT / "bin/graph-generic-fp16-v13-finite-guard"
BINARY_SHA = "3854f63f5fb82d12ac0469928fda2d8427c4b057d21e8559eabdab8bace27455"
SOURCE_SHA = "28f902380aaf8e18be5f616b13f90c319933a350242d6932f61f997d78d21e15"
TASKS = {"mobilenet": ("scan", "math", "scan-75pct"),
         "minilm": ("b1-s32", "b1-s128", "b4-s32", "b4-s128")}
ORDER = [["cpu", "ane"] if i % 2 == 0 else ["ane", "cpu"] for i in range(6)]
LIMITS = ("Supplemental graph-only named prebuilt inputs through materialization of ALL original outputs. "
          "Excludes task preprocessing/postprocessing, input parsing/allocation, loading, validation and JSON. "
          "Not part of the six-model complete-task target aggregate. Raw numeric errors are diagnostic; "
          "no candidate-derived acceptance threshold or task-quality verdict. Native heldout complete-task "
          "checks are separate. Requested ANE hardware attribution is UNPROVEN for this distinct executable. "
          "No qualified speed claim. Sequential RPS is not concurrent capacity. OS/global caches are not flushed.")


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
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else Path(path).open()) as stream:
        return json.load(stream)


def load_runner(run):
    """Verify before importing executable helper code, and repair snapshot cwd."""
    plan_path = run / "plan.json"
    require(digest(plan_path) == read(run / "plan-integrity.json")["plan_sha256"], "plan integrity failed")
    plan = read(plan_path)
    require(plan.get("source_sha256") == SOURCE_SHA, "graph executable requires the frozen V13 source registration")
    require(Path(plan["repository"]).resolve() == REPO == Path.cwd().resolve(),
            "invoke from the actual plan repository; collector/snapshot cwd must not substitute for it")
    helper = run / "source/scripts/benchmark_zero_touch.py"
    require(digest(helper) == plan["source_files_sha256"]["scripts/benchmark_zero_touch.py"],
            "frozen runner helper changed")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("registered_graphs_frozen_runner", helper)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.REPO = REPO
    require(runner.load_plan(run) == plan, "runner plan validation failed")
    return runner, plan


def varint(data, offset):
    result = shift = 0
    while offset < len(data) and shift < 70:
        byte = data[offset]
        offset += 1
        result |= (byte & 127) << shift
        if not byte & 128:
            return result, offset
        shift += 7
    raise RuntimeError("invalid ONNX protobuf varint")


def protobuf_fields(data):
    """Read only ONNX graph I/O declarations; never import/load an inference runtime."""
    offset = 0
    while offset < len(data):
        tag, offset = varint(data, offset)
        number, wire = tag >> 3, tag & 7
        require(number > 0, "invalid ONNX protobuf field")
        if wire == 0:
            value, offset = varint(data, offset)
        elif wire in (1, 5):
            width = 8 if wire == 1 else 4
            value, offset = data[offset:offset + width], offset + width
        elif wire == 2:
            size, offset = varint(data, offset)
            value, offset = data[offset:offset + size], offset + size
        else:
            raise RuntimeError(f"unsupported ONNX protobuf wire type {wire}")
        require(offset <= len(data), "truncated ONNX protobuf")
        yield number, value


def model_declarations(path):
    graph = [value for field, value in protobuf_fields(path.read_bytes()) if field == 7]
    require(len(graph) == 1, "ONNX model must declare one graph")
    result = {"inputs": [], "outputs": []}
    for field, value in protobuf_fields(graph[0]):
        if field not in (11, 12):
            continue
        fields = dict(protobuf_fields(value))
        name = fields[1].decode("utf-8")
        tensor = dict(protobuf_fields(fields[2])).get(1)
        require(tensor is not None, f"unsupported ONNX graph I/O container: {name}")
        element = dict(protobuf_fields(tensor))[1]
        result["inputs" if field == 11 else "outputs"].append({"name": name, "onnx_element_type": element})
    require(result["outputs"] and len({x["name"] for x in result["outputs"]}) == len(result["outputs"]),
            "missing/duplicate original ONNX outputs")
    return result


def refuse_live_driver():
    """Driver can be between locked subprocess stages; lock alone is insufficient."""
    for path in (ROOT / "v13b-job-state.json", ROOT / "v13b-launch.json"):
        if path.is_file():
            pid = read(path).get("pid")
            if type(pid) is int and pid > 0:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    continue
                except PermissionError:
                    pass
                raise RuntimeError(f"registered driver PID {pid} is live; no supplemental execution allowed")
    # Also catch a live driver launched without the usual metadata.
    processes = subprocess.check_output(["ps", "-axo", "pid=,args="], text=True, timeout=10)
    for line in processes.splitlines():
        if "run-v13b-detached.py" in line and int(line.strip().split(None, 1)[0]) != os.getpid():
            raise RuntimeError("registered detached driver is live; no supplemental execution allowed")


def process_environment(cache):
    # Use an explicit environment, so exact values can be recorded without copying
    # unrelated credentials from the agent's ambient environment.
    keys = ("PATH", "HOME", "TMPDIR", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE",
            "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "ORT_DYLIB_PATH")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    env["ONNX_ANE_CACHE_DIR"] = str(cache.resolve())
    return env


def registration(args, runner, plan):
    require(plan["rounds"] == 6 and plan["round_order"] == ORDER and
            plan["warmups"] == 2 and plan["iterations"] == 5, "unexpected registered timing schedule")
    require(digest(BINARY) == BINARY_SHA, "frozen V13 graph executable changed")
    selection_path = args.run / "thread-selection.json"
    require(digest(selection_path) == read(args.run / "thread-selection-integrity.json")["sha256"],
            "complete-task thread selection integrity failed")
    selection = read(selection_path)
    require(selection["plan_sha256"] == digest(args.run / "plan.json"), "thread selection belongs to another plan")
    initial = runner.guard(plan, args.run, full=True)
    require(initial["valid"], f"registered source/assets/input integrity failed: {initial['failures']}")
    cases, workers = {}, {}
    for task, names in TASKS.items():
        require(tuple(row["case"] for row in plan["cases"][task]) == names, "supplemental fixed cases changed")
        workers[task] = {}
        for device in ("cpu", "ane"):
            chosen = selection["models"][task][device]
            require(chosen["selection_valid"] and type(chosen["cpu_threads"]) is int and chosen["cpu_threads"] > 0,
                    f"full-task worker selection invalid: {task}/{device}")
            workers[task][device] = chosen["cpu_threads"]
        model = Path(plan["assets"][task]["directory"]) / ("mobilenetv2-12.onnx" if task == "mobilenet" else "onnx/model.onnx")
        declarations = model_declarations(model)
        cases[task] = {"model": str(model.resolve()), "original_declarations": declarations,
                       "cases": plan["cases"][task]}
        for case in cases[task]["cases"]:
            require(Path(case["tensor_bundle"]).is_file(), f"missing named inputs: {task}/{case['case']}")
    fingerprints = [runner.fingerprint(args.run / "plan.json"), runner.fingerprint(selection_path),
                    runner.fingerprint(args.run / "thread-selection-integrity.json"),
                    runner.fingerprint(args.run / "source/scripts/benchmark_zero_touch.py"),
                    runner.fingerprint(BINARY), runner.fingerprint(Path(__file__))]
    # All source/assets/input hashes are bound before the first process. Guard
    # rechecks the source freeze and the used model/input on every cell.
    fingerprints += [dict(path=str(args.run / "source" / name), sha256=sha)
                     for name, sha in plan["source_files_sha256"].items()]
    fingerprints += plan["asset_files"] + plan["input_files"]
    return {"schema": "mesh-onnx.supplemental-graphs-registration.v1", "repository": str(REPO),
            "plan_sha256": digest(args.run / "plan.json"), "source_sha256": plan["source_sha256"],
            "thread_selection_sha256": digest(selection_path), "workers": workers, "cases": cases,
            "binary": runner.fingerprint(BINARY), "fingerprints": fingerprints,
            "round_order": ORDER, "warmups": 2, "iterations": 5,
            "cache": "separate per model/case/device, shared across six fresh-process rounds; initially empty; OS/global caches uncontrolled",
            "environment": process_environment(args.out / "cache"), "limits": LIMITS,
            "hardware_attribution": "UNPROVEN", "qualified_speed_claim": False,
            "include_in_six_model_full_task_aggregate": False}


def integrity(runner, plan, args, registered, task, case):
    status = runner.guard(plan, args.run)
    used = {registered["cases"][task]["model"], case["tensor_bundle"], str(BINARY), str(Path(__file__).resolve()),
            str(args.run / "plan.json"), str(args.run / "thread-selection.json"),
            str(args.run / "thread-selection-integrity.json")}
    for item in registered["fingerprints"]:
        if item["path"] in used and not runner.verify_file(item):
            status["failures"].append(f"bound fingerprint changed: {item['path']}")
    status["valid"] = not status["failures"]
    return status


def tensor_diagnostics(outputs, expected):
    problems, result = [], {}
    if not isinstance(outputs, list):
        return {"structure_valid": False, "errors": ["outputs must be a list"], "tensors": {}, "nonfinite_elements": 0}
    if [x.get("name") for x in outputs if isinstance(x, dict)] != [x["name"] for x in expected]:
        problems.append("original output names/order missing, duplicated or changed")
    types = {row["name"]: row["onnx_element_type"] for row in expected}
    for index, tensor in enumerate(outputs):
        try:
            name, dtype, shape, data = (tensor[k] for k in ("name", "dtype", "shape", "data"))
            require(name not in result, "duplicate output name")
            require(all(type(n) is int and n >= 0 for n in shape) and math.prod(shape) == len(data), "shape/data mismatch")
            require(types.get(name) == {"float32": 1, "int64": 7}.get(dtype), "original output dtype mismatch")
            if dtype == "float32":
                bits = tensor["bits"]
                require(len(bits) == len(data) and all(type(x) is int and 0 <= x <= 0xffffffff for x in bits), "invalid lossless float bits")
                values = [struct.unpack("<f", struct.pack("<I", b))[0] for b in bits]
                for value, encoded in zip(values, data):
                    require((not math.isfinite(value) and encoded is None) or
                            (math.isfinite(value) and type(encoded) in (float, int) and
                             struct.pack("<f", encoded) == struct.pack("<f", value)),
                            "float bits/numeric data mismatch")
            else:
                require(all(type(x) is int and -(2**63) <= x < 2**63 for x in data), "invalid int64 output")
                values = data
            result[name] = {"dtype": dtype, "shape": shape, "elements": len(values),
                            "nonfinite": sum(not math.isfinite(x) for x in values)}
        except (TypeError, ValueError, KeyError, RuntimeError, OverflowError) as error:
            problems.append(f"output {index}: {error}")
    return {"structure_valid": not problems, "errors": problems, "tensors": result,
            "nonfinite_elements": sum(row["nonfinite"] for row in result.values())}


def validate_native(native, requested, registered):
    errors = []
    for key in ("device", "cpu_threads"):
        if native.get(key) != requested[key]:
            errors.append(f"native {key} differs from request")
    require_model = registered["cases"][requested["task"]]
    for key, expected in (("model", require_model["model"]), ("inputs", requested["inputs"])):
        if native.get(key) != expected:
            errors.append(f"native {key} differs from bound path")
    if native.get("schema") != "mesh-onnx.graph-benchmark.v1":
        errors.append("wrong native schema")
    if native.get("diagnostic") is not False or native.get("raw_cpu_optimization") is not None or native.get("coreml_cpu_only") is not False or native.get("dimension_overrides") != [] or native.get("profiles") != []:
        errors.append("native diagnostic/raw reference/override mode enabled")
    for key, length in (("warmup_ms", 2), ("samples_ms", 5)):
        values = native.get(key)
        if not isinstance(values, list) or len(values) != length or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values):
            errors.append(f"invalid {key}")
    if type(native.get("load_ms")) not in (int, float) or not math.isfinite(native["load_ms"]) or native["load_ms"] < 0:
        errors.append("invalid load_ms")
    declarations = require_model["original_declarations"]
    for kind in ("inputs", "outputs"):
        if [x.get("name") for x in native.get("declared_" + kind, [])] != [x["name"] for x in declarations[kind]]:
            errors.append(f"native declared {kind} differ from original model")
    content = tensor_diagnostics(native.get("content", {}).get("outputs"), declarations["outputs"])
    changed = [{"iteration": row.get("iteration"), **tensor_diagnostics(row.get("outputs"), declarations["outputs"])}
               for row in native.get("changed_outputs", [])]
    iterations = [row["iteration"] for row in changed]
    if not all(type(i) is int and 1 <= i < 7 for i in iterations) or len(set(iterations)) != len(iterations):
        errors.append("invalid changed-output iteration snapshots")
    if not content["structure_valid"] or any(not row["structure_valid"] for row in changed):
        errors.append("materialized output structure invalid")
    finite = content["nonfinite_elements"] == 0 and all(row["nonfinite_elements"] == 0 for row in changed)
    if native.get("finite_outputs") is not finite:
        errors.append("native finite flag disagrees with lossless outputs")
    if native.get("repeat_content_exact") is not (not changed):
        errors.append("native repeat flag disagrees with changed snapshots")
    guard = native.get("execution_info", {}).get("finite_guard", {})
    counters = {}
    for key in ("nonfinite_retries", "finite_recoveries", "nonfinite_cpu_retry_results", "cpu_routed_calls"):
        value = guard.get(key)
        if type(value) is not int or value < 0:
            errors.append(f"missing/invalid native finite_guard.{key}")
        counters[key] = value
    return {"configuration_errors": errors, "outputs": content, "changed_outputs": changed,
            "finite_outputs": finite, "repeat_content_exact": not changed, "finite_guard": counters}


def verify_record(directory, requested, registration_sha, runner):
    require((directory / "record-integrity.json").is_file(), f"partial cell is retained and never retried: {directory}")
    require(digest(directory / "record.json") == read(directory / "record-integrity.json")["sha256"], "cell record hash changed")
    record = read(directory / "record.json")
    require(record["requested"] == requested and record["registration_sha256"] == registration_sha, "cell registration differs")
    for name, item in record["files"].items():
        require(runner.verify_file(dict(item, path=str(directory / name))), f"cell artifact changed: {directory / name}")
    return record


def run_cell(args, runner, plan, registered, task, case, device, round_number):
    directory = args.out / "cells" / task / case["case"] / f"r{round_number}-{device}"
    threads = registered["workers"][task][device]
    requested = {"task": task, "case": case["case"], "device": device, "cpu_threads": threads,
                 "round": round_number, "warmups": 2, "iterations": 5, "inputs": case["tensor_bundle"]}
    registration_sha = digest(args.out / "registration.json")
    if directory.exists():
        require(args.resume, f"cell exists; --resume verifies completed cells only: {directory}")
        return verify_record(directory, requested, registration_sha, runner)
    refuse_live_driver()
    before = integrity(runner, plan, args, registered, task, case)
    require(before["valid"], f"integrity failed before execution: {before['failures']}")
    directory.mkdir(parents=True)
    cache = args.out / "cache" / task / case["case"] / device
    cache.mkdir(parents=True, exist_ok=True)
    cache_empty = not any(cache.iterdir())
    require(round_number != 1 or cache_empty, f"first supplemental cache is not empty: {cache}")
    output = directory / "native.json"
    command = [str(BINARY), "--model", registered["cases"][task]["model"], "--inputs", case["tensor_bundle"],
               "--device", device, "--cpu-threads", str(threads), "--warmups", "2", "--iterations", "5", "--output", str(output)]
    env = dict(registered["environment"], ONNX_ANE_CACHE_DIR=str(cache))
    runner.write_new(directory / "request.json", {"command": command, "environment": env, "cwd": str(REPO),
                     "requested": requested, "registration_sha256": registration_sha, "integrity_before": before,
                     "utc": datetime.now(timezone.utc).isoformat(), "host": runner.environment()})
    process, code, error, native, diagnostic, interrupted = None, None, None, None, None, False
    started = time.monotonic()
    with (directory / "native.log").open("x") as log:
        try:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            runner.write_new(directory / "started.json", {"pid": process.pid, "owned_process_group": process.pid})
            code = process.wait(timeout=plan["timeout_seconds"])
            if code != 0:
                error = f"native exited {code}; native.log retained"
        except BaseException as exception:
            error = f"{type(exception).__name__}: {exception}"
            interrupted = isinstance(exception, (KeyboardInterrupt, SystemExit))
            if process is not None:
                runner.stop_group(process)
                code = process.returncode
    if output.is_file():
        try:
            native = read(output)
            diagnostic = validate_native(native, requested, registered)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exception:
            error = error or f"invalid native output: {type(exception).__name__}: {exception}"
        with output.open("rb") as source, (directory / "native.json.gz").open("xb") as target:
            with gzip.GzipFile(fileobj=target, mode="wb", mtime=0) as compressed:
                shutil.copyfileobj(source, compressed)
        output.unlink()
    else:
        error = error or "native wrote no output"
    after = integrity(runner, plan, args, registered, task, case)
    samples = native.get("samples_ms", []) if isinstance(native, dict) else []
    measured = isinstance(samples, list) and len(samples) == 5 and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples)
    metadata_keys = ("load_ms", "warmup_ms", "samples_ms", "execution_info", "finite_outputs", "repeat_content_exact", "timer", "runtime")
    record = {"schema": "mesh-onnx.supplemental-graph-cell.v1", "requested": requested,
              "registration_sha256": registration_sha, "status": "measured" if measured else "NOT RUN",
              "configuration_valid": bool(diagnostic is not None and not diagnostic["configuration_errors"] and code == 0 and error is None),
              "error": error, "returncode": code, "diagnostics": diagnostic,
              "native": runner.json_safe({key: native.get(key) for key in metadata_keys}) if isinstance(native, dict) else {},
              "command": command, "environment": env, "cwd": str(REPO),
              "wall_seconds": time.monotonic() - started, "plugin_cache_empty_before": cache_empty,
              "integrity": {"before": before, "after": after}, "files": {}}
    for path in sorted(directory.iterdir()):
        if path.is_file():
            record["files"][path.name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    runner.write_new(directory / "record.json", record)
    runner.write_new(directory / "record-integrity.json", {"sha256": digest(directory / "record.json")})
    print(f"{task}/{case['case']}/r{round_number}-{device}: {record['status']}; configuration_valid={record['configuration_valid']}", flush=True)
    if interrupted:
        raise KeyboardInterrupt
    require(after["valid"], f"integrity changed; retained invalid cell: {directory}")
    return record


def raw_errors(reference, candidate):
    try:
        return raw_errors_checked(reference, candidate)
    except (KeyError, TypeError, ValueError, RuntimeError, OverflowError, struct.error) as error:
        return {"numeric_acceptance_threshold": None, "task_quality_verdict": "UNPROVEN",
                "structure_error": str(error), "outputs": {}}


def raw_errors_checked(reference, candidate):
    """All original output elements; no pass/fail derived from observed errors."""
    result = {"numeric_acceptance_threshold": None, "task_quality_verdict": "UNPROVEN", "outputs": {}}
    left = reference.get("content", {}).get("outputs", [])
    right = candidate.get("content", {}).get("outputs", [])
    if not left or [x["name"] for x in left] != [x["name"] for x in right]:
        result["structure_error"] = "original named output lists differ"
        return result
    for a, b in zip(left, right):
        if a["shape"] != b["shape"] or a["dtype"] != b["dtype"]:
            result["outputs"][a["name"]] = {"structure_error": "shape/dtype differ"}
            continue
        def values(tensor):
            return [struct.unpack("<f", struct.pack("<I", x))[0] for x in tensor["bits"]] if tensor["dtype"] == "float32" else tensor["data"]
        av, bv = values(a), values(b)
        require(len(av) == len(bv) == math.prod(a["shape"]), "output element count mismatch")
        pairs = [(x, y) for x, y in zip(av, bv) if math.isfinite(x) and math.isfinite(y)]
        errors = [abs(x - y) for x, y in pairs]
        relative = [abs(x - y) / abs(x) for x, y in pairs if x != 0]
        result["outputs"][a["name"]] = {"elements": len(av), "finite_pairs": len(pairs),
            "reference_nonfinite": sum(not math.isfinite(x) for x in av), "candidate_nonfinite": sum(not math.isfinite(x) for x in bv),
            "max_abs_error": max(errors, default=None), "mean_abs_error": statistics.mean(errors) if errors else None,
            "rmse": math.sqrt(statistics.mean(x*x for x in errors)) if errors else None,
            "max_relative_error_nonzero_reference": max(relative, default=None),
            "zero_reference_elements": sum(x == 0 for x in av),
            "changed_values": sum(x != y for x, y in pairs),
            "changed_bits": sum(x != y for x, y in zip(a["bits"], b["bits"])) if a["dtype"] == "float32" else None}
    return result


def metrics(rows, runner):
    # Retain every timed result, including incorrect or slower results. Flag
    # invalid configurations; never silently remove them from displayed timings.
    measured = [row for row in rows if row and row["status"] == "measured"]
    medians = [statistics.median(row["native"]["samples_ms"]) for row in measured]
    startup = [(row["requested"]["round"], row["native"].get("load_ms"), row["native"].get("warmup_ms", [])) for row in measured]
    startup = [(r, load + warm[0]) for r, load, warm in startup if type(load) in (int, float) and math.isfinite(load) and warm and type(warm[0]) in (int, float) and math.isfinite(warm[0])]
    counters = {key: sum((row.get("diagnostics") or {}).get("finite_guard", {}).get(key) or 0 for row in measured)
                for key in ("nonfinite_retries", "finite_recoveries", "nonfinite_cpu_retry_results", "cpu_routed_calls")}
    return {"expected_processes": 6, "measured_processes": len(measured), "complete": len(measured) == 6,
            "all_configurations_valid": len(measured) == 6 and all(row["configuration_valid"] for row in measured),
            "all_integrity_valid": len(measured) == 6 and all(all(x["valid"] for x in row["integrity"].values()) for row in measured),
            "cpu_workers": rows[0]["requested"]["cpu_threads"] if rows and rows[0] else None,
            "round_medians_ms": medians, "median_ms": statistics.median(medians) if medians else None,
            "pooled_p95_ms": runner.percentile([x for row in measured for x in row["native"]["samples_ms"]], .95) if measured else None,
            "sequential_rps": 1000 / statistics.median(medians) if medians else None,
            "first_process_load_plus_first_ms": next((value for r, value in startup if r == 1), None),
            "cached_fresh_process_load_plus_first_median_ms": statistics.median(value for r, value in startup if r > 1) if any(r > 1 for r, _ in startup) else None,
            "finite_guard_totals": counters,
            "finite_guard_counter_scope": "all 2 warmups + 5 timed runs per process; counters from execution_info, not log inference",
            "missing_telemetry_processes": sum(not row.get("diagnostics") or any(row["diagnostics"]["finite_guard"].get(key) is None for key in counters) for row in measured),
            "hardware_attribution": "UNPROVEN", "qualified_speed_claim": False}


def report(args, runner, registered):
    registration_sha = digest(args.out / "registration.json")
    summary = {"schema": "mesh-onnx.supplemental-graphs-summary.v1", "registration_sha256": registration_sha,
               "limits": LIMITS, "hardware_attribution": "UNPROVEN", "qualified_speed_claim": False,
               "include_in_six_model_full_task_aggregate": False, "cases": []}
    markdown = ["# Supplemental generic tensor API measurements", "", LIMITS, "",
                "All retained timings are shown, including invalid/incorrect results. No speed qualification or task-quality claim.", "",
                "| Model / case | Requested device | CPU workers | Processes | Median ms | p95 ms | Sequential RPS | Load+first ms | Cached load+first ms | CPU retries | Config / integrity valid | Hardware attribution |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for task in TASKS:
        for case in registered["cases"][task]["cases"]:
            rows, natives = {device: [] for device in ("cpu", "ane")}, {}
            for round_number in range(1, 7):
                for device in ("cpu", "ane"):
                    directory = args.out / "cells" / task / case["case"] / f"r{round_number}-{device}"
                    requested = {"task": task, "case": case["case"], "device": device, "cpu_threads": registered["workers"][task][device],
                                 "round": round_number, "warmups": 2, "iterations": 5, "inputs": case["tensor_bundle"]}
                    row = verify_record(directory, requested, registration_sha, runner) if directory.exists() else None
                    rows[device].append(row)
                    if row and (directory / "native.json.gz").is_file():
                        try:
                            native = read(directory / "native.json.gz")
                            diagnostics = validate_native(native, requested, registered)
                            require(diagnostics == row["diagnostics"], "retained diagnostic metadata differs from original output")
                            natives[(round_number, device)] = native
                        except (ValueError, KeyError, TypeError, RuntimeError, OverflowError) as error:
                            require(row["error"] is not None, f"unrecorded native validation failure: {error}")
            entry = {"task": task, "case": case["case"], "devices": {device: metrics(rows[device], runner) for device in rows},
                     "paired_raw_numeric_diagnostics": [], "cpu_repeat_raw_numeric_diagnostics": [],
                     "cell_statuses": {device: [{"round": i, "status": row["status"] if row else "NOT RUN", "error": row.get("error") if row else "missing cell",
                                                "diagnostics": row.get("diagnostics") if row else None} for i, row in enumerate(rows[device], 1)] for device in rows}}
            for round_number in range(1, 7):
                a, b = natives.get((round_number, "cpu")), natives.get((round_number, "ane"))
                if a and b:
                    entry["paired_raw_numeric_diagnostics"].append({"round": round_number, **raw_errors(a, b)})
                if round_number > 1 and a and (1, "cpu") in natives:
                    entry["cpu_repeat_raw_numeric_diagnostics"].append({"round": round_number, **raw_errors(natives[(1, "cpu")], a)})
            summary["cases"].append(entry)
            def fmt(value):
                return "—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)
            for device, row in entry["devices"].items():
                markdown.append("| " + " | ".join(map(fmt, [f"{task}/{case['case']}", "requested ANE" if device == "ane" else "CPU",
                    row["cpu_workers"], f"{row['measured_processes']}/6", row["median_ms"], row["pooled_p95_ms"], row["sequential_rps"],
                    row["first_process_load_plus_first_ms"], row["cached_fresh_process_load_plus_first_median_ms"], row["finite_guard_totals"]["nonfinite_retries"],
                    f"{row['all_configurations_valid']} / {row['all_integrity_valid']}", "UNPROVEN (distinct graph executable)" if device == "ane" else "CPU requested"])) + " |")
    markdown += ["", "Raw numeric diagnostics for every original named output, repeat changes, nonfinite values, and native retry telemetry are preserved in summary.json and each hashed native.json.gz. No numeric acceptance threshold is applied.", ""]
    # Timestamped immutable reports permit progress reports without replacing any evidence.
    report_dir = args.out / "reports" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    runner.write_new(report_dir / "summary.json", runner.json_safe(summary))
    (report_dir / "summary.md").write_text("\n".join(markdown))
    runner.write_new(report_dir / "integrity.json", {name: digest(report_dir / name) for name in ("summary.json", "summary.md")})
    print(f"Report: {report_dir / 'summary.md'}", flush=True)


def self_test():
    expected = [{"name": "all", "onnx_element_type": 1}]
    tensor = {"name": "all", "dtype": "float32", "shape": [2], "data": [1.0, -0.0], "bits": [0x3f800000, 0x80000000]}
    require(tensor_diagnostics([tensor], expected)["structure_valid"], "finite/signed-zero fixture rejected")
    bad = copy.deepcopy(tensor)
    bad["bits"][0], bad["data"][0] = 0x7fc00000, None
    require(tensor_diagnostics([bad], expected)["nonfinite_elements"] == 1, "nonfinite bits lost")
    require(not tensor_diagnostics([tensor, tensor], expected)["structure_valid"], "duplicate original output accepted")
    bad_shape = dict(tensor, shape=[3])
    require(not tensor_diagnostics([bad_shape], expected)["structure_valid"], "bad shape accepted")
    changed = copy.deepcopy(tensor)
    changed["bits"][0], changed["data"][0] = 0x40000000, 2.0
    error = raw_errors({"content": {"outputs": [tensor]}}, {"content": {"outputs": [changed]}})
    require(error["numeric_acceptance_threshold"] is None and error["outputs"]["all"]["max_abs_error"] == 1.0,
            "raw numeric diagnostic fixture failed")
    decimal = {"name": "all", "dtype": "float32", "shape": [1], "data": [0.1], "bits": [0x3dcccccd]}
    require(tensor_diagnostics([decimal], expected)["structure_valid"], "shortest-roundtrip native float32 decimal rejected")
    require("structure_error" in raw_errors({"content": {"outputs": [tensor]}}, {"content": {"outputs": []}}),
            "missing output diagnostic lost")
    # Minimal protobuf ModelProto.graph -> GraphProto.output -> ValueInfoProto.
    fixture = b"\x3a\x0d\x62\x0b\x0a\x01y\x12\x06\x0a\x04\x08\x01\x12\x00"
    with tempfile.TemporaryDirectory(prefix="registered-graphs-synthetic-") as temporary:
        path = Path(temporary) / "synthetic.onnx"
        path.write_bytes(fixture)
        require(model_declarations(path)["outputs"] == [{"name": "y", "onnx_element_type": 1}], "original ONNX declaration parser failed")
    self_test_lifecycle(tensor)
    print("PASS: synthetic output structures, float bits/nonfinite/signed zero, raw diagnostics, original ONNX declarations; 84 mocked cells/checkpoints/report, invalid timing retention, resume/tamper/partial rejection; no model/device execution")


def self_test_lifecycle(tensor):
    """Exercise orchestration with an in-memory process double; never spawn it."""
    def write_new(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(value, stream, allow_nan=False)
    def verify_file(item):
        path = Path(item["path"])
        return path.is_file() and digest(path) == item["sha256"] and path.stat().st_size == item["bytes"]
    fake_runner = SimpleNamespace(write_new=write_new, verify_file=verify_file, json_safe=lambda x: x,
                                  environment=lambda: {"synthetic": True},
                                  percentile=lambda values, fraction: sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)],
                                  stop_group=lambda _: (_ for _ in ()).throw(RuntimeError("unexpected synthetic stop")))
    captured, invalid = [], [True]
    class SyntheticProcess:
        def __init__(self, command, **kwargs):
            captured.append((command, kwargs["env"]))
            flags = dict(zip(command[1::2], command[2::2]))
            require("--diagnostics" not in flags and "--raw-cpu-optimization" not in flags, "diagnostic subprocess requested")
            self.pid, self.returncode = 123456789, 0
            # One failed cell with valid timing must remain in all summaries.
            if invalid[0]:
                self.returncode, invalid[0] = 1, False
            native = {"schema": "mesh-onnx.graph-benchmark.v1", "device": flags["--device"],
                      "cpu_threads": int(flags["--cpu-threads"]), "model": flags["--model"], "inputs": flags["--inputs"],
                      "diagnostic": False, "raw_cpu_optimization": None, "coreml_cpu_only": False,
                      "dimension_overrides": [], "profiles": [], "warmup_ms": [2., 1.], "samples_ms": [1., 2., 3., 4., 5.], "load_ms": 10.,
                      "declared_inputs": [{"name": "x"}], "declared_outputs": [{"name": "all"}],
                      "content": {"outputs": [tensor]}, "changed_outputs": [], "finite_outputs": True, "repeat_content_exact": True,
                      "execution_info": {"finite_guard": {"nonfinite_retries": 1, "finite_recoveries": 1,
                                                           "nonfinite_cpu_retry_results": 0, "cpu_routed_calls": 0}}}
            Path(flags["--output"]).write_text(json.dumps(native))
        def wait(self, **_):
            return self.returncode
    old_popen, old_refuse, old_integrity = subprocess.Popen, globals()["refuse_live_driver"], globals()["integrity"]
    try:
        subprocess.Popen = SyntheticProcess
        globals()["refuse_live_driver"] = lambda: None
        globals()["integrity"] = lambda *_: {"valid": True, "failures": []}
        with tempfile.TemporaryDirectory(prefix="registered-graphs-lifecycle-") as temporary, redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            args = SimpleNamespace(run=directory / "run", out=directory / "supplement", resume=False)
            registered = {"workers": {task: {"cpu": 2, "ane": 4} for task in TASKS}, "environment": {}, "cases": {}}
            for task, names in TASKS.items():
                registered["cases"][task] = {"model": str(directory / f"{task}.onnx"),
                    "original_declarations": {"inputs": [{"name": "x", "onnx_element_type": 1}],
                                              "outputs": [{"name": "all", "onnx_element_type": 1}]},
                    "cases": [{"case": name, "tensor_bundle": str(directory / f"{task}-{name}.json")} for name in names]}
            write_new(args.out / "registration.json", registered)
            plan = {"timeout_seconds": 1}
            first = None
            for round_number, order in enumerate(ORDER, 1):
                for task in TASKS:
                    for case in registered["cases"][task]["cases"]:
                        for device in order:
                            row = run_cell(args, fake_runner, plan, registered, task, case, device, round_number)
                            first = first or row
            require(len(captured) == 84 and first["status"] == "measured" and not first["configuration_valid"], "failed/slower cell was discarded")
            args.resume = True
            case = registered["cases"]["mobilenet"]["cases"][0]
            run_cell(args, fake_runner, plan, registered, "mobilenet", case, "cpu", 1)
            require(len(captured) == 84, "resume restarted a completed cell")
            report(args, fake_runner, registered)
            summary = read(next((args.out / "reports").glob("*/summary.json")))
            require(len(summary["cases"]) == 7 and summary["cases"][0]["devices"]["cpu"]["measured_processes"] == 6 and
                    not summary["cases"][0]["devices"]["cpu"]["all_configurations_valid"] and
                    summary["cases"][0]["devices"]["cpu"]["finite_guard_totals"]["nonfinite_retries"] == 6,
                    "summary lost invalid timing/retry telemetry")
            cell = args.out / "cells/mobilenet/scan/r1-cpu"
            with (cell / "native.json.gz").open("ab") as stream:
                stream.write(b"tamper")
            rejected = False
            try:
                run_cell(args, fake_runner, plan, registered, "mobilenet", case, "cpu", 1)
            except RuntimeError:
                rejected = True
            require(rejected and len(captured) == 84, "tampered native checkpoint accepted/restarted")
            partial = args.out / "cells/mobilenet/scan/r7-cpu"
            partial.mkdir(parents=True)
            rejected = False
            try:
                run_cell(args, fake_runner, plan, registered, "mobilenet", case, "cpu", 7)
            except RuntimeError:
                rejected = True
            require(rejected and len(captured) == 84, "partial cell restarted")
    finally:
        subprocess.Popen = old_popen
        globals()["refuse_live_driver"], globals()["integrity"] = old_refuse, old_integrity


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("collect", "report", "self-test"), required=True)
    parser.add_argument("--run", type=Path, default=ROOT / "registered-v13b", help="existing frozen full-task registered run")
    parser.add_argument("--out", type=Path, help="separate supplemental directory (default RUN/supplemental-generic-api)")
    parser.add_argument("--resume", action="store_true", help="verify/skip completed cells; never retry partial cells")
    args = parser.parse_args()
    if args.stage == "self-test":
        self_test()
        return
    args.run = args.run.resolve()
    args.out = (args.out or args.run / "supplemental-generic-api").resolve()
    require(args.out != args.run and not any(args.out == args.run / folder or args.run / folder in args.out.parents
            for folder in ("source", "bin", "cache", "tuning", "comparison", "aa", "default", "development", "development-aa")),
            "supplemental output must be separate from full-task records and caches")
    runner, plan = load_runner(args.run)
    with runner.locked(args.run):
        if args.stage == "collect":
            refuse_live_driver()
            registered = registration(args, runner, plan)
            args.out.mkdir(parents=True, exist_ok=True)
            runner.same_or_new(args.out / "registration.json", registered, args.resume)
            runner.same_or_new(args.out / "registration-integrity.json", {"sha256": digest(args.out / "registration.json")}, args.resume)
            snapshot = args.out / "collector.py"
            if snapshot.exists():
                require(args.resume and digest(snapshot) == digest(Path(__file__)), "collector snapshot changed")
            else:
                with snapshot.open("xb") as stream:
                    stream.write(Path(__file__).read_bytes())
            runner.same_or_new(args.out / "collector-integrity.json", {"sha256": digest(snapshot)}, args.resume)
            for round_number, order in enumerate(ORDER, 1):
                for task in TASKS:
                    for case in registered["cases"][task]["cases"]:
                        for device in order:
                            run_cell(args, runner, plan, registered, task, case, device, round_number)
        else:
            require(digest(args.out / "registration.json") == read(args.out / "registration-integrity.json")["sha256"], "supplemental registration changed")
            registered = read(args.out / "registration.json")
            require(registered["plan_sha256"] == digest(args.run / "plan.json"), "supplement belongs to another plan")
            require(digest(args.out / "collector.py") == read(args.out / "collector-integrity.json")["sha256"], "saved collector changed")
            require(digest(Path(__file__)) == digest(args.out / "collector.py"), "report collector differs from saved source")
        report(args, runner, registered)


if __name__ == "__main__":
    main()
