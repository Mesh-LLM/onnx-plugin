#!/usr/bin/env python3
"""Collect serial, untimed placement and ANE hardware evidence for a registered run."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from benchmark_zero_touch import IneligibleAneControl, ane_policy_errors

TASKS = ("indra", "clip", "whisper", "depth")


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(command, log, env, timeout=900, output=None):
    """A timeout stops only this command's owned process group, retaining logs."""
    with log.open("w") as stderr:
        stdout = output.open("w") if output is not None else stderr
        try:
            process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr,
                                       start_new_session=os.name == "posix")
            try:
                code = process.wait(timeout=timeout)
            except BaseException:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name != "posix":
                        process.kill()
                # The wrapper may exit before a descendant that ignored SIGTERM.
                # This isolated group belongs to this command, not the caller.
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait(timeout=30)
                raise
            require(code == 0, f"command exited {code}; see {log}")
        finally:
            if output is not None:
                stdout.close()


def threads(plan, task, device):
    value = plan.get("thread_settings", {}).get(task, {}).get(device)
    if value is None:
        value = plan.get("cpu_threads_by_device", {}).get(device)
    require(isinstance(value, int) and 1 <= value <= 256,
            f"missing or invalid registered {task}/{device} CPU thread count")
    return value


def expected(plan, task, device):
    return {"task": task, "device": device, "cpu_threads": threads(plan, task, device),
            "binary_sha256": plan["binary_sha256"],
            "image_sha256": plan["image_sha256"], "audio_sha256": plan["audio_sha256"]}


def validate_fields(actual, wanted, label):
    for key, value in wanted.items():
        require(actual.get(key) == value, f"{label}: registered {key} mismatch")
    errors = ane_policy_errors(actual, wanted.get("device", actual.get("device")))
    if errors:
        raise IneligibleAneControl(f"{label}: {'; '.join(errors)}")


def diagnostic(args, plan, task, device, directory, env):
    result = directory / f"{device}-diagnostic.json"
    metadata = directory / f"{device}-diagnostic-metadata.json"
    traces = directory / f"{device}-diagnostics"
    wanted = expected(plan, task, device)
    log = directory / f"{device}-diagnostic.log"
    if result.exists() or metadata.exists() or traces.exists() or log.exists():
        require(args.resume and result.is_file() and metadata.is_file(),
                f"partial existing diagnostic retained at {directory}/{device}-diagnostic*; inspect it and use a fresh output directory")
        stored = read(metadata)
        validate_fields(stored, wanted, str(metadata))
        validate_fields(read(result), {key: wanted[key] for key in ("task", "device", "cpu_threads")}, str(result))
        require(sha(result) == stored.get("result_sha256"), f"diagnostic result changed: {result}")
        require(all(sha(traces / name) == digest for name, digest in stored.get("trace_sha256", {}).items()),
                f"diagnostic traces changed: {traces}")
        print(f"Preserved completed diagnostic {task}/{device}", flush=True)
        return
    print(f"Diagnostic {task}/{device}", flush=True)
    run([str(args.binary.resolve()), "--task", task, "--device", device,
         "--cpu-threads", str(wanted["cpu_threads"]), "--model-dir", str((args.models_dir / task).resolve()),
         "--warmups", "1", "--iterations", "1", "--diagnostics", str(traces.resolve()),
         "--output", str(result.resolve())], log, env)
    validate_fields(read(result), {key: wanted[key] for key in ("task", "device", "cpu_threads")}, str(result))
    write(metadata, dict(wanted, result_sha256=sha(result),
                         trace_sha256={p.name: sha(p) for p in sorted(traces.glob("*.json"))}))


def providers(directory):
    counts = Counter()
    executed = set()
    traces = {}
    for path in sorted(directory.glob("*.json")):
        graph = path.stem.rsplit("_", 2)[0]
        per_graph = Counter()
        for event in read(path):
            arguments = event.get("args", {})
            provider = arguments.get("provider")
            if provider:
                per_graph[provider] += 1
                name = arguments.get("op_name", "")
                if provider == "CoreMLExecutionProvider" and "CoreML_" in name:
                    executed.add((graph, name.rsplit("_", 1)[-1]))
        counts.update(per_graph)
        traces[path.name] = {"provider_events": dict(per_graph), "sha256": sha(path)}
    return counts, executed, traces


def placement(args, plan, task, directory, env):
    summary = directory / "placement-summary.json"
    if summary.exists():
        require(args.resume, f"placement output already exists: {summary}")
        proof = read(summary)
        validate_fields(proof, {"task": task, "binary_sha256": plan["binary_sha256"]}, str(summary))
        for device in ("cpu", "ane"):
            validate_fields(read(directory / f"{device}-diagnostic.json"),
                            {key: value for key, value in expected(plan, task, device).items()
                             if key in ("task", "device", "cpu_threads")}, str(summary))
        require(sha(directory / "placement.json") == proof.get("placement_sha256"), f"placement plan changed: {summary}")
        require(all(sha(directory / "ane-diagnostics" / name) == trace["sha256"]
                    for name, trace in proof.get("traces", {}).items()), f"placement traces changed: {summary}")
        print(f"Preserved completed placement {task}", flush=True)
        return
    for device in ("cpu", "ane"):
        diagnostic(args, plan, task, device, directory, env)
    counts, executed, traces = providers(directory / "ane-diagnostics")
    cpu_counts, _, cpu_traces = providers(directory / "cpu-diagnostics")
    output = directory / "placement.json"
    require(not output.exists() and not (directory / "placement.log").exists(),
            f"partial placement plan/log retained at {directory}; inspect it and use a fresh output directory")
    if executed:
        print(f"Compute plans {task}", flush=True)
        run([str(args.placement_tool.resolve()), str((directory / "ane-diagnostics/models").resolve())],
            directory / "placement.log", env, output=output)
    else:
        write(output, {"compute_units": "CPUAndNeuralEngine", "models": []})
    plans = read(output)
    matched, preferred, all_devices, by_graph = set(), Counter(), Counter(), {}
    for model in plans["models"]:
        graph, _, partition = model["model"].split("/")[:3]
        key = (graph, partition.split("_")[0])
        per_graph = Counter(operation["preferred_device"] for operation in model["operations"])
        all_devices.update(per_graph)
        if key in executed:
            matched.add(key)
            preferred.update(per_graph)
            by_graph.setdefault(graph, Counter()).update(per_graph)
    proof = {"task": task, "binary_sha256": plan["binary_sha256"], "compute_units": plans["compute_units"],
             "cpu_threads_by_device": {device: threads(plan, task, device) for device in ("cpu", "ane")},
             "executed_coreml_partitions": sorted(executed), "unmatched_executed_partitions": sorted(executed - matched),
             "executed_preferred_device_counts": dict(preferred), "plan_counts_by_graph": {g: dict(c) for g, c in by_graph.items()},
             "provider_events": dict(counts), "cpu_provider_events": dict(cpu_counts),
             "cpu_only": set(cpu_counts) == {"CPUExecutionProvider"}, "gpu_ops": all_devices["gpu"],
             "unexpected_providers": sorted((set(counts) | set(cpu_counts)) - {"CPUExecutionProvider", "CoreMLExecutionProvider"}),
             "traces": traces, "cpu_traces": cpu_traces, "placement_sha256": sha(output),
             "limit": "Preferred devices in plans of executed partitions, not actual hardware execution or utilization."}
    write(summary, proof)


def hardware(args, plan, task, device, directory, env):
    output = directory / f"hardware-{device}"
    summary = output / "hardware-summary.json"
    wanted = expected(plan, task, device)
    if output.exists() or (directory / f"hardware-{device}.log").exists():
        require(args.resume and summary.is_file(),
                f"partial capture retained at {output}; inspect logs and use a fresh output directory; no automatic restart")
        report = read(summary)
        validate_fields(report, wanted, str(summary))
        require(bool(report.get("schemas")), f"capture has no exported hardware tables: {summary}")
        for schema, table in report["schemas"].items():
            require(sha(output / f"{schema}.xml") == table.get("xml_sha256"), f"hardware XML changed: {summary}")
        print(f"Preserved completed hardware {task}/{device}", flush=True)
        return
    print(f"Hardware {task}/{device}", flush=True)
    run([sys.executable, "scripts/trace_models.py", "--task", task, "--device", device,
         "--cpu-threads", str(wanted["cpu_threads"]), "--model-dir", str((args.models_dir / task).resolve()),
         "--binary", str(args.binary.resolve()), "--recording-mode", "neural-engine", "--out", str(output.resolve())],
        directory / f"hardware-{device}.log", env, timeout=2400)
    validate_fields(read(summary), wanted, str(summary))
    require(bool(read(summary).get("schemas")), f"capture has no exported hardware tables: {summary}")


def verify_assets(args, plan, tasks):
    for task in tasks:
        files = plan.get("assets", {}).get(task, {}).get("files", [])
        require(bool(files), f"registered assets missing for {task}")
        for entry in files:
            relative = Path(entry["file"])
            require(not relative.is_absolute() and ".." not in relative.parts,
                    f"asset path must stay within the model bundle: {relative}")
            path = args.models_dir / task / relative
            require(path.is_file() and path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"],
                    f"model asset differs from registered comparison: {task}/{relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/models_bench"))
    parser.add_argument("--placement-tool", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--resume", action="store_true", help="Preserve verified completed stages; partial failed stages are retained and reported, never silently restarted")
    args = parser.parse_args()
    plan = read(args.comparison / "plan.json")
    tasks = args.tasks or plan.get("tasks", list(TASKS))
    require(all(task in plan.get("tasks", []) for task in tasks), "requested task absent from registered comparison")
    require(sha(args.binary) == plan["binary_sha256"], "benchmark binary differs from registered comparison")
    for key, path in [("image_sha256", Path("tests/fixtures/scan.png")), ("audio_sha256", Path("tests/fixtures/speech.wav"))]:
        require(sha(path) == plan.get(key), f"registered {key} differs from default fixture; trace_models.py uses repository defaults")
    verify_assets(args, plan, tasks)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    env = dict(os.environ, ONNX_ANE_CACHE_DIR=str(args.cache_dir.resolve()))
    registration = {"binary_sha256": plan["binary_sha256"],
                    "comparison_plan_sha256": sha(args.comparison / "plan.json"),
                    "image_sha256": plan["image_sha256"], "audio_sha256": plan["audio_sha256"],
                    "cpu_threads": {task: {device: threads(plan, task, device) for device in ("cpu", "ane")} for task in plan["tasks"]}}
    registration_path = args.out / "collection-plan.json"
    if registration_path.exists():
        validate_fields(read(registration_path), registration, str(registration_path))
    else:
        write(registration_path, registration)
    results = {}
    for task in tasks:
        directory = args.out / task
        directory.mkdir(exist_ok=args.resume)
        stages = [("placement", lambda: placement(args, plan, task, directory, env))]
        stages += [(f"hardware-{device}", lambda device=device: hardware(args, plan, task, device, directory, env)) for device in ("cpu", "ane")]
        results[task] = {}
        for stage, collect in stages:
            try:
                require(sha(args.binary) == plan["binary_sha256"], "registered executable changed before evidence stage")
                collect()
                require(sha(args.binary) == plan["binary_sha256"], "registered executable changed during evidence stage")
                results[task][stage] = {"status": "complete"}
            except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                failure = {"status": "INELIGIBLE CONTROL" if isinstance(error, IneligibleAneControl) else "NOT RUN", "task": task, "stage": stage, "error": str(error),
                           "error_type": type(error).__name__, "binary_sha256": plan["binary_sha256"],
                           "limits": "Logs and partial output directories are retained. Failed jobs are not silently restarted."}
                # A new numbered error preserves every failed resume attempt.
                index = 1
                while (directory / f"{stage}-error-{index}.json").exists():
                    index += 1
                write(directory / f"{stage}-error-{index}.json", failure)
                results[task][stage] = failure
                print(f"{task}/{stage}: NOT RUN: {error}", flush=True)
    unchanged = sha(args.binary) == plan["binary_sha256"]
    fixtures_unchanged = all(sha(path) == plan[key] for key, path in [
        ("image_sha256", Path("tests/fixtures/scan.png")), ("audio_sha256", Path("tests/fixtures/speech.wav"))])
    asset_error = None
    try:
        verify_assets(args, plan, tasks)
        assets_unchanged = True
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        assets_unchanged = False
        asset_error = str(error)
    complete = unchanged and fixtures_unchanged and assets_unchanged and all(stage["status"] == "complete" for task in results.values() for stage in task.values())
    report = {"binary_sha256": plan["binary_sha256"], "binary_unchanged": unchanged, "fixtures_unchanged": fixtures_unchanged, "assets_unchanged": assets_unchanged, "asset_error": asset_error, "complete": complete, "tasks": results,
              "limits": "Evidence only; diagnostic/instrumented timings are excluded from latency claims. CPU fallback and zero ANE activity remain valid measured outcomes, not proof of ANE acceleration."}
    index = 1
    while (args.out / f"collection-summary-attempt-{index}.json").exists():
        index += 1
    write(args.out / f"collection-summary-attempt-{index}.json", report)
    write(args.out / "collection-summary.json", report)
    require(complete, "evidence collection incomplete; see structured NOT RUN records and retained logs")


if __name__ == "__main__":
    main()
