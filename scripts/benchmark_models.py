#!/usr/bin/env python3
"""Balanced native task comparisons. These are engine-timed, not HTTP/client timings."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time
import wave
from benchmark_zero_touch import ane_policy_errors, cpu_only_control

TASKS = ("indra", "clip", "whisper", "depth")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def numeric_errors(reference, actual):
    if len(reference) != len(actual) or not reference:
        return {"compatible": False}
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in reference + actual):
        return {"compatible": False, "finite": False}
    differences = [a - b for a, b in zip(actual, reference)]
    rmse = math.sqrt(sum(x * x for x in differences) / len(differences))
    span = max(reference) - min(reference)
    return {"compatible": True, "finite": True, "count": len(reference),
            "max_abs": max(abs(x) for x in differences), "rmse": rmse,
            "reference_range": span, "range_normalized_rmse": rmse / span if span else None}


def quality(task, reference, candidate):
    result = {"exact": reference == candidate}
    if task == "clip":
        expected = reference["scores"]
        actual = candidate["scores"]
        result["label_order_exact"] = [r["label"] for r in expected] == [r["label"] for r in actual]
        by_label = {row["label"]: row["score"] for row in actual}
        if set(by_label) == {row["label"] for row in expected}:
            result["score_errors"] = numeric_errors([r["score"] for r in expected], [by_label[r["label"]] for r in expected])
    elif task == "whisper":
        for field in ("text", "language", "generated_tokens"):
            result[f"{field}_exact"] = reference[field] == candidate[field]
    elif task == "depth":
        result["structure_exact"] = all(reference[k] == candidate[k] for k in ("width", "height", "units"))
        result["value_errors"] = numeric_errors(reference["values"], candidate["values"])
    return result


def run_cell(args, task, device, label, diagnostic=False):
    directory = args.out / task
    output = directory / f"{label}.json"
    threads = args.thread_settings.get(task, {}).get(device, args.cpu_threads if device == "cpu" else args.ane_cpu_threads)
    command = [str(args.binary.resolve()), "--task", task, "--model-dir", str((args.models_dir / task).resolve()),
               "--image", str(args.image.resolve()), "--audio", str(args.audio.resolve()),
               "--device", device, "--cpu-threads", str(threads),
               "--warmups", str(1 if diagnostic else args.warmups),
               "--iterations", str(1 if diagnostic else args.iterations), "--output", str(output.resolve())]
    if diagnostic:
        command += ["--diagnostics", str((directory / f"{device}-diagnostics").resolve())]
    env = dict(os.environ, ONNX_ANE_CACHE_DIR=str(args.cache_dir.resolve()))
    start = time.monotonic()
    with (directory / f"{label}.log").open("w") as log:
        try:
            process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            if process.returncode:
                raise RuntimeError(f"native benchmark exited {process.returncode}")
            result = json.loads(output.read_text())
            if (result["task"], result["device"], result["cpu_threads"], result["diagnostic"]) != (task, device, threads, diagnostic):
                raise RuntimeError("resolved configuration differs from the registered plan")
        except (subprocess.TimeoutExpired, RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
            failure = {"task": task, "device": device, "status": "NOT RUN", "error": str(error),
                       "log": f"{task}/{label}.log", "wall_ms": (time.monotonic() - start) * 1000}
            write(directory / f"{label}-error.json", failure)
            print(f"{task}/{label}: NOT RUN: {error}", flush=True)
            return failure
    result["status"] = "measured"
    result["configuration_errors"] = ane_policy_errors(result, device, env)
    result["configuration_valid"] = not result["configuration_errors"]
    print(f"{task}/{label}: load {result['load_ms']:.1f} ms; median {statistics.median(result['samples_ms']):.1f} ms", flush=True)
    return result


def trace_providers(directory):
    providers = Counter()
    graphs = {}
    for path in sorted(directory.glob("*.json")):
        counts = Counter()
        for event in json.loads(path.read_text()):
            provider = event.get("args", {}).get("provider")
            if provider:
                counts[provider] += 1
        providers.update(counts)
        graphs[path.name] = {"provider_events": dict(counts), "sha256": digest(path)}
    return {"provider_events": dict(providers), "graphs": graphs,
            "coreml_executed": providers["CoreMLExecutionProvider"] > 0,
            "unexpected_providers": sorted(set(providers) - {"CPUExecutionProvider", "CoreMLExecutionProvider"}),
            "limitation": "Executed Core ML provider events do not prove ANE hardware execution. Core ML can also execute on CPU."}


def summarize_task(args, task, records, diagnostic):
    usable = {device: [r for r in records[device] if r.get("status") == "measured"] for device in ("cpu", "ane")}
    reference = usable["cpu"][0]["content"] if usable["cpu"] else None
    quality_rows = []
    for device in ("cpu", "ane"):
        for index, row in enumerate(records[device]):
            if row.get("status") != "measured":
                continue
            comparison = quality(task, reference, row["content"]) if reference is not None else {"exact": False, "reason": "CPU reference unavailable"}
            comparison.update({"device": device, "round": index + 1,
                               "repeat_exact": row["repeat_content_exact"], "finite": row["finite_outputs"]})
            quality_rows.append(comparison)
    exact = bool(quality_rows) and all(row["exact"] and row["repeat_exact"] and row["finite"] for row in quality_rows)
    result = {"task": task, "quality_exact": exact, "quality_comparisons": quality_rows,
              "status": "measured" if all(len(usable[d]) == args.rounds for d in usable) else "INCOMPLETE",
              "configurations": {}, "diagnostics": diagnostic}
    policy_errors = [error for row in usable["ane"] for error in
                     (row.get("configuration_errors") or ane_policy_errors(row, "ane"))]
    result["ane_policy_valid"] = not policy_errors
    result["ane_policy_errors"] = policy_errors
    for device, rows in usable.items():
        if not rows:
            result["configurations"][device] = {"status": "NOT RUN"}
            continue
        medians = [statistics.median(row["samples_ms"]) for row in rows]
        samples = [sample for row in rows for sample in row["samples_ms"]]
        rss = [row["peak_rss_bytes"] for row in rows if row.get("peak_rss_bytes") is not None]
        result["configurations"][device] = {
            "cpu_only_control": any(cpu_only_control(row) for row in rows) or (device == "ane" and bool(policy_errors)),
            "cpu_threads": rows[0]["cpu_threads"],
            "completed_rounds": len(rows), "round_medians_ms": medians,
            "median_ms": statistics.median(medians), "pooled_p95_ms": percentile(samples, 0.95),
            "sequential_requests_per_second": 1000 / statistics.median(medians),
            "median_load_ms": statistics.median(row["load_ms"] for row in rows),
            "fresh_process_load_plus_first_ms": [row["load_ms"] + row["warmup_ms"][0] for row in rows],
            "median_peak_rss_bytes": statistics.median(rss) if rss else None,
            "max_peak_rss_bytes": max(rss) if rss else None,
        }
        if task == "whisper":
            with wave.open(str(args.audio), "rb") as stream:
                seconds = stream.getnframes() / stream.getframerate()
            result["configurations"][device]["audio_seconds"] = seconds
            result["configurations"][device]["real_time_factor"] = statistics.median(medians) / (seconds * 1000)
    if result["status"] == "measured":
        cpu = result["configurations"]["cpu"]["round_medians_ms"]
        ane = result["configurations"]["ane"]["round_medians_ms"]
        rng = random.Random(0)
        ratios = []
        for _ in range(10000):
            indices = [rng.randrange(args.rounds) for _ in range(args.rounds)]
            ratios.append(statistics.median(cpu[i] for i in indices) / statistics.median(ane[i] for i in indices))
        ratios.sort()
        ci = [ratios[249], ratios[9749]]
        result.update({"cpu_over_ane_ratio": statistics.median(cpu) / statistics.median(ane) if not policy_errors else None,
                       "diagnostic_cpu_over_candidate_ratio": statistics.median(cpu) / statistics.median(ane),
                       "paired_round_bootstrap_ci95": ci if not policy_errors else [],
                       "timing_verdict": "UNQUALIFIED CPUOnly control" if policy_errors else "improved" if ci[0] > 1.02 else "regressed" if ci[1] < 1 / 1.02 else "inconclusive",
                       "quality_verdict": "PASS (exact declared outputs)" if exact else "FAIL (output differences; timings retained)",
                       "speed_claim": "UNPROVEN until quality and separate ANE hardware/placement evidence qualify this configuration"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/models_bench"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--image", type=Path, default=Path("tests/fixtures/scan.png"))
    parser.add_argument("--audio", type=Path, default=Path("tests/fixtures/speech.wav"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--ane-cpu-threads", type=int, default=4)
    parser.add_argument("--thread-settings", type=Path, help="JSON task -> cpu/ane -> CPU thread count; overrides global defaults")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--diagnostics-after", action="store_true")
    args = parser.parse_args()
    args.thread_settings = json.loads(args.thread_settings.read_text()) if args.thread_settings else {}
    for task, values in args.thread_settings.items():
        if task not in TASKS or any(device not in {"cpu", "ane"} or not isinstance(count, int) or not 1 <= count <= 256 for device, count in values.items()):
            parser.error("thread settings must map known tasks and cpu/ane devices to counts between 1 and 256")
    if args.rounds < 4 or args.rounds % 2 or args.warmups < 1 or args.iterations < 3:
        parser.error("use even rounds >=4, warmups >=1, iterations >=3")
    if not 1 <= args.cpu_threads <= 256 or not 1 <= args.ane_cpu_threads <= 256:
        parser.error("CPU thread counts must be between 1 and 256")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.cache_dir is None:
        args.cache_dir = args.out / "cache"
    sources = [Path("Cargo.toml"), Path("Cargo.lock"), *Path("src").rglob("*.rs"),
               *Path("examples").glob("*.rs"), Path(__file__), Path("scripts/fetch_benchmark_models.py"), Path("scripts/benchmark_zero_touch.py")]
    plan = {"created_utc": datetime.now(timezone.utc).isoformat(), "tasks": args.tasks,
            "order": [["cpu", "ane"] if i % 2 == 0 else ["ane", "cpu"] for i in range(args.rounds)],
            "rounds": args.rounds, "warmups": args.warmups, "iterations": args.iterations,
            "cpu_threads_by_device": {"cpu": args.cpu_threads, "ane": args.ane_cpu_threads},
            "thread_settings": args.thread_settings,
            "timer": "engine-timed complete native task; file reads, image decoding, session load and JSON snapshots excluded; Whisper WAV decoding and feature extraction included",
            "memory": "Process peak RSS, including native runtime/model and benchmark input/snapshot allocations; platform support in each record",
            "quality_contract": "Exact complete OCR/Whisper content, exact CLIP labels/scores, exact depth dimensions/values; finite and repeat-exact. Numeric deviations and discrete agreement are retained separately; no speed claim from changed-output rows.",
            "decision_rule": "median paired round ratio CPU/ANE, seeded10000 paired bootstrapCI95; >1.02 lower bound for improved, <1/1.02 upper bound for regressed; quality and independent hardware proof required for speed claim",
            "precision": "Original FP32 files, Indra's adapter-specific FP16 recognition; generic Core ML may use FP16 internally. Cross-precision comparison with declared-output quality checks.",
            "cache": "Plugin cache directory shared across rounds; first process can compile, later processes reuse disk caches. Warmups and first-use cost retained. OS caches are not flushed.",
            "hardware": {"machine": platform.machine(), "os": platform.platform(),
                         "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() if platform.system() == "Darwin" else platform.processor()},
            "binary_sha256": digest(args.binary), "image_sha256": digest(args.image), "audio_sha256": digest(args.audio),
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "source_files_sha256": {str(p): digest(p) for p in sorted(set(sources))},
            "assets": {task: json.loads((args.models_dir / task / "assets.json").read_text()) for task in args.tasks}}
    for task, manifest in plan["assets"].items():
        for entry in manifest["files"]:
            path = args.models_dir / task / entry["file"]
            if digest(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
                raise RuntimeError(f"asset changed: {task}/{entry['file']}")
    write(args.out / "plan.json", plan)
    results = {}
    for task in args.tasks:
        (args.out / task).mkdir()
        records = {"cpu": [], "ane": []}
        for round_index, order in enumerate(plan["order"]):
            for device in order:
                records[device].append(run_cell(args, task, device, f"r{round_index + 1}-{device}"))
        # Profilers never overlap a timed cell; per-task diagnostics happen only
        # after all its timed rounds. Their latency samples are never summarized.
        diagnostics = {}
        if args.diagnostics_after:
            for device in ("cpu", "ane"):
                run = run_cell(args, task, device, f"{device}-diagnostic", diagnostic=True)
                diagnostics[device] = trace_providers(args.out / task / f"{device}-diagnostics") if run.get("status") == "measured" else run
        result = summarize_task(args, task, records, diagnostics)
        write(args.out / task / "summary.json", result)
        results[task] = result
    binary_unchanged = digest(args.binary) == plan["binary_sha256"]
    sources_unchanged = all(digest(Path(name)) == sha for name, sha in plan["source_files_sha256"].items())
    report = {"models": results, "binary_unchanged": binary_unchanged, "sources_unchanged": sources_unchanged,
              "limits": ["one fixture per task, no task-accuracy corpus", "native timers, not serving/client latency or concurrent throughput", "pooled p95 is descriptive across dependent requests, only medians get round-level bootstrap", "uncontrolled local desktop background load and clocks", "CPU and Core ML may differ internally in precision", "hardware ANE execution must be proved in a separate capture"]}
    write(args.out / "summary.json", report)
    print(json.dumps({task: {"status": row["status"], "quality_exact": row["quality_exact"],
                            "cpu_over_ane_ratio": row.get("cpu_over_ane_ratio"), "configurations": row["configurations"]} for task, row in results.items()}, indent=2))
    if not binary_unchanged or not sources_unchanged:
        raise RuntimeError("source or binary changed during measurement; records retained but unqualified")
    if any(row["status"] != "measured" for row in results.values()):
        raise RuntimeError("some configurations could not run; see retained error records")
    if any(not row["ane_policy_valid"] for row in results.values()):
        raise RuntimeError("CPUOnly controls cannot qualify as ANE; all timings and outputs retained")


if __name__ == "__main__":
    main()
