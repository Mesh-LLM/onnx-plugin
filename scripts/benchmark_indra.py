#!/usr/bin/env python3
"""Fresh-process, balanced CPU/ANE rounds. Native OCR timings, not HTTP latency."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
from benchmark_zero_touch import ane_policy_errors


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def run_cell(args, device, label, diagnostic=False):
    output = args.out / f"{label}.json"
    threads = args.cpu_threads if device == "cpu" else args.ane_threads
    command = [str(args.binary.resolve()), "--model-dir", str(args.model_dir.resolve()),
               "--image", str(args.image.resolve()), "--threads", str(threads),
               "--device", device, "--warmups", str(1 if diagnostic else args.warmups),
               "--iterations", str(1 if diagnostic else args.iterations), "--output", str(output.resolve())]
    if diagnostic:
        directory = "diagnostics" if device == "ane" else "cpu-diagnostics"
        command += ["--diagnostics", str((args.out / directory).resolve())]
    with (args.out / f"{label}.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    result = json.loads(output.read_text())
    if result["diagnostic"] != diagnostic or result["device"] != device or result["threads"] != threads:
        raise RuntimeError("resolved configuration differs from benchmark plan")
    result["ane_policy_errors"] = ane_policy_errors(result, device, os.environ)
    print(f"{label}: load {result['load_ms']:.1f} ms; median {statistics.median(result['samples_ms']):.1f} ms", flush=True)
    return result


def placement(args):
    command = [str(args.placement_tool.resolve()), str((args.out / "diagnostics/models").resolve())]
    with (args.out / "placement.json").open("w") as output, (args.out / "placement.log").open("w") as log:
        subprocess.run(command, stdout=output, stderr=log, check=True, timeout=600)
    plans = json.loads((args.out / "placement.json").read_text())
    # ORT's trace shows which fused Core ML partitions actually executed.
    # Join their graph/partition identity to that partition's compute plan.
    executed = set()
    traces = {}
    for path in sorted((args.out / "diagnostics").glob("*.json")):
        graph = path.stem.rsplit("_", 2)[0]
        events = json.loads(path.read_text())
        providers = Counter()
        for event in events:
            provider = event.get("args", {}).get("provider")
            if provider:
                providers[provider] += 1
                if provider == "CoreMLExecutionProvider":
                    name = event.get("args", {}).get("op_name", "")
                    if "_CoreML_" in name:
                        executed.add((graph, name.rsplit("_", 1)[-1]))
        traces[graph] = {"provider_events": dict(providers), "sha256": digest(path)}
    counts = defaultdict(Counter)
    executed_counts = defaultdict(Counter)
    executed_ane_convolutions = 0
    for model in plans["models"]:
        graph, graph_hash, partition = model["model"].split("/")[:3]
        counts[graph].update(operation["preferred_device"] for operation in model["operations"])
        partition_id = partition.split("_")[0]
        if (graph, partition_id) in executed:
            executed_counts[graph].update(operation["preferred_device"] for operation in model["operations"])
            executed_ane_convolutions += sum(operation["preferred_device"] == "ane" and operation["operation"].rsplit(".", 1)[-1] in {"conv", "convolution"} for operation in model["operations"])
    unexpected_providers = {provider for trace in traces.values() for provider in trace["provider_events"]} - {"CPUExecutionProvider", "CoreMLExecutionProvider"}
    return {"compute_units": plans["compute_units"], "plan_counts_by_graph": dict(counts),
            "executed_partition_plan_counts": dict(executed_counts),
            "executed_ane_convolutions": executed_ane_convolutions,
            "placement_pass": executed_ane_convolutions > 0 and not unexpected_providers and all(counts[graph]["gpu"] == 0 for graph in counts),
            "execution_traces": traces, "executed_coreml_partitions": sorted(executed),
            "placement_sha256": digest(args.out / "placement.json"),
            "limitation": "Compute-plan preferred devices are placement evidence, not hardware-counter measurements. Unused recognizer graphs are excluded from the execution claim."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/indra_bench"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=Path("tests/fixtures/scan.png"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--placement-tool", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--ane-threads", type=int)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    args.cpu_threads = args.cpu_threads if args.cpu_threads is not None else args.threads
    args.ane_threads = args.ane_threads if args.ane_threads is not None else args.threads
    if args.rounds < 4 or args.rounds % 2 or args.warmups < 1 or args.iterations < 3:
        parser.error("use an even number of rounds >=4, at least one warmup and three measured iterations")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "rounds": args.rounds,
        "order": [["cpu", "ane"] if i % 2 == 0 else ["ane", "cpu"] for i in range(args.rounds)],
        "threads": args.threads, "warmups": args.warmups, "iterations": args.iterations,
        "threads_by_device": {"cpu": args.cpu_threads, "ane": args.ane_threads},
        "timer": "engine-timed; grayscale pixels to complete OCR page; excludes image decode and session loading",
        "quality_contract": "exact text, Markdown, line text/order, block labels, rotation and vertical flag, across devices and iterations; finite confidence and boxes",
        "placement_contract": "executed Core ML partition whose compute plan prefers ANE for at least one convolution; no GPU provider or allowed GPU compute units",
        "decision_rule": "ratio = median CPU round latency / median ANE round latency; 95% paired round bootstrap; speedup only if lower CI >1.02 and quality + placement pass",
        "numerics": "identical original FP32 assets; native preparation prunes unused recognizer outputs for both paths; ANE recognizers use FP16 MLPrograms at exact input shapes; geometry, script and layout remain original FP32 CPU; exact fixture content required",
        "hardware": {"machine": platform.machine(), "os": platform.platform(),
                     "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                     "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))},
        "binary_sha256": digest(args.binary), "image_sha256": digest(args.image),
        "assets": {path.name: digest(path) for path in sorted(args.model_dir.iterdir()) if path.suffix in {".onnx", ".json"}},
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"])).hexdigest(),
        "source_files_sha256": {str(path): digest(path) for path in sorted([
            Path("Cargo.toml"), Path("Cargo.lock"), Path("scripts/benchmark_zero_touch.py"), *Path("src").rglob("*.rs"),
            *Path("examples").rglob("*.rs"), Path("scripts/benchmark_indra.py"), Path("scripts/coreml_placement.swift")])},
    }
    write(args.out / "plan.json", plan)  # Register before measuring.
    rounds = {"cpu": [], "ane": []}
    loads = {"cpu": [], "ane": []}
    warmups = {"cpu": [], "ane": []}
    reference = None
    quality = True
    policy_errors = []
    for index, devices in enumerate(plan["order"]):
        for device in devices:
            result = run_cell(args, device, f"r{index + 1}-{device}")
            policy_errors.extend(result["ane_policy_errors"])
            if reference is None:
                reference = result["content"]
            quality &= result["content"] == reference and result.get("repeat_content_exact", True) and result.get("finite_outputs", True)
            rounds[device].append(statistics.median(result["samples_ms"]))
            loads[device].append(result["load_ms"])
            warmups[device].append(result["warmup_ms"])
    cpu_diagnostic = run_cell(args, "cpu", "cpu-diagnostic", diagnostic=True)
    quality &= cpu_diagnostic["content"] == reference and cpu_diagnostic.get("repeat_content_exact", True) and cpu_diagnostic.get("finite_outputs", True)
    cpu_providers = Counter()
    for path in (args.out / "cpu-diagnostics").glob("*.json"):
        for event in json.loads(path.read_text()):
            provider = event.get("args", {}).get("provider")
            if provider:
                cpu_providers[provider] += 1
    cpu_placement = set(cpu_providers) == {"CPUExecutionProvider"}
    write(args.out / "cpu-placement.json", {"provider_events": dict(cpu_providers), "cpu_only": cpu_placement})
    diagnostic = run_cell(args, "ane", "ane-diagnostic", diagnostic=True)
    policy_errors.extend(diagnostic["ane_policy_errors"])
    quality &= diagnostic["content"] == reference and diagnostic.get("repeat_content_exact", True) and diagnostic.get("finite_outputs", True)
    proof = placement(args)
    proof['ane_policy_valid'] = not policy_errors
    proof['ane_policy_errors'] = policy_errors
    if policy_errors:
        proof['diagnostic_original_placement_pass'] = proof['placement_pass']
        proof['placement_pass'] = False
    write(args.out / "placement-summary.json", proof)
    rng = random.Random(0)
    bootstrap = []
    for _ in range(10000):
        indices = [rng.randrange(args.rounds) for _ in range(args.rounds)]
        bootstrap.append(statistics.median(rounds["cpu"][i] for i in indices) / statistics.median(rounds["ane"][i] for i in indices))
    bootstrap.sort()
    ci = [bootstrap[249], bootstrap[9749]]
    eligible = quality and cpu_placement and proof["placement_pass"] and not policy_errors
    timing_verdict = "improved" if ci[0] > 1.02 else "regressed" if ci[1] < 1 / 1.02 else "inconclusive"
    result = {"quality_exact": quality, "cpu_only": cpu_placement, "placement_pass": proof["placement_pass"], "round_medians_ms": rounds, "load_ms": loads, "warmup_ms": warmups,
              "median_ms": {device: statistics.median(values) for device, values in rounds.items()},
              "cpu_over_ane_ratio": statistics.median(rounds["cpu"]) / statistics.median(rounds["ane"]) if not policy_errors else None,
              "diagnostic_cpu_over_candidate_ratio": statistics.median(rounds["cpu"]) / statistics.median(rounds["ane"]),
              "ane_policy_valid":not policy_errors,"ane_policy_errors":policy_errors,
              "candidate_policy":"CPUOnly control (not ANE)" if policy_errors else "ANE requested",
              "paired_round_bootstrap_ci95": ci if not policy_errors else [],
              "timing_verdict": timing_verdict if not policy_errors else "UNQUALIFIED CPUOnly control",
              "speed_verdict": timing_verdict if eligible else "unqualified",
              "timer": plan["timer"], "runtime": diagnostic["runtime"],
              "limits": ["single scanned Korean/English page; math disabled", "native engine timing, not HTTP or client timing", "local desktop background load and clocks are uncontrolled", "cold process loading can reuse OS/Core ML compiler caches", "ANE internal precision may differ from CPU FP32"]}
    write(args.out / "summary.json", result)
    print(json.dumps(result, indent=2))
    if not quality or not cpu_placement or not proof["placement_pass"] or policy_errors:
        raise RuntimeError("quality or ANE placement proof failed; timings are diagnostic only")


if __name__ == "__main__":
    main()
