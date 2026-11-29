#!/usr/bin/env python3
"""Prospective MiniLM-only screen; register/collect/report, never hardware proof.

All CPU A/A controls precede comparison cells. Quality never gates execution.
Frozen helpers supervise each fresh process and check every retained snapshot.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "registered-v14-default"
VALIDATION = HERE / "validation-attempt1"
VARIANTS = ("parent_cpu4", "parent_ane_default4", "conv_ane_default4", "corridor_ane_default4", "candidate_ane_default4")
ORDER = (VARIANTS, tuple(reversed(VARIANTS)))


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def read(path):
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else Path(path).open()) as stream:
        return json.load(stream)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def binding(path, expected=None):
    path = Path(path).resolve()
    actual = sha(path)
    require(expected is None or actual == expected, f"registered file changed: {path}")
    return {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}


def module(path, name):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def context():
    plan = read(BASE / "plan.json")
    binding(BASE / "plan.json", read(BASE / "plan-integrity.json")["plan_sha256"])
    for name, expected in plan["source_files_sha256"].items():
        binding(BASE / "source" / name, expected)
    scripts = BASE / "source/scripts"
    core = module(scripts / "collect_default_ane_evidence.py", "pilot_frozen_core")
    runner = module(scripts / "benchmark_zero_touch.py", "pilot_frozen_runner")
    checker = module(scripts / "check_heldout_quality.py", "pilot_frozen_quality")
    require(runner.load_plan(BASE) == plan, "frozen base plan validation failed")
    return plan, core, runner, checker


def registration(plan):
    summary = read(VALIDATION / "summary.json")
    validation = read(VALIDATION / "registration.json")
    require(any(row["stage"] == "release-benchmarks" and row["returncode"] == 0
                for row in summary["results"]), "candidate release build is not PASS")
    require(summary["source_unchanged"] and summary["source_sha256"] == validation["source_sha256"],
            "candidate build/source identity is not bound")
    selected = read(BASE / "thread-selection.json")
    binding(BASE / "thread-selection.json", read(BASE / "thread-selection-integrity.json")["sha256"])
    require(selected["models"]["minilm"]["cpu"]["cpu_threads"] == 4 and
            selected["models"]["minilm"]["cpu"]["selection_valid"], "inherited selected CPU4 missing")
    require(plan["default_cpu_threads"] == 4, "base native default changed")
    cases = plan["cases"]["minilm"]
    require([row["case"] for row in cases] == ["b1-s32", "b1-s128", "b4-s32", "b4-s128"], "case set changed")
    files = [binding(__file__), binding(BASE / "plan.json"), binding(BASE / "plan-integrity.json"),
             binding(BASE / "thread-selection.json"), binding(BASE / "thread-selection-integrity.json"),
             binding(VALIDATION / "summary.json"), binding(VALIDATION / "registration.json")]
    files += [binding(BASE / "source" / name, expected) for name, expected in plan["source_files_sha256"].items()]
    files += [binding(Path(validation["source"]) / name, expected)
              for name, expected in validation["source_files_sha256"].items()]
    inputs = {item["path"]: item for item in plan["input_files"]}
    used_inputs = [inputs[row["tensor_bundle"]] for row in cases]
    used_inputs += [item for item in plan["input_files"] if Path(item["path"]).name in {"preparation.json", "manifest.json"}]
    assets = plan["assets"]["minilm"]
    files += [binding(Path(assets["directory"]) / item["file"], item["sha256"]) for item in assets["manifest"]["files"]]
    files += [binding(item["path"], item["sha256"]) for item in used_inputs]
    parent = binding(BASE / plan["binaries"]["heldout_bench"]["artifact"], plan["binaries"]["heldout_bench"]["sha256"])
    candidate = summary["binaries"]["heldout_bench"]
    candidate = binding(candidate["path"], candidate["sha256"])
    conv_root = HERE.parent / "generic-linear-conv"
    conv_summary_path = conv_root / "validation-attempt2/summary.json"
    conv_registry_path = conv_root / "validation-attempt2/registration.json"
    conv_summary, conv_registry = read(conv_summary_path), read(conv_registry_path)
    require(conv_summary["all_pass"] and conv_summary["source_unchanged"], "prior conv binary lacks validation")
    require(conv_summary["source_sha256"] == conv_registry["source_sha256"], "prior conv source binding differs")
    conv = conv_summary["binaries"]["heldout_bench"]
    conv = binding(conv["path"], conv["sha256"])
    files += [binding(conv_summary_path), binding(conv_registry_path), conv]
    files += [binding(Path(conv_registry["source"]) / name, expected)
              for name, expected in conv_registry["source_files_sha256"].items()]
    corridor_root = HERE.parent / "generic-linear-conv-corridor"
    corridor_summary_path = corridor_root / "validation-attempt1/summary.json"
    corridor_registry_path = corridor_root / "validation-attempt1/registration.json"
    corridor_summary, corridor_registry = read(corridor_summary_path), read(corridor_registry_path)
    require(corridor_summary["all_pass"] and corridor_summary["source_unchanged"], "prior corridor binary lacks validation")
    require(corridor_summary["source_sha256"] == corridor_registry["source_sha256"], "prior corridor source differs")
    corridor = corridor_summary["binaries"]["heldout_bench"]
    corridor = binding(corridor["path"], corridor["sha256"])
    files += [binding(corridor_summary_path), binding(corridor_registry_path), corridor]
    files += [binding(Path(corridor_registry["source"]) / name, expected)
              for name, expected in corridor_registry["source_files_sha256"].items()]
    files += [parent, candidate]
    return {"schema": "mesh-onnx.coalesced-projection-pilot.v1", "cases": cases, "round_order": ORDER,
            "warmups": 2, "iterations": 5, "aa_repeats": 2, "timeout_seconds": plan["timeout_seconds"],
            "parent_source_sha256": plan["source_sha256"], "candidate_source_sha256": summary["source_sha256"],
            "parent_binary": parent, "candidate_binary": candidate, "conv_binary": conv, "corridor_binary": corridor, "bindings": files,
            "repository": plan["repository"], "model_directory": assets["directory"],
            "cpu_policy": "inherited selected4 screen only; no fresh tuning or final proof",
            "ane_policy": "requested ANE, native default4; no --cpu-threads flag",
            "cache_policy": "initially empty per variant/case; parent CPU AA and comparison share their cache; OS caches not flushed",
            "quality_policy": "fresh CPU AA and batch4 gallery AA by length; all changed snapshots; per-variant crossbatch/padding signatures",
            "execution_policy": "time every runnable cell regardless of quality; preserve errors and NOT RUN cells",
            "hardware": "UNPROVEN; separate frozen trace helper required", "scope": "MiniLM pilot, not the full goal"}


def guard(registered):
    failures = []
    for item in registered["bindings"]:
        try:
            binding(item["path"], item["sha256"])
        except (OSError, RuntimeError) as error:
            failures.append(str(error))
    return {"valid": not failures, "failures": failures}


def schedule(registered):
    for repeat in (1, 2):
        for case in registered["cases"]:
            yield "aa", case, "parent_cpu4", repeat
    for repeat, order in enumerate(registered["round_order"], 1):
        for case in registered["cases"]:
            for variant in order:
                yield "comparison", case, variant, repeat


def cell(out, registered, plan, core, runner, stage, case, variant, repeat):
    directory = out / stage / case["case"] / f"r{repeat}-{variant}"
    require(not directory.exists(), f"existing/partial cell retained, never restarted: {directory}")
    directory.mkdir(parents=True)
    cache = out / "cache" / variant / case["case"]
    cache.mkdir(parents=True, exist_ok=True)
    before, commands, native, problems, error = guard(registered), [], None, [], None
    empty_cache = not any(cache.iterdir())
    output = directory / "native.json"
    device = "cpu" if variant == "parent_cpu4" else "ane"
    command = runner.native_command(plan, BASE, "minilm", case, device, 4, 2, 5, output, default=device == "ane")
    command[0] = registered["candidate_binary" if variant.startswith("candidate") else "conv_binary" if variant.startswith("conv_") else "corridor_binary" if variant.startswith("corridor_") else "parent_binary"]["path"]
    started = time.monotonic()
    interrupted = False
    try:
        require(before["valid"], f"pre-cell frozen binding failure: {before['failures']}")
        core.run_owned(command, directory, "native", dict(os.environ, ONNX_ANE_CACHE_DIR=str(cache.resolve())),
                       Path(registered["repository"]), registered["timeout_seconds"], commands)
    except BaseException as exception:
        error = f"{type(exception).__name__}: {exception}"
        interrupted = isinstance(exception, (KeyboardInterrupt, SystemExit))
    if output.is_file():
        try:
            native = read(output)
            problems = runner.validate_native(native, "minilm", case, device, 4, 2, 5)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exception:
            error = error or f"native output invalid: {type(exception).__name__}: {exception}"
        with output.open("rb") as source, (directory / "native.json.gz").open("xb") as target:
            with gzip.GzipFile(fileobj=target, mode="wb", mtime=0) as compressed:
                shutil.copyfileobj(source, compressed)
        output.unlink()
    else:
        error = error or "native benchmark returned without its requested full output JSON"
    samples = native.get("samples_ms", []) if isinstance(native, dict) else []
    measured = bool(samples) and all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in samples)
    if not measured:
        error = error or "no positive finite timed samples in native output"
        log = directory / "native.log"
        if log.is_file():
            error += "\nExact native log tail (full log retained):\n" + log.read_text(errors="replace")[-16000:]
    after = guard(registered)
    row = {"stage": stage, "case": case["case"], "variant": variant, "repeat": repeat,
           "registration_sha256": sha(out / "registration.json"), "command": command, "processes": commands,
           "status": "measured" if measured else "NOT RUN", "error": error, "configuration_errors": problems,
           "configuration_valid": measured and not error and not problems and before["valid"] and after["valid"],
           "samples_ms": samples, "median_ms": statistics.median(samples) if measured else None,
           "wall_seconds": time.monotonic() - started, "cache": str(cache), "plugin_cache_empty_before": empty_cache,
           "bindings_before": before, "bindings_after": after,
           "files": {path.name: binding(path) for path in sorted(directory.iterdir()) if path.is_file()}}
    core.write_new(directory / "record.json", runner.json_safe(row))
    core.write_new(directory / "integrity.json", {"sha256": sha(directory / "record.json")})
    print(f"| {stage} | {case['case']} | {variant} | {repeat} | {row['median_ms']} | {row['status']} |", flush=True)
    if interrupted:
        raise KeyboardInterrupt


def report(out, registered, core, runner, checker):
    rows, native = [], {}
    for stage, case, variant, repeat in schedule(registered):
        directory = out / stage / case["case"] / f"r{repeat}-{variant}"
        row = {"stage": stage, "case": case["case"], "variant": variant, "repeat": repeat,
               "status": "NOT RUN", "error": "missing cell", "median_ms": None, "configuration_valid": False}
        if (directory / "record.json").is_file():
            binding(directory / "record.json", read(directory / "integrity.json")["sha256"])
            row = read(directory / "record.json")
            require(row["registration_sha256"] == sha(out / "registration.json"), "cell references a different registration")
            for item in row["files"].values():
                binding(item["path"], item["sha256"])
            if (directory / "native.json.gz").is_file():
                try:
                    native[stage, case["case"], variant, repeat] = read(directory / "native.json.gz")
                except (OSError, ValueError) as error:
                    row["native_read_error"] = str(error)
        rows.append(row)
    signatures = {variant: {} for variant in VARIANTS}
    for row in rows:
        name, variant = row["case"], row["variant"]
        reference = native.get(("aa", name, "parent_cpu4", 1))
        repeat = native.get(("aa", name, "parent_cpu4", 2))
        actual = native.get((row["stage"], name, variant, row["repeat"]))
        gallery_name = "b4-s" + name.split("s")[1]
        gallery = {key: native.get(("aa", gallery_name, "parent_cpu4", number))
                   for key, number in (("reference", 1), ("repeat", 2))}
        quality = checker.compare_records("minilm", reference, repeat, actual, gallery_record=gallery)
        row["quality"] = quality
        if row["stage"] == "comparison":
            for signature in [quality.get("decision_signature"), *[snapshot.get("decision_signature") for snapshot in quality.get("snapshot_decisions", [])]]:
                if signature:
                    for query, neighbors in zip(signature.get("query_sentence_indices", []), signature.get("ordered_neighbors", [])):
                        signatures[variant].setdefault(query, set()).add(tuple(neighbors))
    cross = {}
    for variant, queries in signatures.items():
        complete = all(row["configuration_valid"] for row in rows if row["stage"] == "comparison" and row["variant"] == variant)
        cross[variant] = {"verdict": "FAIL" if any(len(values) > 1 for values in queries.values()) else
                          "PASS" if set(queries) == {0, 1, 2, 3} and complete else "UNPROVEN",
                          "decision_variants_by_query": {str(query): [list(value) for value in sorted(values)] for query, values in queries.items()}}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    destination = out / "reports" / stamp
    summary = {"registration_sha256": sha(out / "registration.json"), "cells": rows,
               "crossbatch_padding": cross, "bindings_now": guard(registered),
               "hardware": "UNPROVEN", "performance_claim": "UNPROVEN: small inherited-CPU4 pilot only"}
    core.write_new(destination / "summary.json", runner.json_safe(summary))
    lines = ["| Stage | Case | Variant | Round | Median ms | Timing | Quality | Error |", "|---|---|---|---|---:|---|---|---|"]
    for row in rows:
        error = str(row.get("error") or "").replace("|", "/").replace("\n", " ")
        lines.append(f"| {row['stage']} | {row['case']} | {row['variant']} | {row['repeat']} | {row['median_ms']} | {row['status']} | {row['quality']['verdict']} | {error} |")
    lines += ["", "| Variant | Cross-batch/padding quality |", "|---|---|"]
    lines += [f"| {variant} | {value['verdict']} |" for variant, value in cross.items()]
    (destination / "summary.md").write_text("\n".join(lines) + "\n")
    core.write_new(destination / "integrity.json", {"summary_sha256": sha(destination / "summary.json"), "markdown_sha256": sha(destination / "summary.md")})
    print(destination / "summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "collect", "report"))
    parser.add_argument("--out", type=Path, default=HERE / "pilot")
    args = parser.parse_args()
    out = args.out.resolve()
    plan, core, runner, checker = context()
    with core.locked(BASE):
        if args.command == "register":
            require(not out.exists(), f"pilot output already exists: {out}")
            value = registration(plan)
            core.write_new(out / "registration.json", value)
            core.write_new(out / "registration-integrity.json", {"sha256": sha(out / "registration.json")})
            print(out / "registration.json")
            return
        binding(out / "registration.json", read(out / "registration-integrity.json")["sha256"])
        registered = read(out / "registration.json")
        if args.command == "collect":
            require(guard(registered)["valid"], "registered source/binary/asset/input changed; no new work launched")
            require(not (out / "aa").exists() and not (out / "comparison").exists() and not (out / "cache").exists(),
                    "existing/partial collection retained; use a separately registered new output directory")
            for stage, case, variant, repeat in schedule(registered):
                cell(out, registered, plan, core, runner, stage, case, variant, repeat)
        else:
            report(out, registered, core, runner, checker)


if __name__ == "__main__":
    main()
