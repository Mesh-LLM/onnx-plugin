#!/usr/bin/env python3
"""Prepare registered blinded depth panels only AFTER the default-proof comparison finishes.

Never runs inference or judges depth quality. Share only the public/ directory
with an independent reviewer; private/ contains the unblinding key and provenance.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
import sys

sys.dont_write_bytecode = True
CASES = ("scan", "math", "scan-75pct")
METHOD = Path(__file__).with_name("depth-default-review-method.json")
TRACK = "default-proof"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + "\n").encode()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value, private=False):
    with Path(path).open("xb") as stream:
        stream.write(encoded(value))
    if private:
        Path(path).chmod(0o600)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gate(run, method):
    """Metadata-only gate. No native payload is read until this returns."""
    require(sha(run / "plan.json") == method["plan_sha256"], "method/plan binding changed")
    require(read(run / "plan-integrity.json")["plan_sha256"] == method["plan_sha256"],
            "plan integrity binding changed")
    registration_path = run / "default-proof-registration.json"
    summary_path = run / "default-proof-summary.json"
    require(summary_path.is_file(), "default-proof stage has not completed; no native maps read")
    require(sha(registration_path) == read(run / "default-proof-registration-integrity.json")["sha256"],
            "default-proof registration integrity changed")
    require(sha(summary_path) == read(run / "default-proof-summary-integrity.json")["sha256"],
            "default-proof summary integrity changed")
    registration, summary = read(registration_path), read(summary_path)
    for key, expected in method["registration_expected"].items():
        require(registration.get(key) == expected, f"default-proof registration differs: {key}")
    require(summary.get("schema") == "mesh-onnx.default-proof-summary.v1" and
            summary.get("registration_sha256") == sha(registration_path) and
            summary.get("plan_sha256") == method["plan_sha256"] and
            summary.get("source_sha256") == method["source_sha256"],
            "default-proof completion binding differs")
    require(summary.get("stage_complete") is True and summary.get("error", "missing") is None and
            summary.get("bindings_before", {}).get("valid") is True and
            summary.get("bindings_after", {}).get("valid") is True,
            "default-proof comparison incomplete, failed, or binding integrity failed")
    return {"registration_sha256": sha(registration_path), "summary_sha256": sha(summary_path),
            "registration": registration, "summary": summary}


def summary_cell(run, directory, summary):
    """Bind the completion summary to the exact retained checkpoint artifacts."""
    inventory = summary.get("record_manifest")
    require(isinstance(inventory, dict), "default-proof summary record manifest missing")
    relative = str(directory.relative_to(run))
    require(relative in inventory, f"checkpoint missing from completed summary: {relative}")
    item = inventory[relative]
    require(item.get("record_sha256") == sha(directory / "record.json") and
            item.get("record_integrity_sha256") == sha(directory / "record-integrity.json"),
            f"summary/checkpoint binding differs: {relative}")
    native = directory / "native.json.gz"
    actual_native_sha = sha(native) if native.is_file() else None
    require("native_sha256" in item and item["native_sha256"] == actual_native_sha,
            f"summary/native artifact binding differs: {relative}")


def registration_bindings(run, registration, plan, selection, runner):
    require(registration.get("inputs") == plan["input_files"] and
            registration.get("assets") == plan["asset_files"],
            "default-proof model/input fingerprints differ from base plan")
    expected_sources = [{"path": str(run / "source" / name), "sha256": value}
                        for name, value in plan["source_files_sha256"].items()]
    require(registration.get("source_files") == expected_sources,
            "default-proof source fingerprints differ from base plan")
    expected_binaries = {name: {"path": str(run / item["artifact"]),
                                "bytes": item["bytes"], "sha256": item["sha256"]}
                         for name, item in plan["binaries"].items()}
    require(registration.get("binaries") == expected_binaries,
            "default-proof binary fingerprints differ from base plan")
    require(registration.get("cpu_workers") == {
        task: selection["models"][task]["cpu"]["cpu_threads"] for task in runner.MODELS},
        "default-proof CPU workers differ from base selection")
    require(registration.get("quality_reference_stage") == "aa" and
            isinstance(registration.get("quality_reference_manifest"), dict),
            "default-proof selected CPU A/A reference registration missing")
    collector = registration.get("collector", {})
    require(collector.get("path") and runner.verify_file(collector),
            "default-proof collector fingerprint changed")


def map_data(content):
    """Deduplication is exact little-endian float32 bits + dimensions + units."""
    import numpy as np
    width, height, units = (content[key] for key in ("width", "height", "units"))
    require(type(width) is int and type(height) is int and width > 0 and height > 0,
            "invalid native map dimensions")
    require(isinstance(units, str) and units, "native map units missing")
    values = content["values"]
    require(isinstance(values, list) and len(values) == width * height,
            "incomplete native map")
    require(all(type(value) in (int, float) for value in values), "invalid native map value type")
    array = np.asarray(values, dtype="<f4").reshape(height, width)
    require(np.isfinite(array).all(), "nonfinite native map")
    bits = array.tobytes(order="C")
    metadata = {"width": width, "height": height, "units": units, "dtype": "float32-le"}
    return {"array": array, "bits": bits, "metadata": metadata,
            "map_sha256": hashlib.sha256(encoded(metadata) + bits).hexdigest(),
            "float32_bits_sha256": hashlib.sha256(bits).hexdigest()}


def exact_key(item):
    meta = item["metadata"]
    return (meta["width"], meta["height"], meta["units"], item["bits"])


def gray(array, low, high):
    import numpy as np
    from PIL import Image
    require(high > low, "constant map cannot supply informative linear grayscale")
    pixels = np.rint(np.clip((array.astype(np.float64) - low) / (high - low), 0, 1) * 255)
    return Image.fromarray(pixels.astype("uint8"))


def panel(path, source, reference, candidate, cpu_is_a, limits, panel_id, case):
    import numpy as np
    from PIL import Image, ImageDraw
    low, high = limits
    first, second = (reference, candidate) if cpu_is_a else (candidate, reference)
    diff = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
    # All four views use the same pixel geometry. Source resizing affects display only.
    width, height = reference.shape[1], reference.shape[0]
    source = source.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    views = [source, gray(first, low, high), gray(second, low, high),
             gray(diff, 0, (high - low) / 10)]
    headers = ["Source (display resize only)", "Map A (common linear grayscale)",
               "Map B (common linear grayscale)", "|A-B|: 10x contrast boost; symmetric"]
    result = Image.new("RGB", (4 * width, height + 100), "white")
    draw = ImageDraw.Draw(result)
    draw.text((12, 8), f"Panel {panel_id} | case {case} | native map {width} x {height}", fill="black")
    draw.text((12, 28), f"Common linear map scale: {low:.9g} to {high:.9g}; black low, white high.", fill="black")
    draw.text((12, 48), "Difference white at 1/10 map display span (clipped); display boost is NOT an acceptance tolerance.", fill="black")
    for index, (view, title) in enumerate(zip(views, headers)):
        draw.text((index * width + 6, 76), title, fill="black")
        result.paste(view.convert("RGB"), (index * width, 100))
    result.save(path)


def requested(stage, task, case, device, threads, label, plan):
    return {"stage": stage, "task": task, "case": case, "device": device,
            "cpu_threads": threads, "warmups": plan["warmups"],
            "iterations": plan["iterations"], "thread_mode": "native_default" if stage == TRACK and device == "ane" else "registered"}


def checkpoint(run, stage, task, case, device, threads, label, plan, runner):
    directory = run / stage / task / case["case"] / label
    require(sha(directory / "record.json") == read(directory / "record-integrity.json")["sha256"],
            f"checkpoint integrity changed: {directory}")
    record = read(directory / "record.json")
    expected = requested(stage, task, case["case"], device, threads, label, plan)
    require(record.get("requested") == expected and record.get("plan_sha256") == sha(run / "plan.json"),
            f"checkpoint plan/request differs: {directory}")
    for item in record["files"].values():
        require(Path(item["name"]).name == item["name"], "invalid checkpoint artifact path")
        path = directory / item["name"]
        require(path.stat().st_size == item["bytes"] and sha(path) == item["sha256"],
                f"checkpoint artifact changed: {path}")
    command = runner.native_command(plan, run, task, case, device, threads,
                                    plan["warmups"], plan["iterations"], directory / "native.json",
                                    default=(stage == TRACK and device == "ane"))
    require(record["command"] == command, f"checkpoint binary/input command differs: {directory}")
    return directory, record


def native_maps(directory, record, plan, case, device, threads, runner, quality):
    require(runner.usable(record), f"failed/unusable checkpoint: {directory}: {record.get('error')}")
    require("native.json.gz" in record["files"], f"native artifact unbound: {directory}")
    native = runner.read(directory / "native.json.gz")
    require(runner.json_safe({key: native.get(key) for key in runner.NATIVE_FIELDS}) == record["native"],
            f"native checkpoint metadata differs: {directory}")
    problems = runner.validate_native(native, "depth", case, device, threads,
                                      plan["warmups"], plan["iterations"])
    require(not problems, f"native request contract differs: {problems}")
    contents = quality.snapshots(native)
    iterations = [0] + [row["iteration"] for row in native["changed_outputs"]]
    result = []
    for content, iteration in zip(contents, iterations):
        item = map_data(content)
        item["occurrence"] = {"checkpoint": str(directory), "iteration": iteration,
                              "native_artifact_sha256": record["files"]["native.json.gz"]["sha256"],
                              "record_sha256": sha(directory / "record.json")}
        result.append(item)
    return native, result


def prepare(args):
    run = args.run.resolve()
    method_path = args.method.resolve()
    method = read(method_path)
    require(args.track == TRACK == method["track"], "review method/track differs")
    require(method["helper_sha256"] == sha(__file__), "helper differs from registered method")
    require(str(run) == method["registered_run"], "method is registered for a different run")
    events = gate(run, method)
    # Do not overlap even a resumed runner stage. Never start any runner action.
    with (run / ".runner.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("runner still active; wait until final work completes") from error
        events = gate(run, method)
        import PIL
        from PIL import Image
        import numpy as np
        tooling = {"python": sys.version.split()[0], "pillow": PIL.__version__, "numpy": np.__version__}
        require(tooling == method["tooling"]["versions"], "panel tooling versions differ from registration")
        plan = read(run / "plan.json")
        for relative, expected in plan["source_files_sha256"].items():
            require(sha(run / "source" / relative) == expected, f"frozen source changed: {relative}")
        runner = load_module(run / "source/scripts/benchmark_zero_touch.py", "depth_frozen_runner")
        runner.REPO = Path(plan["repository"])
        runner.load_plan(run)
        integrity = runner.guard(plan, run, full=True)
        require(integrity["valid"], f"source/binary/input/asset binding failed: {integrity['failures']}")
        sys.path.insert(0, str(run / "source/scripts"))
        quality = load_module(run / "source/scripts/check_zero_touch_quality.py", "depth_frozen_quality")
        selection_path = run / "thread-selection.json"
        require(sha(selection_path) == read(run / "thread-selection-integrity.json")["sha256"],
                "thread selection integrity changed")
        selection = read(selection_path)
        require(selection["plan_sha256"] == method["plan_sha256"], "selection belongs to another plan")
        require(sha(selection_path) == method["thread_selection_sha256"],
                "selected CPU settings differ from prospective depth method")
        registration_bindings(run, events["registration"], plan, selection, runner)
        require(plan["rounds"] == 6 and len(plan["round_order"]) == 6 and
                [row["case"] for row in plan["cases"]["depth"]] == list(CASES),
                "registered comparison scope differs")
        require(selection["models"]["depth"]["cpu"]["selection_valid"],
                "selected depth setting is unproven")
        # Check every default-proof checkpoint, including all CPU and ANE cases.
        checkpoints, problems = {}, []
        expected_paths = set()
        for task, cases in plan["cases"].items():
            for case in cases:
                for index in range(1, 7):
                    for device in ("cpu", "ane"):
                        label = f"r{index}-{device}"
                        expected_paths.add(run / TRACK / task / case["case"] / label)
                        try:
                            summary_cell(run, run / TRACK / task / case["case"] / label, events["summary"])
                            value = checkpoint(run, TRACK, task, case, device,
                                               4 if device == "ane" else selection["models"][task][device]["cpu_threads"],
                                               label, plan, runner)
                            checkpoints[(task, case["case"], label)] = value
                            if not runner.usable(value[1]):
                                problems.append({"scope": str(value[0]), "reason": value[1].get("error") or "unusable checkpoint"})
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            problems.append({"scope": f"{task}/{case['case']}/{label}", "reason": str(error)})
        actual_paths = {p for p in (run / TRACK).glob("*/*/*") if p.is_dir()}
        for extra in sorted(actual_paths - expected_paths):
            problems.append({"scope": str(extra), "reason": "unregistered extra checkpoint; cannot silently omit"})
        summary_inventory = events["summary"].get("record_manifest", {})
        require(isinstance(summary_inventory, dict), "default-proof summary record manifest missing")
        expected_relative = {str(path.relative_to(run)) for path in expected_paths}
        for extra in sorted(set(summary_inventory) - expected_relative):
            problems.append({"scope": extra, "reason": "unregistered summary checkpoint; cannot silently omit"})
        require(not args.out.exists(), "output already exists; never replace a review packet")
        args.out.mkdir(parents=True)
        public, private = args.out / "public", args.out / "private"
        public.mkdir()
        private.mkdir(mode=0o700)
        save(args.out / "method.json", method)
        manifest = {"schema": "mesh-onnx.depth-review-packet.v2", "verdict": "UNPROVEN",
                    "status": "independent review pending", "method_sha256": sha(method_path),
                    "helper_sha256": sha(__file__), "plan_sha256": method["plan_sha256"],
                    "default_proof_completion": events, "track": TRACK, "bindings": integrity,
                    "problems": problems, "cases": [], "limits": method["limits"]}
        unblinding = {"method_sha256": sha(method_path), "helper_sha256": sha(__file__),
                      "panels": [], "cases": []}
        manifest["tooling"] = {**tooling, "executable": sys.executable}
        rng = secrets.SystemRandom()
        for case in plan["cases"]["depth"]:
            row = {"case": case["case"], "verdict": "UNPROVEN", "issues": [], "panels": []}
            manifest["cases"].append(row)
            private_case = {"case": case["case"], "cpu_aa_maps": [], "candidate_maps": []}
            unblinding["cases"].append(private_case)
            def identity(value):
                return {key: value[key] for key in ("metadata", "map_sha256", "float32_bits_sha256")}
            cpu_threads = selection["models"]["depth"]["cpu"]["cpu_threads"]
            ane_threads = 4
            try:
                cpu = []
                for repeat in (1, 2):
                    summary_cell(run, run / "aa" / "depth" / case["case"] / f"cpu-{repeat}",
                                 {"record_manifest": events["registration"]["quality_reference_manifest"]})
                    directory, record = checkpoint(run, "aa", "depth", case, "cpu", cpu_threads,
                                                   f"cpu-{repeat}", plan, runner)
                    cpu.append(native_maps(directory, record, plan, case, "cpu", cpu_threads, runner, quality))
                    private_case["cpu_aa_maps"].extend({**identity(item), "occurrence": item["occurrence"]}
                                                       for item in cpu[-1][1])
                reference = cpu[0][1][0]  # Exact frozen quality helper reference, never selected by error.
                candidates = {}
                for index in range(1, 7):
                    label = f"r{index}-ane"
                    try:
                        directory, record = checkpoints[("depth", case["case"], label)]
                        native, maps = native_maps(directory, record, plan, case, "ane", ane_threads, runner, quality)
                        for item in maps:
                            key = exact_key(item)
                            if key not in candidates:
                                candidates[key] = {"map": item, "occurrences": []}
                            candidates[key]["occurrences"].append(item["occurrence"])
                            # Keep the frozen region screen as evidence; never translate to a review verdict.
                        row.setdefault("region_screen", []).append({"round": index,
                            "result": quality.compare_records("depth", cpu[0][0], cpu[1][0], native)})
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                        row["issues"].append({"round": index, "reason": str(error)})
                row["distinct_candidate_maps"] = len(candidates)
                row["candidate_occurrences"] = sum(len(x["occurrences"]) for x in candidates.values())
                private_case["candidate_maps"] = [{**identity(item["map"]), "occurrences": item["occurrences"]}
                                                   for item in candidates.values()]
                require(candidates, "no complete candidate maps available")
                compatible = []
                for item in candidates.values():
                    if item["map"]["metadata"] != reference["metadata"]:
                        row["issues"].append({"reason": "candidate dimensions/units differ", "occurrences": item["occurrences"]})
                    else:
                        compatible.append(item)
                row["unrenderable_distinct_maps"] = len(candidates) - len(compatible)
                require(compatible, "no candidate maps share reference dimensions/units")
                low = min(float(x["map"]["array"].min()) for x in compatible)
                high = max(float(x["map"]["array"].max()) for x in compatible)
                limits = (min(low, float(reference["array"].min())), max(high, float(reference["array"].max())))
                require(limits[1] > limits[0], "constant maps leave structural review unproven")
                rng.shuffle(compatible)
                with Image.open(case["image"]) as source:
                    for item in compatible:
                        panel_id = secrets.token_hex(8)
                        cpu_is_a = bool(rng.getrandbits(1))
                        destination = public / f"panel-{panel_id}.png"
                        panel(destination, source, reference["array"], item["map"]["array"], cpu_is_a, limits, panel_id, case["case"])
                        row["panels"].append(panel_id)
                        delta = reference["array"].astype(np.float64) - item["map"]["array"].astype(np.float64)
                        unblinding["panels"].append({"panel_id": panel_id, "case": case["case"],
                            "cpu_is": "A" if cpu_is_a else "B", "panel_sha256": sha(destination),
                            "source_image_sha256": sha(case["image"]), "common_linear_limits": limits,
                            "reference": {**identity(reference), "occurrence": reference["occurrence"]},
                            "candidate": {**identity(item["map"]), "occurrences": item["occurrences"]},
                            "diagnostics_only": {"rmse": float(np.sqrt(np.mean(delta * delta))),
                                                 "max_abs": float(np.max(np.abs(delta)))}})
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                row["issues"].append({"reason": str(error)})
        # The review remains pending even when every diagnostic looks favorable.
        save(private / "unblinding.json", unblinding, private=True)
        save(args.out / "manifest.json", manifest)
        review = {"verdict": "UNPROVEN", "policy": method["policy"], "track": TRACK,
                  "instructions": method["review_instructions"], "reviewer": None, "reviewed_utc": None,
                  "case_coverage": [{"case": row["case"], "expected_rounds": 6,
                                     "candidate_occurrences": row.get("candidate_occurrences", 0),
                                     "distinct_maps": row.get("distinct_candidate_maps", 0),
                                     "panel_count": len(row["panels"]),
                                     "unrenderable_maps": row.get("unrenderable_distinct_maps", 0),
                                     "required_evidence_issues": len(row["issues"]),
                                     "verdict": "UNPROVEN"} for row in manifest["cases"]],
                  "global_checkpoint_issues": len(problems),
                  "panels": [{"panel_id": p["panel_id"], "missing_structure": None,
                              "changed_boundaries": None, "distortions_or_artifacts": None,
                              "same_quality_small_differences": None, "notes": ""}
                             for p in unblinding["panels"]], "limits": method["limits"]}
        rng.shuffle(review["panels"])
        save(public / "review.json", review)
        print("| Case | Candidate occurrences | Distinct maps | Panels | Issues | Review |")
        print("|---|---:|---:|---:|---:|---|")
        for row in manifest["cases"]:
            print(f"| {row['case']} | {row.get('candidate_occurrences', 0)} | {row.get('distinct_candidate_maps', 0)} | {len(row['panels'])} | {len(row['issues'])} | UNPROVEN |")
        print(f"| Global checkpoint issues | — | — | — | {len(problems)} | UNPROVEN |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True, choices=(TRACK,))
    parser.add_argument("--method", type=Path, default=METHOD)
    parser.add_argument("--run", type=Path, default=Path(__file__).with_name("registered-v13b"))
    parser.add_argument("--out", type=Path, required=True, help="new output directory; never overwritten")
    args = parser.parse_args()
    try:
        prepare(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        print(f"UNPROVEN: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
