#!/usr/bin/env python3
"""Registered, resumable six-model native CPU/ANE comparison.

Stages: source-hash, register, screen-development, tune, tune-cpu, aa, compare, report. Registration freezes all
cases and source bytes before held-out ANE execution. Native timings are never
filtered by output quality. Profiler/hardware evidence is collected separately.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import wave

REPO = Path(__file__).resolve().parents[1]
MODELS = ("indra", "clip", "whisper", "depth", "mobilenet", "minilm")
HELDOUT = {"mobilenet", "minilm"}
THREADS = (1, 2, 4, 8, 12, 18)
IMAGE_CASES = ("scan", "math", "scan-75pct")
OCR_CASES = (*IMAGE_CASES, "scan-125pct", "scan-90deg", "scan-180deg")
AUDIO_CASES = ("speech-original", "speech-3sec", "speech-double")
PUBLISHERS = {
    "indra": ("datalab-to/indra-ocr", "bd02167fdf2005a19962cc15188f8496a2c87d3b"),
    "clip": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523"),
    "whisper": ("onnx-community/whisper-tiny", "ff4177021cc41f7db950912b73ea4fdf7d01d8e7"),
    "depth": ("onnx-community/depth-anything-v2-small-ONNX", "c3b67641fd837b2368757101311e5d21e511441e"),
    "mobilenet": ("onnxmodelzoo/mobilenetv2-12", "23a2a25eaaa6fcd61865414c8a1acf13dda66b7a"),
    "minilm": ("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9"),
}
FIXTURES = {
    "tests/fixtures/scan.png": "5580833d8920e9f0e74605b1045bc226944cd137a3e3426ba766782e7aa9e171",
    "tests/fixtures/math.png": "bb4eba65ba493c58da11a8122a0fc3a3b9c40d0a94d6d6c600bb7980347db419",
    "tests/fixtures/speech.wav": "04c98a9645e686da3591bda25d16548b652407f5e422fce56c8957cc1d0d1cd8",
}
NATIVE_FIELDS = ("task", "device", "cpu_threads", "runtime", "load_ms", "warmup_ms",
                 "samples_ms", "peak_rss_bytes", "finite_outputs", "repeat_content_exact",
                 "task_structure_valid", "generated_tokens")
POLICY_FIELDS = ("coreml_cpu_only_control", "cpu_only_control", "coreml_cpu_only", "compute_units", "coreml_compute_units", "coreml_policy", "execution_info", "native_policy")


class IneligibleAneControl(RuntimeError):
    """Execution is retained, but a CPUOnly control cannot qualify as ANE."""


def cpu_only_control(native):
    """Recognize native policy metadata, never placement.cpu_only CPU baselines."""
    if not isinstance(native, dict):
        return False
    if any(native.get(key) is True for key in ("coreml_cpu_only_control", "cpu_only_control", "coreml_cpu_only")):
        return True
    if any(native.get(key) == "CPUOnly" for key in ("compute_units", "coreml_compute_units")):
        return True
    return any(cpu_only_control(native.get(key)) for key in
               ("coreml_policy", "execution_info", "native_policy", "public_ep_policy"))


def ane_policy_errors(native, device, environment=None):
    if device != "ane":
        return []
    if cpu_only_control(native):
        return ["CPUOnly control is ineligible for ANE evidence/performance; native timings retained as diagnostic"]
    if environment is not None and environment.get("ONNX_COREML_CPU_ONLY_CONTROL") == "1":
        return ["inherited CPUOnly control environment is ineligible for ANE evidence/performance; native timings retained as diagnostic"]
    return []


def native_fields(native):
    return {key: native.get(key) for key in (*NATIVE_FIELDS, *(key for key in POLICY_FIELDS if key in native))}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else Path(path).open()) as stream:
        return json.load(stream)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"invalid_nonfinite_number": repr(value)}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fingerprint(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def verify_file(item):
    path = Path(item["path"])
    try:
        return path.is_file() and (item.get("bytes") is None or path.stat().st_size == item["bytes"]) and digest(path) == item["sha256"]
    except OSError:
        return False


def write_new(path, value):
    """Install a complete JSON file without replacing an existing artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic and fails if the destination exists.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def same_or_new(path, value, resume):
    if Path(path).exists():
        require(resume and read(path) == value, f"existing artifact differs or --resume missing: {path}")
    else:
        write_new(path, value)


def source_files():
    files = [REPO / "Cargo.toml", REPO / "Cargo.lock", REPO / "docs/ane-zero-touch-protocol.md", REPO / "docs/ANE.md"]
    for folder, suffix in (("src", ".rs"), ("examples", ".rs"), ("tests", ".rs"), ("scripts", ".py")):
        files.extend(path for path in (REPO / folder).rglob(f"*{suffix}") if path.is_file())
    return {str(path.relative_to(REPO)): digest(path) for path in sorted(set(files))}


def source_hash(files):
    return hashlib.sha256(encoded(files)).hexdigest()


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else REPO / path).resolve()


def environment():
    info = {"utc": datetime.now(timezone.utc).isoformat(), "os": platform.platform(),
            "machine": platform.machine(), "logical_cpus": os.cpu_count(),
            "load_average": list(os.getloadavg()),
            "background_load": "uncontrolled; unrelated processes are not stopped"}
    if platform.system() == "Darwin":
        for name, command in (("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
                              ("memory_bytes", ["sysctl", "-n", "hw.memsize"]),
                              ("swap", ["sysctl", "vm.swapusage"]),
                              ("thermal", ["pmset", "-g", "therm"])):
            try:
                info[name] = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=10).strip()
            except (OSError, subprocess.SubprocessError) as error:
                info[name] = {"status": "NOT RUN", "error": str(error)}
    return info


@contextmanager
def locked(out):
    require(os.name == "posix", "owned process-group supervision requires a POSIX host")
    with (out / ".runner.lock").open("a") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another runner currently owns {out}") from error
        yield


def bind_inputs(args):
    manifest = read(args.input_manifest)
    require(manifest.get("schema") == "mesh-onnx.zero-touch-input-manifest.v1", "unsupported input manifest")
    files = {str(args.input_manifest.resolve()): fingerprint(args.input_manifest)}
    for name, expected in FIXTURES.items():
        item = fingerprint(REPO / name)
        require(item["sha256"] == expected, f"original protocol fixture changed: {name}")
        files[item["path"]] = item
    preparation = args.inputs_dir / "preparation.json"
    files[str(preparation.resolve())] = fingerprint(preparation)
    for row in manifest.get("artifacts", []) + manifest.get("tensor_inputs", []):
        item = fingerprint(resolve(row["path"]))
        require(item["sha256"] == row["sha256"] and item["bytes"] == row["bytes"], f"input manifest mismatch: {row['path']}")
        files[item["path"]] = item
    audio = {row["case"]: row for row in manifest.get("audio", {}).get("cases", [])}
    require(set(audio) == set(AUDIO_CASES), "register all three prescribed speech cases")
    def pcm(path):
        with wave.open(str(path), "rb") as stream:
            require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getcomptype()) == (1, 2, 16000, "NONE"), f"invalid protocol WAV format: {path}")
            return stream.readframes(stream.getnframes())
    original_pcm = pcm(REPO / "tests/fixtures/speech.wav")
    prescribed_pcm = dict(zip(AUDIO_CASES, (original_pcm, original_pcm[:96000], original_pcm + bytes(16000) + original_pcm)))
    for row in audio.values():
        item = fingerprint(resolve(row["path"]))
        require(item["sha256"] == row["sha256"], f"speech file changed: {row['case']}")
        require(pcm(item["path"]) == prescribed_pcm[row["case"]], f"speech case does not match registered PCM recipe: {row['case']}")
        require((row["frames"], row["sample_rate"], row["channels"], row["sample_width_bytes"]) ==
                (len(prescribed_pcm[row["case"]]) // 2, 16000, 1, 2), f"speech duration/format metadata changed: {row['case']}")
        files[item["path"]] = item
    cases = {}
    for task in MODELS:
        rows = []
        names = OCR_CASES if task == "indra" else AUDIO_CASES if task == "whisper" else IMAGE_CASES
        if task == "minilm":
            for batch in (1, 4):
                for length in (32, 128):
                    case = f"b{batch}-s{length}"
                    bundle = (args.inputs_dir / "tensors" / f"minilm-{case}.json").resolve()
                    rows.append({"case": case, "batch": batch, "sequence_length": length,
                                 "tensor_bundle": str(bundle)})
        else:
            for name in names:
                if task == "whisper":
                    rows.append({"case": name, "audio": str(resolve(audio[name]["path"])),
                                 "audio_seconds": audio[name]["frames"] / audio[name]["sample_rate"]})
                else:
                    image = (args.inputs_dir / "images" / f"{name}.png").resolve()
                    row = {"case": name, "image": str(image)}
                    if task == "mobilenet":
                        row["tensor_bundle"] = str((args.inputs_dir / "tensors" / f"mobilenet-{name}.json").resolve())
                    rows.append(row)
                    raw = image.with_suffix(".rgb8")
                    files[str(raw)] = fingerprint(raw)
        for row in rows:
            for key in ("image", "audio", "tensor_bundle"):
                if key in row:
                    files[row[key]] = fingerprint(row[key])
            if "tensor_bundle" in row:
                require(row["tensor_bundle"] in {str(resolve(r["path"])) for r in manifest.get("tensor_inputs", [])},
                        f"tensor bundle is not bound in input manifest: {row['tensor_bundle']}")
        cases[task] = rows
    return cases, list(files.values())


def cpu_tuning_schedule():
    """Two prospectively fixed, balanced worker-order rounds; no quality filter."""
    return {"rounds": 2, "worker_order": [list(THREADS), list(reversed(THREADS))],
            "warmups": 2, "iterations": 3, "cases": "all registered cases",
            "score": "equal-case geometric mean of each case's median over round medians",
            "quality_filters_selection": False}


def register(args):
    sources = source_files()
    frozen = source_hash(sources)
    if args.frozen_source_sha256:
        require(args.frozen_source_sha256 == frozen, f"source hash mismatch; current digest is {frozen}")
        freeze = {"kind": "explicit_source_hash", "sha256": frozen}
    else:
        require(args.source_commit, "register requires --source-commit or --frozen-source-sha256 (see --stage source-hash)")
        commit = subprocess.check_output(["git", "rev-parse", args.source_commit], cwd=REPO, text=True).strip()
        for name, expected in sources.items():
            data = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=REPO)
            require(hashlib.sha256(data).hexdigest() == expected, f"source differs from registered commit: {name}")
        freeze = {"kind": "source_commit", "commit": commit, "sha256": frozen}
    cases, inputs = bind_inputs(args)
    assets, asset_files = {}, []
    for task in MODELS:
        directory = (args.models_dir / task).resolve()
        manifest = read(directory / "assets.json")
        require((manifest.get("repo"), manifest.get("revision")) == PUBLISHERS[task], f"wrong pinned model revision: {task}")
        require(manifest.get("files"), f"missing model asset list: {task}")
        for row in manifest["files"]:
            relative = Path(row["file"])
            require(not relative.is_absolute() and ".." not in relative.parts, f"unsafe asset path: {relative}")
            path = (directory / relative).resolve()
            require(path.is_relative_to(directory), f"asset escapes model directory: {path}")
            item = fingerprint(path)
            require(item["sha256"] == row["sha256"] and item["bytes"] == row["bytes"], f"asset hash mismatch: {task}/{relative}")
        assets[task] = {"directory": str(directory), "manifest": manifest}
        asset_files.extend(fingerprint(path) for path in sorted(directory.rglob("*")) if path.is_file())
    require(args.binary.is_file() and args.heldout_binary.is_file(), "build both native benchmark binaries before registration")
    require(not args.out.exists(), f"registration requires a fresh output directory: {args.out}")
    args.out.mkdir(parents=True)
    for name in sources:
        target = args.out / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
        require(digest(target) == sources[name], f"source changed while snapshotting: {name}")
    binaries = {}
    for name, source in (("models_bench", args.binary), ("heldout_bench", args.heldout_binary)):
        expected = digest(source)
        target = args.out / "bin" / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source, target)
        require(digest(target) == expected == digest(source), f"binary changed while snapshotting: {name}")
        binaries[name] = {"artifact": str(target.relative_to(args.out)), "sha256": expected,
                          "bytes": target.stat().st_size, "original_path": str(source.resolve())}
    plan = {"schema": "mesh-onnx.zero-touch-plan.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "repository": str(REPO), "source_freeze": freeze, "source_files_sha256": sources,
            "source_sha256": frozen, "binaries": binaries, "assets": assets,
            "asset_files": asset_files, "input_files": inputs, "cases": cases,
            "thread_search": [n for n in THREADS if n <= (os.cpu_count() or 1)],
            "default_cpu_threads": 4, "tune_warmups": 2, "tune_iterations": 3,
            "cpu_only_tuning": cpu_tuning_schedule(),
            "rounds": 6, "warmups": 2, "iterations": 5, "timeout_seconds": args.timeout,
            "round_order": [["cpu", "ane"] if i % 2 == 0 else ["ane", "cpu"] for i in range(6)],
            "bootstrap": {"draws": 10000, "seed": 0, "unit": "paired process round; cases/models retained together"},
            "aggregation": "equal-case geometric mean per model; equal-model geometric mean across all six models; failures are never dropped",
            "quality": {"policy": "same task quality; small numerical differences allowed", "protocol": "docs/ane-zero-touch-protocol.md",
                        "protocol_sha256": sources["docs/ane-zero-touch-protocol.md"], "numerics": "original FP32 assets; automatic generic mixed precision allowed; task checks required"},
            "timer": "complete native task; file/image decoding, loading and JSON snapshots excluded; image preprocessing/tokenization, graph outputs and postprocessing included; Whisper WAV decode/features included",
            "cache": "separate tuning/default/comparison caches; per-case final comparison cache initially empty; OS/global Core ML caches not flushed",
            "hardware_proof": {"status": "PENDING", "required": "separate matched CPU/ANE provider, partition/compute-plan and Neural Engine hardware evidence for exact binary/case/settings"},
            "environment": environment(), "limits": ["not HTTP/client latency or concurrent capacity", "fixture agreement is not broad task accuracy", "build provenance and hardware proof need independent review"]}
    require(source_hash(source_files()) == frozen, "source changed during registration")
    write_new(args.out / "plan.json", plan)
    write_new(args.out / "plan-integrity.json", {"plan_sha256": digest(args.out / "plan.json")})
    print(f"Registered {sum(map(len, cases.values()))} cases across six models: {args.out / 'plan.json'}")


def load_plan(out):
    require(digest(out / "plan.json") == read(out / "plan-integrity.json")["plan_sha256"], "registered plan changed")
    plan = read(out / "plan.json")
    require(plan.get("schema") == "mesh-onnx.zero-touch-plan.v1" and set(plan["cases"]) == set(MODELS), "invalid six-model plan")
    freeze = plan.get("source_freeze", {})
    require(freeze.get("kind") in {"source_commit", "explicit_source_hash"} and
            freeze.get("sha256") == plan.get("source_sha256") == source_hash(plan["source_files_sha256"]),
            "held-out execution requires a registered frozen policy/source hash")
    expected = {task: list(OCR_CASES if task == "indra" else AUDIO_CASES if task == "whisper" else IMAGE_CASES) for task in MODELS}
    expected["minilm"] = [f"b{batch}-s{length}" for batch in (1, 4) for length in (32, 128)]
    require(all([row["case"] for row in plan["cases"][task]] == expected[task] for task in MODELS), "registered suite omits/reorders prescribed cases")
    return plan


def guard(plan, out, full=False, live_sources=True):
    failures = []
    try:
        if live_sources and source_files() != plan["source_files_sha256"]:
            failures.append("workspace source inventory/hash changed")
    except OSError as error:
        failures.append(f"workspace source inventory unreadable: {error}")
    for name, expected in plan["source_files_sha256"].items():
        path = out / "source" / name
        if not verify_file({"path": str(path), "sha256": expected}):
            failures.append(f"source snapshot changed: {name}")
    for name, item in plan["binaries"].items():
        path = out / item["artifact"]
        if not verify_file({"path": str(path), "bytes": item["bytes"], "sha256": item["sha256"]}):
            failures.append(f"native binary changed: {name}")
    if full:
        for item in plan["input_files"] + plan["asset_files"]:
            if not verify_file(item):
                failures.append(f"registered input/asset changed: {item['path']}")
    return {"valid": not failures, "failures": failures}


def stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    # A wrapper can exit while a descendant ignores SIGTERM. The group was
    # created by this call and is never an unrelated caller process group.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=30)


def tensor_binding(bundle_path, actual):
    expected = read(bundle_path)["inputs"]
    def identities(rows):
        result = {}
        for tensor in rows:
            name, kind, shape, values = (tensor[k] for k in ("name", "dtype", "shape", "data"))
            require(name not in result and math.prod(shape) == len(values), "invalid prepared tensor structure")
            fmt = "<f" if kind == "float32" else "<q" if kind == "int64" else None
            require(fmt, f"unsupported prepared tensor dtype {kind}")
            value = hashlib.sha256()
            for item in values:
                value.update(struct.pack(fmt, item))
            result[name] = (kind, shape, value.hexdigest())
        return result
    return identities(expected) == identities(actual)


def validate_native(native, task, case, device, threads, warmups, iterations, environment=None):
    problems = ane_policy_errors(native, device, environment)
    for name, wanted in (("task", task), ("device", device), ("cpu_threads", threads), ("diagnostic", False)):
        if native.get(name) != wanted:
            problems.append(f"resolved {name}: {native.get(name)!r} != {wanted!r}")
    if len(native.get("warmup_ms", [])) != warmups or len(native.get("samples_ms", [])) != iterations:
        problems.append("native warmup/sample count differs from plan")
    times = [native.get("load_ms"), *native.get("warmup_ms", []), *native.get("samples_ms", [])]
    if not all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in times):
        problems.append("native timing fields are missing, negative or nonfinite")
    rss = native.get("peak_rss_bytes")
    if rss is not None and (type(rss) is not int or rss < 0):
        problems.append("native peak RSS is not a nonnegative integer or unavailable")
    if task in HELDOUT:
        try:
            if not tensor_binding(case["tensor_bundle"], native.get("prepared_inputs", [])):
                problems.append("actual prepared tensors differ from registered bundle")
        except (ValueError, TypeError, KeyError, RuntimeError, struct.error) as error:
            problems.append(f"prepared tensor binding: {error}")
        if task == "minilm" and (native.get("batch"), native.get("sequence_length")) != (case["batch"], case["sequence_length"]):
            problems.append("resolved MiniLM shape differs from plan")
    return problems


def native_command(plan, out, task, case, device, threads, warmups, iterations, output, default=False):
    name = "heldout_bench" if task in HELDOUT else "models_bench"
    command = [str((out / plan["binaries"][name]["artifact"]).resolve()), "--task", task,
               "--model-dir", plan["assets"][task]["directory"], "--device", device,
               "--warmups", str(warmups), "--iterations", str(iterations), "--output", str(output.resolve())]
    if not default:
        command += ["--cpu-threads", str(threads)]
    for key in ("image", "audio", "batch", "sequence_length"):
        if key in case:
            command += ["--" + key.replace("_", "-"), str(case[key])]
    return command


def verify_record(directory, expected, plan_sha):
    require((directory / "record-integrity.json").is_file(), f"partial checkpoint retained without completion hash: {directory}")
    require(digest(directory / "record.json") == read(directory / "record-integrity.json")["sha256"], f"checkpoint metadata changed: {directory}")
    record = read(directory / "record.json")
    require(record.get("requested") == expected and record.get("plan_sha256") == plan_sha, f"checkpoint metadata differs: {directory}")
    for item in record["files"].values():
        path = directory / item["name"]
        require(path.is_file() and digest(path) == item["sha256"], f"checkpoint artifact changed: {path}")
    if record["status"] == "measured":
        native = read(directory / "native.json.gz")
        require(json_safe(native_fields(native)) == record["native"], f"checkpoint timing metadata differs from original native output: {directory}")
    return record


def run_cell(args, plan, stage, task, case, device, threads, label, warmups, iterations, default=False):
    directory = args.out / stage / task / case["case"] / label
    requested = {"stage": stage, "task": task, "case": case["case"], "device": device,
                 "cpu_threads": threads, "warmups": warmups, "iterations": iterations,
                 "thread_mode": "native_default" if default else "registered"}
    plan_sha = digest(args.out / "plan.json")
    if (directory / "record.json").is_file():
        require(args.resume, f"completed cell exists; use --resume to verify it: {directory}")
        return verify_record(directory, requested, plan_sha)
    require(not directory.exists(), f"partial cell retained; it is never restarted automatically: {directory}")
    directory.mkdir(parents=True)
    before = guard(plan, args.out)
    case_bindings = {item["path"]: item for item in plan["input_files"]}
    used_inputs = [case_bindings[case[key]] for key in ("image", "audio", "tensor_bundle") if key in case]
    for item in used_inputs:
        if not verify_file(item):
            before["failures"].append(f"registered case input changed: {item['path']}")
            before["valid"] = False
    require(before["valid"], f"registration invalid before cell: {before['failures']}")
    cache = args.out / "cache" / stage / task / case["case"]
    cache.mkdir(parents=True, exist_ok=True)
    empty_cache = not any(cache.iterdir())
    output = directory / "native.json"
    command = native_command(plan, args.out, task, case, device, threads, warmups, iterations, output, default)
    process, error, code, interrupted = None, None, None, False
    start = time.monotonic()
    with (directory / "native.log").open("x") as log:
        try:
            process = subprocess.Popen(command, cwd=REPO, env=dict(os.environ, ONNX_ANE_CACHE_DIR=str(cache.resolve())),
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write_new(directory / "started.json", {"pid": process.pid, "owned_process_group": process.pid,
                      "command": command, "requested": requested, "plan_sha256": plan_sha,
                      "utc": datetime.now(timezone.utc).isoformat()})
            code = process.wait(timeout=plan["timeout_seconds"])
            if code:
                error = f"native benchmark exited {code}; exact native error retained in native.log"
        except BaseException as exception:
            error = f"{type(exception).__name__}: {exception}"
            interrupted = isinstance(exception, (KeyboardInterrupt, SystemExit))
            if process is not None:
                stop_group(process)
                code = process.returncode
    native, problems = None, []
    if output.is_file():
        try:
            native = read(output)
            require(isinstance(native, dict), "native JSON must be an object")
            problems = validate_native(native, task, case, device, threads, warmups, iterations, environment=os.environ)
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exception:
            error = error or f"native JSON invalid: {type(exception).__name__}: {exception}"
        # Preserve exact original bytes, including invalid/partial output, losslessly.
        with output.open("rb") as source, (directory / "native.json.gz").open("xb") as target:
            with gzip.GzipFile(fileobj=target, mode="wb", mtime=0) as compressed:
                shutil.copyfileobj(source, compressed)
        output.unlink()
    elif error is None:
        error = "native benchmark returned without writing the requested output JSON"
    after = guard(plan, args.out)
    for item in used_inputs:
        if not verify_file(item):
            after["failures"].append(f"registered case input changed: {item['path']}")
            after["valid"] = False
    samples = native.get("samples_ms", []) if isinstance(native, dict) else []
    measured = bool(samples) and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples)
    if not measured and error is None:
        error = "native output contains no positive finite timed samples"
    fields = json_safe(native_fields(native)) if isinstance(native, dict) else {}
    record = {"schema": "mesh-onnx.zero-touch-cell.v1", "requested": requested, "plan_sha256": plan_sha,
              "status": "measured" if measured else "NOT RUN", "error": error,
              "configuration_valid": not problems and measured and code == 0 and error is None,
              "configuration_errors": problems, "native": fields, "command": command,
              "returncode": code, "wall_seconds": time.monotonic() - start,
              "cache_directory": str(cache.resolve()), "plugin_cache_empty_before": empty_cache,
              "integrity": {"before": before, "after": after}, "files": {}}
    for path in sorted(directory.iterdir()):
        if path.is_file():
            record["files"][path.name] = {"name": path.name, "sha256": digest(path), "bytes": path.stat().st_size}
    write_new(directory / "record.json", record)
    write_new(directory / "record-integrity.json", {"sha256": digest(directory / "record.json")})
    print(f"{stage}/{task}/{case['case']}/{label}: " + (f"{statistics.median(samples):.2f} ms" if measured else f"NOT RUN: {error}"), flush=True)
    if interrupted:
        raise KeyboardInterrupt
    require(after["valid"], f"source/binary changed during cell; timings retained but invalid: {directory}")
    return record


def usable(record):
    return record["status"] == "measured" and record["configuration_valid"] and not ane_policy_errors(record.get("native"), record.get("requested", {}).get("device")) and all(record["integrity"][key]["valid"] for key in ("before", "after"))


def geomean(values):
    values = list(values)
    return math.exp(statistics.mean(math.log(value) for value in values)) if values else None


def tune(args, plan):
    selection = {"plan_sha256": digest(args.out / "plan.json"), "quality_filters_selection": False, "models": {}}
    for task in MODELS:
        selection["models"][task] = {}
        for device in ("cpu", "ane"):
            scores = []
            for threads in plan["thread_search"]:
                rows = [run_cell(args, plan, "tuning", task, case, device, threads, f"{device}-t{threads}", 2, 3) for case in plan["cases"][task]]
                complete = all(usable(row) for row in rows)
                scores.append({"cpu_threads": threads, "complete": complete,
                               "case_medians_ms": [statistics.median(row["native"]["samples_ms"]) if row["status"] == "measured" else None for row in rows],
                               "geomean_ms": geomean(statistics.median(row["native"]["samples_ms"]) for row in rows) if complete else None,
                               "quality": "UNPROVEN until task checks; failed quality does not exclude timings or thread selection"})
            eligible = [row for row in scores if row["complete"]]
            chosen = min(eligible, key=lambda row: (row["geomean_ms"], row["cpu_threads"])) if eligible else None
            selection["models"][task][device] = {"cpu_threads": chosen["cpu_threads"] if chosen else 4,
                "selection_valid": chosen is not None, "reason": "lowest geometric mean over all fixed cases" if chosen else "no complete timed thread setting; default 4 retained for explicit failed/incomplete comparison", "screens": scores}
    same_or_new(args.out / "thread-selection.json", selection, args.resume)
    same_or_new(args.out / "thread-selection-integrity.json", {"sha256": digest(args.out / "thread-selection.json")}, args.resume)


def load_selection(out, plan, devices=("cpu",), complete=False):
    path = out / "thread-selection.json"
    require(digest(path) == read(out / "thread-selection-integrity.json")["sha256"], "thread selection changed after tuning")
    selected = read(path)
    require(selected.get("plan_sha256") == digest(out / "plan.json"), "thread selection belongs to another plan")
    for task in MODELS:
        for device in devices:
            chosen = selected.get("models", {}).get(task, {}).get(device)
            require(isinstance(chosen, dict), f"missing {device} selection for {task}; full compare requires tune, CPU-only selection supports aa/default-proof")
            threads = chosen.get("cpu_threads")
            require(type(threads) is int and threads in THREADS, f"invalid selected worker count: {task}/{device}")
            require(not complete or chosen.get("selection_valid") is True, f"no complete selected {device} setting for {task}")
    return selected


def tune_cpu(args, plan):
    schedule = cpu_tuning_schedule()
    require(plan.get("cpu_only_tuning") == schedule, "CPU-only tuning schedule must be pinned at registration")
    selection = {"plan_sha256": digest(args.out / "plan.json"), "quality_filters_selection": False,
                 "mode": "cpu-only", "schedule": schedule, "models": {task: {} for task in MODELS}}
    records = {}
    for round_number, order in enumerate(schedule["worker_order"], 1):
        for task in MODELS:
            for threads in order:
                for case in plan["cases"][task]:
                    records[task, threads, case["case"], round_number] = run_cell(
                        args, plan, "tuning-cpu", task, case, "cpu", threads,
                        f"r{round_number}-cpu-t{threads}", 2, 3)
    for task in MODELS:
        scores = []
        for threads in THREADS:
            cells = [[records[task, threads, case["case"], r] for r in (1, 2)] for case in plan["cases"][task]]
            complete = all(usable(row) for rows in cells for row in rows)
            round_medians = [[statistics.median(row["native"]["samples_ms"]) if row["status"] == "measured" else None for row in rows] for rows in cells]
            case_medians = [statistics.median(values) if all(value is not None for value in values) else None for values in round_medians]
            scores.append({"cpu_threads": threads, "complete": complete,
                           "case_round_medians_ms": round_medians, "case_medians_ms": case_medians,
                           "geomean_ms": geomean(case_medians) if complete else None,
                           "quality": "UNPROVEN until task checks; quality never filters timing or selection"})
        eligible = [row for row in scores if row["complete"]]
        chosen = min(eligible, key=lambda row: (row["geomean_ms"], row["cpu_threads"])) if eligible else None
        selection["models"][task]["cpu"] = {"cpu_threads": chosen["cpu_threads"] if chosen else 4,
            "selection_valid": chosen is not None, "reason": schedule["score"] if chosen else "no complete timed CPU setting; failed cells retained",
            "screens": scores}
    same_or_new(args.out / "thread-selection.json", selection, args.resume)
    same_or_new(args.out / "thread-selection-integrity.json", {"sha256": digest(args.out / "thread-selection.json")}, args.resume)


def aa_registration(out, plan):
    return {"schema": "mesh-onnx.zero-touch-aa.v1", "plan_sha256": digest(out / "plan.json"),
            "thread_selection_sha256": digest(out / "thread-selection.json"), "cases": plan["cases"],
            "repeats": 2, "warmups": 2, "iterations": 5, "cells": 44}


def aa(args, plan):
    selected = load_selection(args.out, plan, complete=True)
    value = aa_registration(args.out, plan)
    require(sum(map(len, plan["cases"].values())) == 22, "A/A requires the complete fixed suite")
    if not (args.out / "aa-registration.json").exists():
        require(not (args.out / "aa").exists() and not (args.out / "cache/aa").exists(), "A/A cells/cache predate registration")
    same_or_new(args.out / "aa-registration.json", value, args.resume)
    same_or_new(args.out / "aa-registration-integrity.json", {"sha256": digest(args.out / "aa-registration.json")}, args.resume)
    for task in MODELS:
        threads = selected["models"][task]["cpu"]["cpu_threads"]
        for case in plan["cases"][task]:
            for repeat in (1, 2):
                run_cell(args, plan, "aa", task, case, "cpu", threads, f"cpu-{repeat}", 2, 5)


def compare(args, plan):
    # Validate both selections before registration or any native A/A/default work.
    selection = load_selection(args.out, plan, devices=("cpu", "ane"))
    selection_path = args.out / "thread-selection.json"
    same_or_new(args.out / "comparison-registration.json", {"plan_sha256": digest(args.out / "plan.json"),
                "thread_selection_sha256": digest(selection_path), "round_order": plan["round_order"]}, args.resume)
    # These are the first comparison records, on the exact selected CPU settings.
    for task in MODELS:
        threads = selection["models"][task]["cpu"]["cpu_threads"]
        for case in plan["cases"][task]:
            for repeat in (1, 2):
                run_cell(args, plan, "aa", task, case, "cpu", threads, f"cpu-{repeat}", 2, 5)
    for task in MODELS:
        for case in plan["cases"][task]:
            for device in ("cpu", "ane"):
                run_cell(args, plan, "default", task, case, device, 4, device, 2, 5, default=True)
    for index, order in enumerate(plan["round_order"], 1):
        for task in MODELS:
            for case in plan["cases"][task]:
                for device in order:
                    threads = selection["models"][task][device]["cpu_threads"]
                    run_cell(args, plan, "comparison", task, case, device, threads, f"r{index}-{device}", 2, 5)


def load_helper(out, name):
    path = out / "source/scripts" / name
    if not path.is_file():
        return None
    sys.dont_write_bytecode = True
    # Use frozen source helpers, including their sibling benchmark_models import.
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("zero_touch_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_record(out, path):
    return read(out / path / "native.json.gz")


def quality(args, plan, task, case, directory, native, helpers, reference_stage="aa"):
    refs = [args.out / reference_stage / task / case["case"] / f"cpu-{i}" for i in (1, 2)]
    if not all((path / "record.json").is_file() and usable(read(path / "record.json")) for path in refs):
        return {"verdict": "UNPROVEN", "reason": "two valid fresh-process CPU A/A controls are missing"}
    reference, repeat = [read(path / "native.json.gz") for path in refs]
    if not all(row.get("finite_outputs") for row in (reference, repeat, native)):
        return {"verdict": "FAIL", "reason": "native output finiteness failed"}
    try:
        if task in HELDOUT:
            helper = helpers["heldout"]
            if helper is None:
                return {"verdict": "UNPROVEN", "reason": "frozen held-out task-quality helper unavailable"}
            gallery = None
            if task == "minilm" and case["batch"] == 1:
                gallery_paths = [args.out / "aa/minilm" / f"b4-s{case['sequence_length']}" / f"cpu-{i}" for i in (1, 2)]
                if all((path / "native.json.gz").is_file() for path in gallery_paths):
                    gallery = {key: read(path / "native.json.gz") for key, path in zip(("reference", "repeat"), gallery_paths)}
            return helper.compare_records(task, reference, repeat, native, gallery_record=gallery)
        helper = helpers["tasks"]
        if helper is None:
            return {"verdict": "UNPROVEN", "reason": "frozen task-quality helper unavailable"}
        return helper.compare_records(task, reference, repeat, native)
    except (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError) as error:
        return {"verdict": "FAIL", "reason": f"invalid native task outputs: {type(error).__name__}: {error}"}


def percentile(values, fraction):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * fraction) - 1)]


def metrics(rows, rounds):
    measured = [row for row in rows if row and row["status"] == "measured"]
    valid = [row for row in rows if row and usable(row)]
    medians = [statistics.median(row["native"]["samples_ms"]) for row in valid]
    first = [row["native"]["load_ms"] + row["native"]["warmup_ms"][0] for row in valid]
    rss = [row["native"]["peak_rss_bytes"] for row in valid if row["native"].get("peak_rss_bytes") is not None]
    return {"complete": len(valid) == rounds, "measured_processes": len(measured), "valid_processes": len(valid),
            "cpu_threads": valid[0]["requested"]["cpu_threads"] if valid else None,
            "round_medians_ms": medians, "median_ms": statistics.median(medians) if medians else None,
            "pooled_p95_ms": percentile([x for row in valid for x in row["native"]["samples_ms"]], .95) if valid else None,
            "sequential_requests_per_second": 1000 / statistics.median(medians) if medians else None,
            "first_process_load_plus_first_ms": first[0] if first else None,
            "first_process_plugin_cache_empty": valid[0]["plugin_cache_empty_before"] if valid else None,
            "cached_fresh_process_load_plus_first_median_ms": statistics.median(first[1:]) if len(first) > 1 else None,
            "median_peak_rss_bytes": statistics.median(rss) if rss else None,
            "limits": "startup excludes file/image reads; OS caches not flushed; process RSS excludes external Core ML services"}


def verdict(values):
    return "FAIL" if "FAIL" in values else "PASS" if values and all(value == "PASS" for value in values) else "UNPROVEN"


def screen_development(args, plan):
    """Check every development input without running either held-out model."""
    helper = {"tasks": load_helper(args.out, "check_zero_touch_quality.py")}
    rows = []
    for task in MODELS:
        if task in HELDOUT:
            continue
        for case in plan["cases"][task]:
            controls = [run_cell(args, plan, "development-aa", task, case, "cpu", 4,
                                 f"cpu-{i}", 2, 5) for i in (1, 2)]
            candidate = run_cell(args, plan, "development", task, case, "ane", 4, "ane", 2, 5)
            # Run every timing before checking quality, including incorrect cases.
            if usable(candidate):
                native = read(args.out / "development" / task / case["case"] / "ane/native.json.gz")
                check = quality(args, plan, task, case, None, native, helper,
                                reference_stage="development-aa")
            else:
                check = {"verdict": "UNPROVEN", "reason": "candidate runtime/configuration failed; exact error retained"}
            cpu = [statistics.median(row["native"]["samples_ms"]) for row in controls if usable(row)]
            ane = statistics.median(candidate["native"]["samples_ms"]) if usable(candidate) else None
            rows.append({"task": task, "case": case["case"], "cpu_process_medians_ms": cpu,
                         "ane_median_ms": ane, "quality": check,
                         "cpu_controls_complete": len(cpu) == 2,
                         "candidate_status": candidate["status"]})
    result = {"schema": "mesh-onnx.development-screen.v1", "plan_sha256": digest(args.out / "plan.json"),
              "cases": rows, "heldout_models_executed": [], "hardware": "UNPROVEN",
              "limits": "Exploratory default-thread development screen, not balanced final performance proof. Task checks cover fixtures only; depth requires separate structural review."}
    same_or_new(args.out / "development-summary.json", result, args.resume)
    print("\n| Model / case | CPU control median ms | ANE median ms | Task quality |\n|---|---:|---:|---|")
    for row in rows:
        cpu = f"{statistics.median(row['cpu_process_medians_ms']):.2f}" if row["cpu_controls_complete"] else "INCOMPLETE"
        ane = f"{row['ane_median_ms']:.2f}" if row["ane_median_ms"] is not None else "NOT RUN"
        print(f"| {row['task']} / {row['case']} | {cpu} | {ane} | {row['quality']['verdict']} |")


def report(args, plan):
    plan_sha = digest(args.out / "plan.json")
    helpers = {"tasks": load_helper(args.out, "check_zero_touch_quality.py"), "heldout": load_helper(args.out, "check_heldout_quality.py")}
    records, quality_rows = {}, {}
    for path in sorted(args.out.glob("*/**/record.json")):
        if path.parts[len(args.out.parts)] not in {"tuning", "tuning-cpu", "aa", "default", "comparison"}:
            continue
        stored = read(path)
        row = verify_record(path.parent, stored["requested"], plan_sha)
        key = str(path.parent.relative_to(args.out))
        records[key] = row
        request = row["requested"]
        case = next(item for item in plan["cases"][request["task"]] if item["case"] == request["case"])
        quality_rows[key] = quality(args, plan, request["task"], case, path.parent, read(path.parent / "native.json.gz"), helpers) if row["status"] == "measured" else {"verdict": "UNPROVEN", "reason": row["error"]}
    models = {}
    for task in MODELS:
        cases = {}
        for case in plan["cases"][task]:
            name = case["case"]
            devices = {device: metrics([records.get(f"comparison/{task}/{name}/r{i}-{device}") for i in range(1, 7)], 6) for device in ("cpu", "ane")}
            complete = all(row["complete"] for row in devices.values())
            case_quality = [quality_rows.get(f"comparison/{task}/{name}/r{i}-{device}", {}).get("verdict", "UNPROVEN") for i in range(1, 7) for device in ("cpu", "ane")]
            defaults = {device: metrics([records.get(f"default/{task}/{name}/{device}")], 1) for device in ("cpu", "ane")}
            cases[name] = {"devices": devices, "default_setting_devices": defaults, "complete": complete,
                           "cpu_over_ane_ratio": devices["cpu"]["median_ms"] / devices["ane"]["median_ms"] if complete else None,
                           "quality": verdict(case_quality), "hardware": "PENDING"}
            if task == "whisper":
                for row in devices.values():
                    row["audio_seconds"] = case["audio_seconds"]
                    row["real_time_factor"] = row["median_ms"] / (case["audio_seconds"] * 1000) if row["median_ms"] else None
        complete = all(row["complete"] for row in cases.values())
        models[task] = {"cases": cases, "complete": complete,
                        "cpu_over_ane_ratio": geomean(row["cpu_over_ane_ratio"] for row in cases.values()) if complete else None,
                        "quality": verdict([row["quality"] for row in cases.values()]), "hardware": "PENDING"}
    # One common paired-round resample keeps all cases and models together.
    rng = random.Random(0)
    distributions = {task: [] for task in MODELS}
    case_distributions = {(task, name): [] for task in MODELS for name in models[task]["cases"]}
    suite = []
    for _ in range(10000):
        indices = [rng.randrange(6) for _ in range(6)]
        model_ratios = []
        for task in MODELS:
            ratios = []
            for name, case in models[task]["cases"].items():
                if case["complete"]:
                    cpu, ane = [case["devices"][device]["round_medians_ms"] for device in ("cpu", "ane")]
                    value = statistics.median(cpu[i] for i in indices) / statistics.median(ane[i] for i in indices)
                    case_distributions[task, name].append(value)
                    ratios.append(value)
            if len(ratios) == len(models[task]["cases"]):
                value = geomean(ratios)
                distributions[task].append(value)
                model_ratios.append(value)
        if len(model_ratios) == len(MODELS):
            suite.append(geomean(model_ratios))
    for task, model in models.items():
        model["paired_round_bootstrap_ci95"] = [percentile(distributions[task], p) for p in (.025, .975)] if distributions[task] else None
        interval = model["paired_round_bootstrap_ci95"]
        model["no_more_than_5_percent_slower"] = "UNPROVEN" if not interval or interval[0] < 1 / 1.05 <= interval[1] else "PASS" if interval[0] >= 1 / 1.05 else "FAIL"
        for name, row in model["cases"].items():
            values = case_distributions[task, name]
            row["paired_round_bootstrap_ci95"] = [percentile(values, p) for p in (.025, .975)] if values else None
    # Held-out per-case checks are insufficient if decisions vary across batch/padding.
    signatures = {}
    for key, row in quality_rows.items():
        if key.startswith("comparison/minilm/") and row.get("decision_signature"):
            all_signatures = [row["decision_signature"], *[item["decision_signature"] for item in row.get("snapshot_decisions", []) if item.get("decision_signature")]]
            for signature in all_signatures:
                for query, neighbors in zip(signature.get("query_sentence_indices", []), signature.get("ordered_neighbors", [])):
                    signatures.setdefault(query, set()).add(tuple(neighbors))
    cross_case = {"verdict": "FAIL" if any(len(rows) > 1 for rows in signatures.values()) else "PASS" if set(signatures) == {0, 1, 2, 3} and models["minilm"]["complete"] else "UNPROVEN",
                  "decision_variants_by_query": {str(key): [list(row) for row in sorted(rows)] for key, rows in signatures.items()}}
    models["minilm"]["quality"] = verdict([models["minilm"]["quality"], cross_case["verdict"]])
    complete = all(row["complete"] for row in models.values())
    aggregate = geomean(row["cpu_over_ane_ratio"] for row in models.values()) if complete else None
    integrity = guard(plan, args.out, live_sources=False)
    selection_path = args.out / "thread-selection.json"
    selection_valid = False
    if selection_path.is_file() and (args.out / "thread-selection-integrity.json").is_file():
        require(digest(selection_path) == read(args.out / "thread-selection-integrity.json")["sha256"], "thread selection changed")
        selection = read(selection_path)
        require(selection["plan_sha256"] == plan_sha, "thread selection references a different plan")
        selection_valid = all(selection.get("models", {}).get(task, {}).get(device, {}).get("selection_valid", False) for task in MODELS for device in ("cpu", "ane"))
    else:
        selection = None
    events = [read(path) for path in sorted((args.out / "stage-events").glob("*.json"))]
    completed_compare = any(event.get("stage") == "compare" and event.get("error") is None for event in events)
    stage_integrity = bool(events) and all(event.get("before", {}).get("valid") and event.get("after", {}).get("valid") for event in events)
    protocol_integrity = bool(integrity["valid"] and selection_valid and stage_integrity and completed_compare)
    target_met = bool(complete and aggregate >= 1.5 and
                      all(row["cpu_over_ane_ratio"] >= 1 / 1.05 for row in models.values()))
    target_verdict = "PASS" if complete and protocol_integrity and target_met else "FAIL" if complete and protocol_integrity else "UNPROVEN"
    task_quality = verdict([row["quality"] for row in models.values()])
    speed_claim = ("FAIL: registered performance target missed; quality and hardware qualification remain separate"
                   if target_verdict == "FAIL" else
                   "FAIL: task quality failed; hardware qualification remains separate"
                   if protocol_integrity and task_quality == "FAIL" else
                   "UNPROVEN: separate matched hardware proof and final task-quality evidence required")
    result = {"schema": "mesh-onnx.zero-touch-summary.v1", "plan_sha256": plan_sha, "models": models,
              "all_six_models_complete": complete, "suite_geomean_cpu_over_ane": aggregate,
              "suite_paired_round_bootstrap_ci95": [percentile(suite, p) for p in (.025, .975)] if suite else None,
              "target_point_estimates_met": target_met, "performance_target_verdict": target_verdict,
              "quality": task_quality, "minilm_cross_case_quality": cross_case,
              "hardware_proof": plan["hardware_proof"], "snapshot_integrity": integrity,
              "thread_selection": selection, "thread_selection_valid": selection_valid,
              "stage_integrity": stage_integrity, "completed_comparison_stage": completed_compare,
              "comparison_protocol_integrity": protocol_integrity,
              "speed_claim": speed_claim,
              "record_quality": quality_rows, "records": records,
              "limits": ["all failed/slower/changed-output rows retained", "cross-precision native complete tasks; no HTTP/concurrency/capacity claim", "fixture agreement only, not general task accuracy", "point targets do not establish nonregression when confidence intervals are inconclusive", "thread tuning/default and startup tracks are separate from final warm latency"]}
    versions = args.out / "reports"
    versions.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = versions / f"{stamp}.json"
    write_new(output, result)
    lines = ["# Zero-touch ONNX CPU / ANE comparison", "", "Complete native task timings; original pinned FP32 bundles, generic mixed precision on ANE. Hardware proof is pending. All six models and every registered case remain in the report.", "", "| Model | CPU case GM ms | ANE case GM ms | CPU/ANE [95% CI] | Task quality | Hardware |", "|---|---:|---:|---|---|---|"]
    for task, model in models.items():
        gm = [geomean(row["devices"][device]["median_ms"] for row in model["cases"].values()) if model["complete"] else None for device in ("cpu", "ane")]
        fmt = lambda value: f"{value:.2f}" if value is not None else "INCOMPLETE"
        ci = model["paired_round_bootstrap_ci95"]
        ratio = f"{model['cpu_over_ane_ratio']:.2f}× [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "INCOMPLETE"
        lines.append(f"| {task} | {fmt(gm[0])} | {fmt(gm[1])} | {ratio} | {model['quality']} | PENDING |")
    suite_value = f"{aggregate:.3f}×" if aggregate is not None else "INCOMPLETE; failed/missing cases retained"
    lines += ["", "| Suite metric | Result |", "|---|---|", f"| Equal-model geometric mean CPU/ANE | {suite_value} |",
              f"| Registered performance target | {target_verdict} |", "", f"Speed claim: {speed_claim}.", "",
              f"Full per-case p95, startup, RSS, thread/default tracks, quality diagnostics and failures: `{output.name}`."]
    fmt = lambda value: f"{value:.2f}" if value is not None else "—"
    lines += ["", "| Model / case | CPU median / p95 ms | ANE median / p95 ms | Threads CPU / ANE | Process peak RSS MiB CPU / ANE | Task quality |", "|---|---:|---:|---|---:|---|"]
    for task, model in models.items():
        for name, case in model["cases"].items():
            cpu, ane = [case["devices"][device] for device in ("cpu", "ane")]
            rss = [row["median_peak_rss_bytes"] / 2**20 if row["median_peak_rss_bytes"] is not None else None for row in (cpu, ane)]
            lines.append(f"| {task} / {name} | {fmt(cpu['median_ms'])} / {fmt(cpu['pooled_p95_ms'])} | {fmt(ane['median_ms'])} / {fmt(ane['pooled_p95_ms'])} | {cpu['cpu_threads']} / {ane['cpu_threads']} | {fmt(rss[0])} / {fmt(rss[1])} | {case['quality']} |")
    lines += ["", "Startup is load + first complete request, in seconds. First comparison process uses its case's initially empty plugin cache; OS/global caches are not flushed.", "", "| Model / case | CPU first / later cached median s | ANE first / later cached median s |", "|---|---:|---:|"]
    for task, model in models.items():
        for name, case in model["cases"].items():
            values = [row[key] / 1000 if row[key] is not None else None for row in (case["devices"]["cpu"], case["devices"]["ane"]) for key in ("first_process_load_plus_first_ms", "cached_fresh_process_load_plus_first_median_ms")]
            lines.append(f"| {task} / {name} | {fmt(values[0])} / {fmt(values[1])} | {fmt(values[2])} / {fmt(values[3])} |")
    with (versions / f"{stamp}.md").open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("source-hash", "register", "screen-development", "tune", "tune-cpu", "aa", "compare", "report"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--models-dir", type=Path, default=Path("build/zero-touch-ane/models"))
    parser.add_argument("--inputs-dir", type=Path, default=Path("build/zero-touch-ane/inputs"))
    parser.add_argument("--input-manifest", type=Path, default=Path("build/zero-touch-ane/input-manifest/manifest.json"))
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/models_bench"))
    parser.add_argument("--heldout-binary", type=Path, default=Path("target/release/examples/heldout_bench"))
    freeze = parser.add_mutually_exclusive_group()
    freeze.add_argument("--source-commit")
    freeze.add_argument("--frozen-source-sha256")
    parser.add_argument("--timeout", type=int, default=900, help="per-native-process timeout, pinned at registration")
    parser.add_argument("--resume", action="store_true", help="verify/reuse completed cells; failed or partial cells are never retried")
    args = parser.parse_args()
    if args.stage == "source-hash":
        print(source_hash(source_files()))
        return
    if args.out is None:
        parser.error("--out is required")
    require(args.timeout > 0, "timeout must be positive")
    for field in ("out", "models_dir", "inputs_dir", "input_manifest", "binary", "heldout_binary"):
        setattr(args, field, resolve(getattr(args, field)))
    if args.stage == "register":
        register(args)
        return
    with locked(args.out):
        plan = load_plan(args.out)
        if args.stage == "report":
            report(args, plan)
            return
        before = guard(plan, args.out, full=True)
        require(before["valid"], f"registration invalid before {args.stage}: {before['failures']}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        event = {"stage": args.stage, "before": before, "environment_before": environment(), "error": None,
                 "plan_sha256": digest(args.out / "plan.json"), "completed": False}
        if args.stage == "aa":
            event["thread_selection_sha256"] = digest(args.out / "thread-selection.json")
        try:
            {"tune": tune, "tune-cpu": tune_cpu, "aa": aa, "compare": compare, "screen-development": screen_development}[args.stage](args, plan)
            event["completed"] = True
            if args.stage == "aa":
                event["aa_registration_sha256"] = digest(args.out / "aa-registration.json")
        except BaseException as error:
            event["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            event["after"] = guard(plan, args.out, full=True)
            event["environment_after"] = environment()
            write_new(args.out / "stage-events" / f"{stamp}-{args.stage}.json", event)
        require(event["after"]["valid"], "source/binary/input/assets changed during stage; retained records are unqualified")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
