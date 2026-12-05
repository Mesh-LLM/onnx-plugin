#!/usr/bin/env python3
"""Record first-use and cached fresh-process OCR costs with dedicated empty caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from benchmark_zero_touch import ane_policy_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/indra_bench"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=Path("tests/fixtures/scan.png"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--ane-threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    binary_hash = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    rows = []
    reference = None
    for device, threads in [("cpu", args.cpu_threads), ("ane", args.ane_threads)]:
        cache = (args.out / f"cache-{device}").resolve()
        for mode in ["empty-plugin-cache", "cached-fresh-process"]:
            label = f"{device}-{mode}"
            output = args.out / f"{label}.json"
            env = dict(os.environ, ONNX_ANE_CACHE_DIR=str(cache))
            command = [str(args.binary.resolve()), "--model-dir", str(args.model_dir.resolve()),
                       "--image", str(args.image.resolve()), "--device", device,
                       "--threads", str(threads), "--warmups", "0", "--iterations", "3",
                       "--output", str(output.resolve())]
            start = time.monotonic()
            with (args.out / f"{label}.log").open("w") as log:
                subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=600)
            wall_ms = (time.monotonic() - start) * 1000
            result = json.loads(output.read_text())
            if reference is None:
                reference = result["content"]
            policy_errors = ane_policy_errors(result, device, env)
            row = {"device": device, "threads": threads, "mode": mode,
                   "ane_policy_errors":policy_errors,"ane_policy_valid":not policy_errors,
                   "candidate_policy":"CPUOnly control (not ANE)" if policy_errors else device,
                   "load_ms": result["load_ms"], "first_page_ms": result["samples_ms"][0],
                   "load_plus_first_page_ms": result["load_ms"] + result["samples_ms"][0],
                   "following_pages_ms": result["samples_ms"][1:], "three_page_process_wall_ms": wall_ms,
                   "cache_bytes_after": sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()),
                   "quality_exact": result["content"] == reference and result["repeat_content_exact"] and result["finite_outputs"]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if hashlib.sha256(args.binary.read_bytes()).hexdigest() != binary_hash:
        raise RuntimeError("benchmark binary changed during cold-cost measurement")
    report = {"rows": rows, "binary_sha256": binary_hash,
              "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
              "limits": "Dedicated empty plugin caches; OS and Core ML global compiler caches are not flushed. Three-page process wall time includes process startup and decoding; load+first_page excludes those costs."}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(row["quality_exact"] for row in rows):
        raise RuntimeError("quality differed; all timings retained")
    if any(row["ane_policy_errors"] for row in rows):
        raise RuntimeError("CPUOnly control is ineligible for ANE performance; all cold timings retained")


if __name__ == "__main__":
    main()
