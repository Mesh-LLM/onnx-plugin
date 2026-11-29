#!/usr/bin/env python3
"""Capture ANE hardware predictions separately from latency measurements (macOS/Xcode)."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET
from benchmark_zero_touch import ane_policy_errors, cpu_only_control


def summarize(path):
    root = ET.parse(path).getroot()
    ids = {element.attrib["id"]: element for element in root.iter() if "id" in element.attrib}

    def resolve(element):
        return resolve(ids[element.attrib["ref"]]) if "ref" in element.attrib else element

    node = root.find("node")
    columns = [column.findtext("mnemonic") for column in node.find("schema").findall("col")]
    labels = Counter()
    durations = Counter()
    intervals = []
    for row in node.findall("row"):
        values = {column: resolve(value) for column, value in zip(columns, row)}
        label = values["event-label"].attrib.get("fmt", "")
        duration = int(values["duration"].text)
        labels[label] += 1
        durations[label] += duration / 1e6
        intervals.append({"start_ns": int(values["start"].text), "duration_ns": duration, "label": label})
    return {"labels": dict(labels), "duration_ms_by_label": dict(durations),
            "prediction_intervals": sum(count for label, count in labels.items() if "Prediction" in label),
            "intervals": intervals, "xml_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "ane"], required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/indra_bench"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=Path("tests/fixtures/scan.png"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    trace = args.out.resolve() / "hardware.trace"
    binary_sha256 = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    child = None
    recorder = None
    ready = (args.out / "ready").resolve()
    start = (args.out / "start").resolve()
    with (args.out / "record.log").open("w") as log:
        try:
            with (args.out / "engine.log").open("w") as engine_log:
                child = subprocess.Popen([str(args.binary.resolve()), "--model-dir", str(args.model_dir.resolve()), "--image", str(args.image.resolve()), "--threads", str(args.threads), "--device", args.device, "--warmups", "2", "--iterations", "60", "--ready-file", str(ready), "--start-file", str(start), "--output", str((args.out / "engine.json").resolve())], stdout=engine_log, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 180
                while not ready.exists():
                    if child.poll() is not None:
                        raise RuntimeError("benchmark exited before completing warmup; see engine.log")
                    if time.monotonic() > deadline:
                        raise RuntimeError("benchmark warmup timed out")
                    time.sleep(0.1)
                recorder = subprocess.Popen(["xcrun", "xctrace", "record", "--template", "Core ML", "--all-processes", "--time-limit", "8s", "--output", str(trace)], stdout=log, stderr=subprocess.STDOUT)
                time.sleep(3)
                if recorder.poll() is not None:
                    raise RuntimeError("xctrace exited before workload start; see record.log")
                start.write_text("start\n")
                child.wait(timeout=120)
                if child.returncode:
                    raise RuntimeError(f"benchmark failed with exit {child.returncode}")
            recorder.wait(timeout=180)
            if recorder.returncode:
                raise RuntimeError(f"xctrace failed with exit {recorder.returncode}")
        finally:
            if child is not None and child.poll() is None:
                child.kill()
                child.wait(timeout=30)
            if recorder is not None and recorder.poll() is None:
                recorder.terminate()
                recorder.wait(timeout=30)
    subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc", "--output", str((args.out / "toc.xml").resolve())], check=True, capture_output=True, timeout=120)
    toc = ET.parse(args.out / "toc.xml")
    schemas = {table.attrib["schema"] for table in toc.findall(".//table")}
    reports = {}
    for schema in ["ane-hw-intervals", "ane-hw-intervals-internal"]:
        if schema not in schemas:
            continue
        path = args.out / f"{schema}.xml"
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
        subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", xpath, "--output", str(path.resolve())], check=True, capture_output=True, timeout=120)
        reports[schema] = summarize(path)
    if hashlib.sha256(args.binary.read_bytes()).hexdigest() != binary_sha256:
        raise RuntimeError("benchmark binary changed during hardware capture")
    result = {"device": args.device, "pid": child.pid, "schemas": reports,
              "threads": args.threads, "capture": "8 seconds; started after two warmups, workload released 3 seconds after recorder launch; 60 pages",
              "binary_sha256": binary_sha256,
              "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "limits": "System-wide hardware activity; correlate with matched CPU control and partition placement. Instrumented timings are excluded from the benchmark."}
    try:
        native = json.loads((args.out / 'engine.json').read_text())
        result['cpu_only_control'] = cpu_only_control(native) or (args.device == 'ane' and os.environ.get('ONNX_COREML_CPU_ONLY_CONTROL') == '1')
        result['ane_policy_errors'] = ane_policy_errors(result, args.device)
    except (ValueError, TypeError) as error:
        result['ane_policy_errors'] = [f'native policy unreadable: {type(error).__name__}: {error}']
    result['ane_policy_valid'] = not result['ane_policy_errors']
    (args.out / "hardware-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"device": args.device, "schemas": {key: {k: v for k, v in value.items() if k != "intervals"} for key, value in reports.items()}}, indent=2))


if __name__ == "__main__":
    main()
