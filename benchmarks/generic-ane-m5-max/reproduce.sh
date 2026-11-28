#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN_ROOT="${1:-build/generic-ane-reproduce}"
mkdir -p "$RUN_ROOT"
RUN_ROOT="$(cd "$RUN_ROOT" && pwd)"
python3 scripts/fetch_benchmark_models.py "$RUN_ROOT/models"
cargo build --locked --release --features coreml --examples
xcrun swiftc -warnings-as-errors -parse-as-library scripts/coreml_placement.swift \
  -o "$RUN_ROOT/coreml-placement"
export ONNX_ANE_CACHE_DIR="$RUN_ROOT/cache"
python3 scripts/benchmark_models.py --models-dir "$RUN_ROOT/models" \
  --out "$RUN_ROOT/comparison" \
  --thread-settings benchmarks/generic-ane-m5-max/thread-settings.json \
  --cache-dir "$RUN_ROOT/cache"
python3 scripts/collect_models_evidence.py --comparison "$RUN_ROOT/comparison" \
  --models-dir "$RUN_ROOT/models" --out "$RUN_ROOT/evidence" \
  --placement-tool "$RUN_ROOT/coreml-placement" --cache-dir "$RUN_ROOT/cache"
python3 scripts/report_models.py --comparison "$RUN_ROOT/comparison" \
  --evidence "$RUN_ROOT/evidence" --output "$RUN_ROOT/REPORT.md"
