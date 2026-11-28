#!/usr/bin/env bash
# Run from a checkout of the accompanying source on an Apple Silicon Mac.
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN_ROOT="${1:-build/indra-ane-reproduce}"
mkdir -p "$RUN_ROOT"
RUN_ROOT="$(cd "$RUN_ROOT" && pwd)"
python3 scripts/fetch_indra.py "$RUN_ROOT/model"
cargo build --locked --release --features coreml --examples
xcrun swiftc -warnings-as-errors -parse-as-library scripts/coreml_placement.swift \
  -o "$RUN_ROOT/coreml-placement"
export ONNX_ANE_CACHE_DIR="$RUN_ROOT/cache"
./target/release/examples/indra_quality --model-dir "$RUN_ROOT/model" \
  --cpu-threads 8 --ane-threads 4 --output "$RUN_ROOT/quality.json"
python3 scripts/benchmark_indra.py --model-dir "$RUN_ROOT/model" \
  --cpu-threads 8 --ane-threads 4 --out "$RUN_ROOT/comparison" \
  --placement-tool "$RUN_ROOT/coreml-placement"
python3 scripts/cold_indra.py --model-dir "$RUN_ROOT/model" --out "$RUN_ROOT/cold-costs"
python3 scripts/trace_indra.py --device cpu --threads 8 \
  --model-dir "$RUN_ROOT/model" --out "$RUN_ROOT/hardware-cpu"
python3 scripts/trace_indra.py --device ane --threads 4 \
  --model-dir "$RUN_ROOT/model" --out "$RUN_ROOT/hardware-ane"
