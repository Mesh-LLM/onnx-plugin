#!/usr/bin/env python3
"""Fetch pinned FP32 task bundles and optional zero-touch held-out models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

MODELS = {
    "indra": ("datalab-to/indra-ocr", "bd02167fdf2005a19962cc15188f8496a2c87d3b", [
        "meta.json", "det.onnx", "rec.onnx", "script.onnx", "order.onnx", "orient.onnx",
        "rec_cjk.onnx", "rec_rtl.onnx", "rec_world.onnx"]),
    "clip": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523", [
        "onnx/vision_model.onnx", "onnx/text_model.onnx", "tokenizer.json", "config.json",
        "preprocessor_config.json", "tokenizer_config.json"]),
    "whisper": ("onnx-community/whisper-tiny", "ff4177021cc41f7db950912b73ea4fdf7d01d8e7", [
        "onnx/encoder_model.onnx", "onnx/decoder_model_merged.onnx", "tokenizer.json", "config.json",
        "preprocessor_config.json", "tokenizer_config.json", "generation_config.json"]),
    "depth": ("onnx-community/depth-anything-v2-small-ONNX", "c3b67641fd837b2368757101311e5d21e511441e", [
        "onnx/model.onnx", "onnx/model.onnx_data", "config.json", "preprocessor_config.json"]),
    "mobilenet": ("onnxmodelzoo/mobilenetv2-12", "23a2a25eaaa6fcd61865414c8a1acf13dda66b7a", [
        "mobilenetv2-12.onnx"]),
    "minilm": ("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9", [
        "onnx/model.onnx", "tokenizer.json", "config.json", "tokenizer_config.json"]),
}
DEFAULT_TASKS = ("indra", "clip", "whisper", "depth")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def fetch_model(root, task, workers):
    repo, revision, files = MODELS[task]
    directory = root / task
    directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", timeout=60) as response:
        metadata = json.load(response)
    entries = {entry["rfilename"]: entry for entry in metadata["siblings"]}
    missing = set(files) - entries.keys()
    if missing:
        raise RuntimeError(f"{task} revision missing {sorted(missing)}")

    def fetch(name):
        entry = entries[name]
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".download")
            with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", timeout=180) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            temporary.replace(path)
        sha256 = digest(path)
        if path.stat().st_size != entry["size"] or ("lfs" in entry and sha256 != entry["lfs"]["sha256"]):
            raise RuntimeError(f"verification failed for {path}; remove the corrupt file and retry")
        print(f"{task}/{name}: verified {path.stat().st_size} bytes", flush=True)
        return {"file": name, "bytes": path.stat().st_size, "sha256": sha256}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(fetch, files))
    manifest = {"task": task, "repo": repo, "revision": revision, "files": records}
    (directory / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=MODELS, default=list(DEFAULT_TASKS))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    for task in args.tasks:
        fetch_model(args.directory, task, args.workers)


if __name__ == "__main__":
    main()
