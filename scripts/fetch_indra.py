#!/usr/bin/env python3
"""Download only the pinned non-math OCR bundle and verify HF LFS hashes."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

REPO = "datalab-to/indra-ocr"
REVISION = "bd02167fdf2005a19962cc15188f8496a2c87d3b"
FILES = {"meta.json", "det.onnx", "rec.onnx", "script.onnx", "order.onnx",
         "orient.onnx", "rec_cjk.onnx", "rec_rtl.onnx", "rec_world.onnx"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true", timeout=60) as response:
        metadata = json.load(response)
    entries = [entry for entry in metadata["siblings"] if entry["rfilename"] in FILES]
    if {entry["rfilename"] for entry in entries} != FILES:
        raise RuntimeError("pinned repository is missing required assets")

    def fetch(entry):
        name = entry["rfilename"]
        path = args.directory / name
        if not path.exists():
            temporary = path.with_suffix(".download")
            with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=120) as response:
                temporary.write_bytes(response.read())
            temporary.rename(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != entry["size"] or ("lfs" in entry and digest != entry["lfs"]["sha256"]):
            raise RuntimeError(f"asset verification failed: {path}")
        return {"file": name, "bytes": path.stat().st_size, "sha256": digest}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, entries))
    manifest = {"repo": REPO, "revision": REVISION, "files": records}
    (args.directory / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified {len(records)} files in {args.directory}")


if __name__ == "__main__":
    main()
