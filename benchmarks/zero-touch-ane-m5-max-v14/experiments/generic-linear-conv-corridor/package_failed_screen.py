"""Publish compact, hash-bound failure evidence; keep full raw timing payloads local."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
DEST = REPO / 'benchmarks/zero-touch-ane-m5-max-v14/experiments/generic-linear-conv-corridor'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=False)
    selected = []
    for pattern in ['*.py', '*.patch', 'source-proposal*.json', 'validated-source*.json', 'formatted-source.json', 'evidence-audit.json', 'validation-checkpoint*.json',
                    '*-launch*.json', 'validation-controller*.log', 'pilot-controller*.json', 'pilot-collect.log',
                    'pilot-report.log', 'hardware-controller*.json', 'hardware-screen.log']:
        selected += list(ROOT.glob(pattern))
    for folder in ['validation-attempt1', 'validation-attempt2', 'validation-full-library', 'placement-b1-s32', 'doctor-evidence']:
        selected += [p for p in (ROOT / folder).rglob('*') if p.is_file()]
    selected += [p for p in (ROOT / 'pilot').rglob('*') if p.is_file() and
                 ('cache' not in p.relative_to(ROOT / 'pilot').parts) and p.name != 'native.json.gz']
    hardware = ROOT / 'hardware-b1-s32'
    selected += [p for p in hardware.rglob('*') if p.is_file() and 'hardware.trace' not in p.relative_to(hardware).parts and p.name != 'engine.json']
    entries = []
    for source in sorted(set(selected)):
        destination = DEST / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        entries.append({'path': str(destination.relative_to(DEST)), 'sha256': sha(destination), 'bytes': destination.stat().st_size})
    for source in sorted(hardware.glob('*/capture/engine.json')):
        destination = DEST / (str(source.relative_to(ROOT)) + '.gz')
        destination.write_bytes(gzip.compress(source.read_bytes(), mtime=0))
        entries.append({'path': str(destination.relative_to(DEST)), 'sha256': sha(destination), 'bytes': destination.stat().st_size,
                        'decompressed_sha256': sha(source), 'decompressed_bytes': source.stat().st_size})
    value = {'schema': 'mesh-onnx.failed-linear-conv-corridor-package.v1', 'files': entries,
             'local_raw_timing_payloads': [{'path': str(p), 'sha256': sha(p), 'bytes': p.stat().st_size}
                                            for p in sorted((ROOT / 'pilot').glob('**/native.json.gz')) if 'cache' not in p.parts],
             'omissions': ['Raw timing tensor payloads, compiler caches, executable binaries and binary traces remain local.',
                           'Git checkout does not preserve historical filesystem mtimes. Raw capture seals record original local ns mtimes; archived byte hashes remain verifiable.',
                           'No new runtime implementation is integrated and no full-suite performance claim is made.']}
    (DEST / 'checksums.json').write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'files': len(entries), 'bytes': sum(e['bytes'] for e in entries)}))


if __name__ == '__main__':
    main()
