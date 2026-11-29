"""Inspect preserved exact MiniLM timing cache; no model inference or speed claim."""
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import hardware_screen as screen
import run_pilot as native_owner

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'registered-v14-default'
OUT = ROOT / 'placement-b1-s32'
CACHE = ROOT / 'pilot/cache/candidate_ane_default4/b1-s32'
TOOL = ROOT.parents[1] / 'coreml-placement-usage-v3'


def main():
    reg = screen.read(ROOT / 'pilot/registration.json')
    for item in reg['bindings']:
        screen.require(screen.sha(item['path']) == item['sha256'], 'pilot source or asset changed')
    screen.require(screen.sha(TOOL) == '856ba44c91cd77e01efb76b762cd8a51ee728334a87c44569841ec7c417a9e5f', 'inspector binary changed')
    receipt = BASE.parent / 'v14-placement-usage-build-binding-v2.json'
    paths = [Path(__file__).resolve(), ROOT / 'hardware_screen.py', TOOL, receipt,
             ROOT / 'run_pilot.py',
             BASE / 'source/scripts/collect_default_ane_evidence.py']
    paths += [Path(item['path']) for item in reg['bindings']]
    paths += [p for p in CACHE.rglob('*') if p.is_file()]
    before = screen.fingerprints(paths)
    core = screen.load(BASE / 'source/scripts/collect_default_ane_evidence.py', 'linear_plan_core')
    quiet = 0
    while quiet < 3:
        active = [row for row in native_owner.processes() if not row['owned']]
        quiet = 0 if active else quiet + 1
        print(json.dumps({'phase': 'waiting-for-native-quiet', 'active': active}), flush=True)
        time.sleep(5)
    with (BASE / '.runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OUT.mkdir()
        screen.write(OUT / 'registration.json', {'bindings': before, 'cache': str(CACHE),
                     'scope': 'compute-plan inspection of preserved timing cache; no model execution or speed proof'})
        commands = []
        try:
            core.run_owned([str(TOOL), str(CACHE)], OUT, 'inspector',
                           dict(os.environ, ONNX_ANE_CACHE_DIR=str(CACHE)), screen.REPO, 600,
                           commands, stdout=OUT / 'placement.json')
            raw = screen.read(OUT / 'placement.json')
            ops = [op for model in raw['models'] for op in model['operations']]
            counts = Counter((op['operation'], op['preferred_device'], tuple(op['supported_devices'])) for op in ops)
            summary = {'models': len(raw['models']), 'operations': len(ops),
                       'by_operation_and_device': [{'operation': key[0], 'preferred': key[1], 'supported': list(key[2]), 'count': value} for key, value in sorted(counts.items())],
                       'known_preferred': dict(Counter(op['preferred_device'] for op in ops)),
                       'bindings_unchanged': screen.fingerprints(paths) == before,
                       'actual_execution': 'UNPROVEN; compute-plan inspection is not physical execution', 'commands': commands}
            screen.write(OUT / 'summary.json', summary)
        finally:
            screen.write(OUT / 'bindings-after.json', {'bindings_unchanged': screen.fingerprints(paths) == before})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))
    main()
