"""Detached pilot owner: wait for native work, retain contention observations."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
STATE = ROOT / 'pilot-controller-state.json'
STOP = threading.Event()
child = None


def status(phase, **extra):
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(pid=os.getpid(), phase=phase, utc=datetime.now(timezone.utc).isoformat(), **extra), indent=2) + '\n')
    temp.replace(STATE)


def processes():
    rows = []
    for line in subprocess.check_output(['ps', '-axo', 'pid=,ppid=,comm='], text=True).splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    owned = {os.getpid()}
    while True:
        expanded = owned | {pid for pid, ppid, _ in rows if ppid in owned}
        if expanded == owned:
            break
        owned = expanded
    names = {'cargo', 'rustc', 'xctrace', 'heldout_bench', 'graph_bench', 'models_bench'}
    return [{'pid': pid, 'ppid': ppid, 'executable': name, 'owned': pid in owned}
            for pid, ppid, name in rows if Path(name).name in names or Path(name).name.startswith('mesh_onnx-')]


def monitor(stream):
    while not STOP.is_set():
        stream.write(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'processes': processes()}) + '\n')
        stream.flush()
        STOP.wait(2)


def main():
    global child
    results = []
    with (ROOT / 'pilot-contention.jsonl').open('x') as observations:
        thread = threading.Thread(target=monitor, args=(observations,), daemon=True)
        thread.start()
        try:
            quiet = 0
            while quiet < 3:
                active = [row for row in processes() if not row['owned']]
                quiet = 0 if active else quiet + 1
                status('waiting-for-native-quiet', terminal=False, active=active, quiet_observations=quiet)
                time.sleep(5)
            for stage in ['collect', 'report']:
                status(stage, terminal=False, completed=results)
                command = ['python3', str(ROOT / 'pilot_proposed.py'), stage]
                with (ROOT / ('pilot-' + stage + '.log')).open('x') as log:
                    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                    result = {'stage': stage, 'pid': child.pid, 'command': command, 'returncode': child.wait()}
                    results.append(result)
                    child = None
            status('finished', terminal=True, results=results)
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=30)
            STOP.set()
            thread.join(timeout=10)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))
    try:
        main()
    except BaseException as error:
        status('failed', terminal=True, error=str(error), traceback=traceback.format_exc())
        raise
