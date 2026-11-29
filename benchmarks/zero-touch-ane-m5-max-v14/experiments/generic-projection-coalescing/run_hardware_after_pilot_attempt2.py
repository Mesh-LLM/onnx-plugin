"""Detached owner for the fixed hardware screen, after completed timing cells."""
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
import run_pilot as shared

ROOT = Path(__file__).resolve().parent
STATE = ROOT / 'hardware-controller-state-attempt2.json'
child = None


def read(path):
    return json.loads(path.read_text())


def status(phase, terminal=False, **extra):
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(pid=os.getpid(), phase=phase, terminal=terminal,
                                   utc=datetime.now(timezone.utc).isoformat(), **extra), indent=2) + '\n')
    temp.replace(STATE)


def main():
    global child
    pilot = read(ROOT / 'pilot-controller-launch.json')
    while True:
        state_path = ROOT / 'pilot-controller-state.json'
        if not state_path.exists():
            output = subprocess.run(['ps', '-p', str(pilot['pid']), '-o', 'command='], capture_output=True, text=True)
            if output.returncode or pilot['driver'] not in output.stdout:
                raise RuntimeError('pilot handle missing before initial checkpoint; no restart or hardware launch')
            status('waiting-for-pilot-checkpoint', pilot_pid=pilot['pid'])
            time.sleep(2)
            continue
        state = read(state_path)
        if state.get('terminal'):
            if state['phase'] != 'finished' or not all(row['returncode'] == 0 for row in state.get('results', [])):
                raise RuntimeError('pilot collection/report did not complete; original errors retained')
            break
        output = subprocess.run(['ps', '-p', str(pilot['pid']), '-o', 'command='], capture_output=True, text=True)
        if output.returncode or pilot['driver'] not in output.stdout:
            raise RuntimeError('pilot controller handle missing before terminal checkpoint; no restart or hardware launch')
        status('waiting-for-pilot', pilot_pid=pilot['pid'], pilot_phase=state['phase'])
        time.sleep(5)
    quiet = 0
    while quiet < 3:
        active = [row for row in shared.processes() if not row['owned']]
        quiet = 0 if active else quiet + 1
        status('waiting-for-native-quiet', active=active, quiet_observations=quiet)
        time.sleep(5)
    with (ROOT / 'hardware-contention.jsonl').open('x') as observations:
        thread = threading.Thread(target=shared.monitor, args=(observations,), daemon=True)
        thread.start()
        try:
            command = ['python3', str(ROOT / 'hardware_screen.py'), '--out', str(ROOT / 'hardware-b1-s32'),
                       '--cache', str(ROOT / 'pilot/cache/candidate_ane_default4/b1-s32')]
            status('capture', command=command)
            with (ROOT / 'hardware-screen.log').open('x') as log:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                code = child.wait(timeout=3600)
                child = None
            status('finished', terminal=True, returncode=code, physical_qualification='inspect immutable hardware summary')
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=30)
            shared.STOP.set()
            thread.join(timeout=10)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))
    try:
        main()
    except BaseException as error:
        status('failed', terminal=True, error=str(error), traceback=traceback.format_exc())
        raise
