"""Serialized isolated validation; retain failures without modifying source."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generic-linear-conv"))
import run_pilot as native_owner

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'source'
OUT = ROOT / 'validation-attempt1'
LOCK = ROOT.parents[1] / 'registered-v14-default/.runner.lock'
STATE = ROOT / 'validation-state.json'
child = None


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def inventory():
    paths = [SOURCE / name for name in ('Cargo.toml', 'Cargo.lock', 'docs/ANE.md', 'docs/ane-zero-touch-protocol.md')]
    for folder, suffix in (('src', '.rs'), ('examples', '.rs'), ('tests', '.rs'), ('scripts', '.py')):
        paths.extend((SOURCE / folder).rglob('*' + suffix))
    return {str(path.relative_to(SOURCE)): sha(path) for path in sorted(set(paths)) if path.is_file()}


def write(path, value):
    with Path(path).open('xb') as stream: stream.write(encoded(value))


def status(phase, terminal=False, **extra):
    temp = STATE.with_suffix('.tmp')
    temp.write_bytes(encoded(dict(pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(), phase=phase,
                                 terminal=terminal, **extra)))
    temp.replace(STATE)


def main():
    global child
    OUT.mkdir()
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = inventory()
        source_sha = hashlib.sha256(encoded(before)).hexdigest()
        env = dict(os.environ, CARGO_TARGET_DIR=str(ROOT / 'target'))
        tools = {name: subprocess.check_output(command, cwd=SOURCE, text=True).strip()
                 for name, command in [('cargo', ['cargo', '--version']), ('rustc', ['rustc', '-vV'])]}
        commands = [
            ('coreml-library', ['cargo', 'test', '--features', 'coreml', '--lib', '--', '--nocapture']),
            ('clippy', ['cargo', 'clippy', '--features', 'coreml', '--all-targets', '--', '-D', 'warnings']),
            ('release-benchmarks', ['cargo', 'build', '--release', '--features', 'coreml', '--example', 'graph_bench', '--example', 'heldout_bench', '--example', 'models_bench']),
        ]
        write(OUT / 'registration.json', {'source_sha256': source_sha, 'source_files_sha256': before,
              'source': str(SOURCE), 'target': str(ROOT / 'target'), 'tools': tools, 'commands': commands,
              'driver_sha256': sha(__file__), 'quiet_supervisor_sha256': sha(Path(native_owner.__file__)), 'main_workspace_target_modified': False})
        results = []
        for name, command in commands:
            if inventory() != before: raise RuntimeError('isolated source changed during validation')
            quiet = 0
            while quiet < 3:
                active = [row for row in native_owner.processes() if not row['owned']]
                quiet = 0 if active else quiet + 1
                status('waiting-for-native-quiet', next_stage=name, active=active, source_sha256=source_sha, completed=results)
                time.sleep(5)
            status(name, source_sha256=source_sha, completed=results)
            path = OUT / (name + '.log')
            started = time.monotonic()
            with path.open('x') as log:
                try:
                    child = subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    write(OUT / (name + '-started.json'), {'pid': child.pid, 'command': command})
                    code = child.wait(timeout=3600)
                finally:
                    if child is not None and child.poll() is None:
                        os.killpg(child.pid, signal.SIGTERM)
                        try: child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=30)
                    child = None
            row = {'stage': name, 'returncode': code, 'log': str(path), 'log_sha256': sha(path),
                   'elapsed_seconds': time.monotonic() - started}
            results.append(row); write(OUT / (name + '-result.json'), row)
            if inventory() != before: raise RuntimeError('isolated source changed during validation')
            if code and 'could not compile' in path.read_text(errors='replace'):
                break  # Exact compiler refusal retained; fix before repeating builds.
        binaries = {}
        for name in ('graph_bench', 'heldout_bench', 'models_bench'):
            path = ROOT / 'target/release/examples' / name
            # A copied parent artifact does not qualify as a new candidate build.
            if results[-1]['stage'] == 'release-benchmarks' and results[-1]['returncode'] == 0 and path.is_file():
                binaries[name] = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}
        result = {'source_sha256': source_sha, 'source_unchanged': inventory() == before, 'results': results,
                  'all_requested_stages_complete': len(results) == len(commands),
                  'all_pass': len(results) == len(commands) and all(row['returncode'] == 0 for row in results),
                  'binaries': binaries, 'timing_and_hardware': 'UNPROVEN; no model benchmark or recorder was launched'}
        write(OUT / 'summary.json', result)
        status('finished', terminal=True, result=result)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))
    try: main()
    except BaseException as error:
        status('failed', terminal=True, error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise
