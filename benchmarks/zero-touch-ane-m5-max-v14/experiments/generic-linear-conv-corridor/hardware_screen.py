"""Small prospective CPU/ANE hardware disproof screen; no speed claim."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
BASE = REPO / 'build/zero-touch-ane/registered-v14-default'
SOURCE = ROOT / 'source'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def load(path, name):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fingerprints(paths):
    return {str(p): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(set(paths))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    out, cache = args.out.resolve(), args.cache.resolve()
    require(not out.exists(), 'fresh output required; failures must be retained')
    validation_path = ROOT / 'validation-attempt1/summary.json'
    validation = read(validation_path)
    require(validation['all_pass'] and validation['source_unchanged'], 'candidate validation required')
    registry_path = ROOT / 'validation-attempt1/registration.json'
    registry = read(registry_path)
    require(validation['source_sha256'] == registry['source_sha256'], 'source binding differs')
    binary = Path(validation['binaries']['heldout_bench']['path'])
    require(sha(binary) == validation['binaries']['heldout_bench']['sha256'], 'candidate binary changed')
    plan = read(BASE / 'plan.json')
    require(sha(BASE / 'plan.json') == read(BASE / 'plan-integrity.json')['plan_sha256'], 'base plan changed')
    for name, expected in plan['source_files_sha256'].items():
        require(sha(BASE / 'source' / name) == expected, 'frozen source changed: ' + name)
    models = Path(plan['assets']['minilm']['directory'])
    case = next(c for c in plan['cases']['minilm'] if c['case'] == 'b1-s32')
    helper = BASE / 'source/scripts/trace_models.py'
    core_path = BASE / 'source/scripts/collect_default_ane_evidence.py'
    raw_path = BASE / 'source/scripts/trace_indra.py'
    wrapper = SOURCE / 'scripts/trace_default_ane.py'
    window_path = REPO / 'build/zero-touch-ane/heldout-v14/hardware-v3-proposed/scripts/workload_window.py'
    for p in [helper, core_path, raw_path]:
        require(sha(p) == plan['source_files_sha256']['scripts/' + p.name], 'frozen helper changed')
    for name, expected in registry['source_files_sha256'].items():
        require(sha(SOURCE / name) == expected, 'candidate source changed: ' + name)
    core = load(core_path, 'linear_hardware_core')
    raw = load(raw_path, 'linear_hardware_raw')
    window = load(window_path, 'linear_hardware_window')
    runner_path = BASE / 'source/scripts/benchmark_zero_touch.py'
    runner = load(runner_path, 'linear_hardware_runner')
    require(sha(runner_path) == plan['source_files_sha256']['scripts/benchmark_zero_touch.py'], 'frozen tensor helper changed')
    paths = [Path(__file__).resolve(), validation_path, registry_path, binary, BASE / 'plan.json', helper,
             core_path, raw_path, wrapper, window_path, runner_path, Path(sys.executable).resolve(), Path(case['tensor_bundle'])]
    paths += [SOURCE / name for name in registry['source_files_sha256']]
    paths += [BASE / 'source' / name for name in plan['source_files_sha256']]
    paths += [BASE / 'plan-integrity.json']
    paths += [p for p in models.rglob('*') if p.is_file()]
    before = fingerprints(paths)
    for item in plan['assets']['minilm']['manifest']['files']:
        require(sha(models / item['file']) == item['sha256'], 'original model asset changed')
    env = dict(os.environ, ONNX_ANE_CACHE_DIR=str(cache))
    with (BASE / '.runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(parents=True)
        write(out / 'registration.json', {
            'utc': datetime.now(timezone.utc).isoformat(), 'bindings': before,
            'source_sha256': validation['source_sha256'], 'case': case, 'iterations': 2000,
            'warmups': 2, 'capture_seconds': 8, 'release_delay_seconds': 3,
            'cache': str(cache), 'devices': ['cpu', 'ane'], 'cpu_threads': 4,
            'native_ane_thread_flag': 'omitted; resolved default must be 4',
            'quality': 'separate frozen task checker; retain complete initial/changed outputs',
            'gates': 'CPU all-window NE zero; ANE all-window and fixed gated-window positive',
            'limits': ['System-wide intervals are not PID attribution.', 'Instrumented samples are not speed evidence.',
                       'Screen only; exact compute-plan/provider joins and full suite are separate requirements.']})
        rows = {}
        for device in ['cpu', 'ane']:
            require(fingerprints(paths) == before, 'binding changed before capture')
            directory = out / device
            directory.mkdir()
            commands = []
            row = {'status': 'FAILED', 'error': None, 'commands': commands}
            command = [sys.executable, str(wrapper), '--frozen-helper', str(helper),
                       '--frozen-helper-sha256', sha(helper)]
            if device == 'ane':
                command += ['--native-default-ane']
            command += ['--task', 'minilm', '--device', device, '--cpu-threads', '4',
                        '--model-dir', str(models), '--binary', str(binary), '--batch', '1',
                        '--sequence-length', '32', '--warmups', '2', '--iterations', '2000',
                        '--capture-seconds', '8', '--release-delay-seconds', '3', '--out', str(directory / 'capture')]
            try:
                core.run_owned(command, directory, 'capture-controller', env, REPO, 1200, commands)
                capture = directory / 'capture'
                summary = read(capture / 'hardware-summary.json')
                native = read(capture / 'engine.json')
                require(summary['status'] == 'CAPTURED' and summary['provenance_unchanged'], 'capture failed or bindings changed')
                require(native['device'] == device and native['cpu_threads'] == 4 and native['profiler_handshake'], 'native identity/handshake differs')
                require(native['batch'] == 1 and native['sequence_length'] == 32, 'native shape differs')
                require(len(native['samples_ms']) == 2000 and len(native['warmup_ms']) == 2, 'native work differs')
                require(('--cpu-threads' in summary['command']) == (device == 'cpu'), 'worker flag differs')
                require(runner.tensor_binding(case['tensor_bundle'], native['prepared_inputs']), 'prepared inputs differ from frozen bundle')
                row['prepared_inputs'] = native['prepared_inputs']
                row['execution_info'] = native['execution_info']
                info = row['execution_info']
                require(info['requested_device'] == device and info['resolved_device'] == device, 'requested/resolved Graph device differs')
                require(info['attempted_calls'] == 2002, 'Graph receipt call count differs')
                guard = info['finite_guard']
                for key in ['cpu_routed_calls', 'nonfinite_retries', 'finite_recoveries', 'nonfinite_cpu_retry_results']:
                    require(type(guard[key]) is int and 0 <= guard[key] <= 2002, 'invalid Graph routing count')
                require(guard['last_device'] == device, 'Graph final execution path differs')
                # This disproof screen needs an unambiguous candidate path.
                # Full-goal fallback is assessed separately, never prohibited.
                if device == 'ane':
                    require(guard['cpu_routed_calls'] == guard['nonfinite_retries'] == 0, 'whole-graph CPU routing makes this screen unqualified')
                actual = {schema: raw.summarize(capture / (schema + '.xml')) for schema in summary['schemas']}
                require(actual == summary['schemas'], 'raw hardware intervals differ')
                row['all_window'] = core.choose_hardware_table({'schemas': actual})
                row['gated_window'] = window.workload_window(directory)
                names = ['start', 'engine.json', 'toc.xml', 'hardware-summary.json'] + [s + '.xml' for s in sorted(actual)]
                row['raw_clock_seal'] = {name: {'sha256': sha(capture / name), 'mtime_ns': (capture / name).stat().st_mtime_ns} for name in names}
                row['tensor_bundle_sha256'] = sha(Path(case['tensor_bundle']))
                row['status'] = 'CAPTURED'
            except Exception as error:
                row['error'] = str(error)
                row['traceback'] = traceback.format_exc()
            row['bindings_unchanged'] = fingerprints(paths) == before
            write(directory / 'result.json', row)
            rows[device] = row
            require(row['bindings_unchanged'], 'bindings changed during hardware screen')
        for device, row in rows.items():
            if row['status'] != 'CAPTURED':
                row['final_raw_seal_valid'] = False
                continue
            capture = out / device / 'capture'
            row['final_raw_seal_valid'] = all(
                sha(capture / name) == item['sha256'] and (capture / name).stat().st_mtime_ns == item['mtime_ns']
                for name, item in row['raw_clock_seal'].items())
            recorded = read(capture / 'hardware-summary.json')
            actual = {schema: raw.summarize(capture / (schema + '.xml')) for schema in recorded['schemas']}
            row['final_raw_seal_valid'] = row['final_raw_seal_valid'] and actual == recorded['schemas'] and window.workload_window(out / device) == row['gated_window']
        gates = {
            'both_captured': all(r['status'] == 'CAPTURED' for r in rows.values()),
            'both_raw_seals_valid': all(r['final_raw_seal_valid'] for r in rows.values()),
            'final_bindings_unchanged': fingerprints(paths) == before,
            'cpu_all_window_zero': rows['cpu'].get('all_window', {}).get('prediction_intervals') == 0,
            'ane_all_window_positive': rows['ane'].get('all_window', {}).get('prediction_intervals', 0) > 0,
            'ane_gated_window_positive': rows['ane'].get('gated_window', {}).get('fully_contained_predictions', 0) > 0}
        write(out / 'summary.json', {'gates': gates, 'physical_screen': 'PASS' if all(gates.values()) else 'UNPROVEN',
              'rows': rows, 'full_goal': 'UNPROVEN; screen only', 'speed_claim': 'UNPROVEN'})


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))
    main()
