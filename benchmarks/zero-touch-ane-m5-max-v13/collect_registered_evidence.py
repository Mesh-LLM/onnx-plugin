#!/usr/bin/env python3
"""Collect exact registered CPU/ANE evidence without running a speed experiment.

  python3 build/zero-touch-ane/collect_registered_evidence.py \\
    --run build/zero-touch-ane/registered-v13b --out build/zero-touch-ane/evidence-v13b \\
    --placement-tool PATH/TO/coreml-placement --candidate-track default --stage diagnostics
  # After timing has released RUN/.runner.lock:
  # repeat with --resume --stage hardware, then --resume --stage summary.

All stages take the timing runner's nonblocking lock. Completed checkpoints are
hashed and verified; failed/partial stages are retained and never retried. Use a
fresh --out for an intentional new attempt. Diagnostic and hardware timings are
excluded from speed claims. A CORROBORATED row describes combined evidence only,
not per-kernel execution placement, speed, quality, or completion of the goal.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time

sys.dont_write_bytecode = True
MODELS = ('indra', 'clip', 'whisper', 'depth', 'mobilenet', 'minilm')
DEVICES = ('cpu', 'ane')
PROVIDERS = {'CPUExecutionProvider', 'CoreMLExecutionProvider'}
LIMITS = [
    'Neural Engine intervals are system-wide; the benchmark PID is recorded but intervals are not attributed to it.',
    'Recorder process launch does not establish instrument readiness. Overlap is nominal and is not a guarantee of capture coverage.',
    'Compute-plan preferred devices for executed partitions are not per-kernel actual-device or utilization proof.',
    'ORT provider-bearing events are profile events, not complete runtime routing counters. Four task timers do not expose Graph::execution_info.',
    'Each ONNX numerical fallback warning reports an initial nonfinite retry, not every subsequent CPU-routed call; complete routing counts cannot be inferred.',
    'Disclosed CPU fallback can coexist with corroborated ANE activity in other pipeline components. Initial retry warnings are routing metadata and do not impose a zero-retry acceptance requirement.',
    'Diagnostic/hardware-instrumented samples never establish speed or throughput. Task quality and the overall goal remain independently unqualified.',
    'The caller-supplied placement binary and Swift source are hashed; a matching compilation provenance is not independently established here.',
    'Before/after hashes establish snapshot equality, not absence of transient changes. Background applications are not stopped.',
    'Timing checkpoints did not hash prepared-cache contents. Evidence reuses and preserves the comparison cache path, but prior byte equality since timing is not independently established.',
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def value_sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encoded(value))


def fingerprint(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def inventory(directory, excluded=()):
    return {str(path.relative_to(directory)): {'bytes': path.stat().st_size, 'sha256': sha(path)}
            for path in sorted(directory.rglob('*'))
            if path.is_file() and str(path.relative_to(directory)) not in excluded}


def safe_error(error):
    return f'{type(error).__name__}: {error}'


@contextmanager
def locked(run):
    with (run / '.runner.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'timing/evidence runner currently owns {run}/.runner.lock; no work was launched') from error
        yield


def load_module(path, name):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stop_group(process, grace=3):
    process.poll()  # macOS can reject signals to a zombie-only process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(.05)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=30)


def run_owned(command, directory, name, env, cwd, timeout, commands, stdout=None, grace=3):
    entry = {'command': command, 'command_shell': shlex.join(command), 'cwd': str(cwd),
             'timeout_seconds': timeout, 'environment': {'ONNX_ANE_CACHE_DIR': env['ONNX_ANE_CACHE_DIR']}}
    commands.append(entry)
    process = None
    with (directory / (name + '.log')).open('x') as log:
        output = stdout.open('x') if stdout is not None else log
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=output,
                                       stderr=log, start_new_session=True)
            entry['pid'] = entry['owned_process_group'] = process.pid
            write_new(directory / (name + '-started.json'), entry)
            entry['returncode'] = process.wait(timeout=timeout)
            require(process.returncode == 0, f'command exited {process.returncode}: {shlex.join(command)}; see {directory / (name + ".log")}')
        finally:
            if process is not None:
                stop_group(process, grace)
                entry['returncode'] = process.returncode
            if stdout is not None:
                output.close()


class Collection:
    def __init__(self, args):
        self.args = args
        self.track = args.candidate_track
        self.proof_sha = self.proof_summary_sha = None
        self.proof_records, self.proof_artifacts, self.proof_support_files = {}, {}, []
        self.run, self.out = args.run.resolve(), args.out.resolve()
        self.plan_path = self.run / 'plan.json'
        self.plan_sha = sha(self.plan_path)
        require(self.plan_sha == read(self.run / 'plan-integrity.json')['plan_sha256'], 'registered plan changed')
        self.plan = read(self.plan_path)
        self.repo = Path(self.plan['repository']).resolve()
        require(not self.out.is_relative_to(self.run / 'source'), '--out must be outside frozen source')
        require(not self.out.is_relative_to(self.run / 'cache'), '--out must be outside timing cache')
        self.helper_paths = {name: self.run / 'source/scripts' / name for name in
                             ('benchmark_zero_touch.py', 'collect_models_evidence.py', 'trace_models.py', 'trace_indra.py')}
        for name, path in self.helper_paths.items():
            require(sha(path) == self.plan['source_files_sha256']['scripts/' + name], f'frozen helper changed: {path}')
        self.bench = load_module(self.helper_paths['benchmark_zero_touch.py'], 'registered_evidence_benchmark')
        self.bench.REPO = self.repo  # Its guard must inspect the live workspace, not only its frozen import directory.
        require(self.bench.load_plan(self.run) == self.plan, 'plan differs from frozen runner validation')
        require(sum(map(len, self.plan['cases'].values())) == 22, 'expected exactly six models and 22 registered cases')
        self.old = load_module(self.helper_paths['collect_models_evidence.py'], 'registered_evidence_providers')
        self.selection_path = self.run / 'thread-selection.json'
        require(self.selection_path.is_file(), 'thread-selection.json is not available; registered tuning must finish before collecting evidence')
        self.selection_sha = sha(self.selection_path)
        require(self.selection_sha == read(self.run / 'thread-selection-integrity.json')['sha256'], 'thread selection changed')
        self.selection = read(self.selection_path)
        require(self.selection['plan_sha256'] == self.plan_sha, 'thread selection belongs to another plan')
        for task in MODELS:
            for device in DEVICES:
                row = self.selection['models'][task][device]
                require(type(row['cpu_threads']) is int and row['cpu_threads'] in self.plan['thread_search'], f'invalid selected threads: {task}/{device}')
        if self.track == 'default':
            self.load_default_proof()
        self.tools = {'coordinator': fingerprint(Path(__file__)), 'placement_binary': fingerprint(args.placement_tool),
                      'placement_swift_source': fingerprint(self.repo / 'scripts/coreml_placement.swift'),
                      'python': fingerprint(sys.executable)}
        xcrun = shutil.which('xcrun')
        require(xcrun is not None, 'xcrun executable not found')
        self.tools['xcrun'] = fingerprint(xcrun)
        self.tools['frozen_helpers'] = {name: fingerprint(path) for name, path in self.helper_paths.items()}
        self.registration = {'schema': 'mesh-onnx.registered-evidence.v1', 'run': str(self.run),
                             'plan_sha256': self.plan_sha, 'source_sha256': self.plan['source_sha256'],
                             'thread_selection_sha256': self.selection_sha, 'tools': self.tools,
                             'candidate_track': self.track, 'proof_registration_sha256': self.proof_sha,
                             'proof_summary_sha256': self.proof_summary_sha,
                             'proof_records_sha256': value_sha(self.proof_records) if self.proof_records else None,
                             'selected_threads': {task: {device: self.threads(task, device) for device in DEVICES} for task in MODELS},
                             'capture_seconds': args.capture_seconds, 'release_delay_seconds': args.release_delay_seconds,
                             'minimum_workload_seconds': args.minimum_workload_seconds,
                             'timeout_seconds': args.timeout, 'hardware_timeout_seconds': args.hardware_timeout,
                             'limits': LIMITS}

    def threads(self, task, device):
        return 4 if self.track == 'default' and device == 'ane' else self.selection['models'][task][device]['cpu_threads']

    def selection_valid(self, task, device):
        return True if self.track == 'default' and device == 'ane' else self.selection['models'][task][device]['selection_valid']

    def cache(self, task, case):
        stage = 'default-proof' if self.track == 'default' else 'comparison'
        return self.run / 'cache' / stage / task / case['case']

    def load_default_proof(self):
        path = self.run / 'default-proof-registration.json'
        require(path.is_file(), 'default candidate track requires completed default-proof registration and records')
        self.proof_sha = sha(path)
        integrity = self.run / 'default-proof-registration-integrity.json'
        require(read(integrity)['sha256'] == self.proof_sha, 'default proof registration changed')
        self.default_proof = read(path)
        expected = {'schema': 'mesh-onnx.default-proof-plan.v1', 'plan_sha256': self.plan_sha,
                    'thread_selection_sha256': self.selection_sha, 'source_sha256': self.plan['source_sha256'],
                    'default_cpu_threads': 4, 'rounds': 6, 'warmups': 2, 'iterations': 5,
                    'cases': self.plan['cases'], 'round_order': self.plan['round_order'], 'models': list(MODELS),
                    'candidate_mode': 'native default ANE; --cpu-threads omitted, resolved cpu_threads must equal 4',
                    'cpu_workers': {task: self.threads(task, 'cpu') for task in MODELS},
                    'inputs': self.plan['input_files'], 'assets': self.plan['asset_files'],
                    'binaries': {name: fingerprint(self.run / item['artifact']) for name, item in self.plan['binaries'].items()}}
        for key, value in expected.items():
            require(self.default_proof.get(key) == value, 'default proof registration differs: ' + key)
        expected_sources = {str(self.run / 'source' / name): digest for name, digest in self.plan['source_files_sha256'].items()}
        require({item['path']: item['sha256'] for item in self.default_proof['source_files']} == expected_sources, 'default proof source snapshot binding differs')
        require(self.bench.verify_file(self.default_proof['collector']), 'default proof collector changed')
        summary_path = self.run / 'default-proof-summary.json'
        summary_integrity = self.run / 'default-proof-summary-integrity.json'
        summary_markdown = self.run / 'default-proof-summary.md'
        require(sha(summary_path) == read(summary_integrity)['sha256'] and sha(summary_markdown) == read(summary_integrity)['markdown_sha256'], 'default proof summary changed')
        proof_summary = read(summary_path)
        for key, value in {'schema': 'mesh-onnx.default-proof-summary.v1', 'registration_sha256': self.proof_sha,
                           'plan_sha256': self.plan_sha, 'source_sha256': self.plan['source_sha256'],
                           'thread_selection_sha256': self.selection_sha, 'default_cpu_threads': 4,
                           'all_six_models_complete': True, 'comparison_protocol_integrity': True,
                           'completed': True, 'stage_complete': True, 'error': None}.items():
            require(proof_summary.get(key) == value, 'default proof summary incomplete or mismatched: ' + key)
        for key in ('bindings_before', 'bindings_after', 'current_integrity'):
            require(proof_summary.get(key, {}).get('valid') is True, 'default proof integrity failed: ' + key)
        collection_path = self.run / 'default-proof-collection.json'
        collection_integrity = self.run / 'default-proof-collection-integrity.json'
        require(sha(collection_path) == read(collection_integrity)['sha256'], 'default proof completion event changed')
        completion = read(collection_path)
        require(completion.get('schema') == 'mesh-onnx.default-proof-collection.v1' and completion.get('registration_sha256') == self.proof_sha, 'default proof completion belongs to another registration')
        for key in ('completed', 'stage_complete', 'error', 'bindings_before', 'bindings_after'):
            require(completion.get(key) == proof_summary.get(key), 'default proof completion/summary differs: ' + key)
        self.proof_summary_sha = sha(summary_path)
        self.proof_support_files = [fingerprint(item) for item in (path, integrity, summary_path, summary_integrity, summary_markdown, collection_path, collection_integrity)]
        self.proof_support_files.append(self.default_proof['collector'])
        verified_manifest = {}
        for task in MODELS:
            for case in self.plan['cases'][task]:
                for device in DEVICES:
                    key = task + '/' + case['case'] + '/' + device
                    records, artifacts = [], []
                    for index in range(1, 7):
                        directory = self.run / 'default-proof' / task / case['case'] / f'r{index}-{device}'
                        wanted = {'stage': 'default-proof', 'task': task, 'case': case['case'], 'device': device,
                                  'cpu_threads': self.threads(task, device), 'warmups': 2, 'iterations': 5,
                                  'thread_mode': 'native_default' if device == 'ane' else 'registered'}
                        record = self.bench.verify_record(directory, wanted, self.plan_sha)
                        require(self.bench.usable(record), 'default proof cell is incomplete or invalid: ' + str(directory))
                        command = self.bench.native_command(self.plan, self.run, task, case, device, self.threads(task, device),
                                                            2, 5, directory / 'native.json', default=device == 'ane')
                        require(record['command'] == command, 'default proof native command differs: ' + str(directory))
                        require(record['cache_directory'] == str(self.cache(task, case)), 'default proof cache differs: ' + str(directory))
                        native = self.bench.read(directory / 'native.json.gz')
                        self.validate_native(native, task, case, device, 2, 5, False)
                        verified_manifest[str(directory.relative_to(self.run))] = {
                            'record_sha256': sha(directory / 'record.json'),
                            'record_integrity_sha256': sha(directory / 'record-integrity.json'),
                            'native_sha256': sha(directory / 'native.json.gz')}
                        records.append({'record': fingerprint(directory / 'record.json'), 'native': fingerprint(directory / 'native.json.gz')})
                        artifacts.extend([fingerprint(directory / 'record.json'), fingerprint(directory / 'record-integrity.json'), fingerprint(directory / 'native.json.gz')])
                        for item in record['files'].values():
                            artifact = (directory / item['name']).resolve()
                            require(artifact.is_relative_to(directory), 'default proof artifact escapes its cell')
                            artifacts.append(dict(item, path=str(artifact)))
                    self.proof_records[key] = records
                    self.proof_artifacts[key] = artifacts
        require(proof_summary.get('record_manifest') == verified_manifest, 'default proof summary record manifest differs')

    def binding(self, task, case, device):
        binary = 'heldout_bench' if task in self.bench.HELDOUT else 'models_bench'
        inputs = {item['path']: item for item in self.plan['input_files']}
        used = [inputs[case[key]] for key in ('image', 'audio', 'tensor_bundle') if key in case]
        # models_bench also decodes the default image for Whisper.
        if task == 'whisper':
            used.append(inputs[str(self.repo / 'tests/fixtures/scan.png')])
        assets = [item for item in self.plan['asset_files'] if Path(item['path']).is_relative_to(Path(self.plan['assets'][task]['directory']))]
        return {'plan_sha256': self.plan_sha, 'thread_selection_sha256': self.selection_sha,
                'source_sha256': self.plan['source_sha256'], 'task': task, 'case': case, 'device': device,
                'candidate_track': self.track, 'proof_registration_sha256': self.proof_sha,
                'proof_records': self.proof_records.get(task + '/' + case['case'] + '/' + device, []),
                'cpu_threads': self.threads(task, device), 'selection_valid': self.selection_valid(task, device),
                'binary': dict(self.plan['binaries'][binary], path=str((self.run / self.plan['binaries'][binary]['artifact']).resolve())),
                'model_directory': self.plan['assets'][task]['directory'], 'assets': assets, 'inputs': used,
                'cache_directory': str(self.cache(task, case).resolve())}

    def guard(self, task=None, case=None, full=False):
        state = self.bench.guard(self.plan, self.run, full=full, live_sources=True)
        if not self.bench.verify_file({'path': str(self.plan_path), 'sha256': self.plan_sha}) or not self.bench.verify_file({'path': str(self.selection_path), 'sha256': self.selection_sha}):
            state['failures'].append('plan/thread selection changed')
        for item in self.proof_support_files:
            if not self.bench.verify_file(item):
                state['failures'].append('default proof registration/summary changed: ' + item['path'])
        if self.track == 'default':
            keys = self.proof_artifacts if full else [task + '/' + case['case'] + '/' + device for device in DEVICES] if task is not None else []
            for key in keys:
                for item in self.proof_artifacts[key]:
                    if not self.bench.verify_file(item):
                        state['failures'].append('default proof timing artifact changed: ' + item['path'])
        for key, item in self.tools.items():
            records = item.values() if key == 'frozen_helpers' else (item,)
            for record in records:
                if not self.bench.verify_file(record):
                    state['failures'].append('coordinator/helper/tool changed: ' + record['path'])
        if task is not None:
            binding = self.binding(task, case, 'cpu')
            for item in binding['inputs'] + binding['assets']:
                if not self.bench.verify_file(item):
                    state['failures'].append('registered case input/asset changed: ' + item['path'])
            root = Path(binding['model_directory'])
            expected = {item['path'] for item in binding['assets']}
            actual = {str(path.resolve()) for path in root.rglob('*') if path.is_file()}
            if actual != expected:
                state['failures'].append('model asset file inventory changed: ' + task)
            cache = self.cache(task, case)
            if not cache.is_dir():
                state['failures'].append('timed comparison cache is missing: ' + str(cache))
                state['cache_files'] = None
            else:
                try:
                    state['cache_files'] = inventory(cache)
                except OSError as error:
                    state['cache_files'] = None
                    state['failures'].append('timed comparison cache unreadable: ' + safe_error(error))
        state['valid'] = not state['failures']
        return state

    def initialize(self):
        before = self.guard(full=True)
        require(before['valid'], 'registration invalid before collection: ' + '; '.join(before['failures']))
        if self.out.exists():
            require(self.args.resume or self.args.stage == 'summary', 'existing --out requires --resume')
            require(read(self.out / 'collection-plan.json') == self.registration, 'existing collection registration/tools/settings differ; use a fresh --out')
            require(sha(self.out / 'coordinator.py') == self.tools['coordinator']['sha256'], 'copied coordinator changed')
        else:
            self.out.mkdir(parents=True)
            write_new(self.out / 'collection-plan.json', self.registration)
            shutil.copyfile(Path(__file__), self.out / 'coordinator.py')
            write_new(self.out / 'integrity-before.json', before)

    def checkpoint(self, directory, wanted):
        require((directory / 'checkpoint.json').is_file() and (directory / 'checkpoint-integrity.json').is_file(),
                f'partial evidence retained without completion hash: {directory}; use a fresh --out, no automatic retry')
        require(sha(directory / 'checkpoint.json') == read(directory / 'checkpoint-integrity.json')['sha256'], 'checkpoint changed: ' + str(directory))
        record = read(directory / 'checkpoint.json')
        require(record['requested'] == wanted and record['registration_sha256'] == value_sha(self.registration), 'checkpoint bindings differ: ' + str(directory))
        require(inventory(directory, ('checkpoint.json', 'checkpoint-integrity.json')) == record['files'], 'checkpoint artifact inventory/hash changed: ' + str(directory))
        return record

    def stage(self, kind, task, case, device, action, dependencies=None):
        directory = self.out / kind / task / case['case'] / device
        wanted = {'kind': kind, 'binding': self.binding(task, case, device), 'dependencies': dependencies or {}}
        if directory.exists():
            require(self.args.resume or self.args.stage == 'summary', f'existing stage requires --resume: {directory}')
            return self.checkpoint(directory, wanted)
        directory.mkdir(parents=True)
        record = {'schema': 'mesh-onnx.evidence-checkpoint.v1', 'requested': wanted,
                  'registration_sha256': value_sha(self.registration), 'status': 'FAILED',
                  'instrumented_timings_excluded_from_speed': True, 'commands': [], 'integrity': {}}
        interrupted = None
        try:
            record['integrity']['before'] = self.guard(task, case)
            require(record['integrity']['before']['valid'], 'invalid registration before stage: ' + '; '.join(record['integrity']['before']['failures']))
            record['details'] = action(directory, record['commands'])
            record['status'] = 'COMPLETE'
        except BaseException as error:
            record['error'] = safe_error(error)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                interrupted = error
        finally:
            try:
                after = record['integrity']['after'] = self.guard(task, case)
                before = record['integrity'].get('before', {})
                if before.get('cache_files') != after.get('cache_files'):
                    after['valid'] = False
                    after['failures'].append('timed comparison cache changed during evidence stage')
                if not after['valid']:
                    record['status'] = 'FAILED'
                    record['integrity_error'] = '; '.join(after['failures'])
            except Exception as error:
                record['status'] = 'FAILED'
                record['integrity_error'] = safe_error(error)
            record['files'] = inventory(directory, ('checkpoint.json', 'checkpoint-integrity.json'))
            write_new(directory / 'checkpoint.json', record)
            write_new(directory / 'checkpoint-integrity.json', {'sha256': sha(directory / 'checkpoint.json')})
        if interrupted is not None:
            raise interrupted
        return record

    def validate_native(self, native, task, case, device, warmups, iterations, diagnostic):
        # Reuse all input/tensor/shape/timing bindings without filtering quality.
        copy = dict(native, diagnostic=False)
        errors = self.bench.validate_native(copy, task, case, device, self.threads(task, device), warmups, iterations)
        if native.get('diagnostic') is not diagnostic:
            errors.append('native diagnostic flag differs')
        for key in ('image', 'audio'):
            if key in case:
                actual = native.get('inputs', {}).get(key, native.get(key))
                if actual is None or (self.repo / actual).resolve() != Path(case[key]).resolve():
                    errors.append('native input differs: ' + key)
        if task not in self.bench.HELDOUT and Path(native.get('inputs', {}).get('model_dir', '')).resolve() != Path(self.plan['assets'][task]['directory']).resolve():
            errors.append('native model directory differs')
        require(not errors, 'native binding invalid: ' + '; '.join(errors))

    def diagnostic(self, task, case, device):
        def action(directory, commands):
            output = directory / 'native.json'
            command = self.bench.native_command(self.plan, self.run, task, case, device, self.threads(task, device), 1, 1, output, default=self.track == 'default' and device == 'ane')
            command += ['--diagnostics', str(directory / 'ort')]
            env = dict(os.environ, ONNX_ANE_CACHE_DIR=str(self.cache(task, case)))
            run_owned(command, directory, 'native', env, self.repo, self.args.timeout, commands)
            native = read(output)
            self.validate_native(native, task, case, device, 1, 1, True)
            counts, executed, traces = self.old.providers(directory / 'ort')
            require(bool(traces) and bool(counts), 'diagnostic contains no provider-bearing ORT traces')
            return {'provider_events': dict(counts), 'executed_coreml_partitions': sorted(executed), 'traces': traces,
                    'numerical_fallback_warning_count': warning_count(directory / 'native.log'),
                    'runtime_counters_exposed': isinstance(native.get('execution_info'), dict),
                    'finite_outputs': native.get('finite_outputs'), 'task_structure_valid': native.get('task_structure_valid'),
                    'quality': 'UNPROVEN; quality flags never suppress evidence collection or independent native timings'}
        return self.stage('diagnostics', task, case, device, action)

    def read_stage(self, kind, task, case, device, dependencies=None):
        directory = self.out / kind / task / case['case'] / device
        return self.checkpoint(directory, {'kind': kind, 'binding': self.binding(task, case, device), 'dependencies': dependencies or {}})

    def placement(self, task, case):
        cpu = self.read_stage('diagnostics', task, case, 'cpu')
        ane = self.read_stage('diagnostics', task, case, 'ane')
        require(cpu['status'] == ane['status'] == 'COMPLETE', 'placement requires complete CPU and ANE diagnostics; failed stages are retained')
        dependencies = {device: sha(self.out / 'diagnostics' / task / case['case'] / device / 'checkpoint.json') for device in DEVICES}
        def action(directory, commands):
            root = self.out / 'diagnostics' / task / case['case']
            counts, executed, traces = self.old.providers(root / 'ane/ort')
            cpu_counts, _, cpu_traces = self.old.providers(root / 'cpu/ort')
            plans = directory / 'placement.json'
            if counts.get('CoreMLExecutionProvider', 0):
                env = dict(os.environ, ONNX_ANE_CACHE_DIR=str(self.cache(task, case)))
                run_owned([str(self.args.placement_tool.resolve()), str(root / 'ane/ort/models')], directory, 'placement', env,
                          self.repo, self.args.timeout, commands, stdout=plans)
            else:
                write_new(plans, {'compute_units': 'CPUAndNeuralEngine', 'models': []})
            proof = join_placement(self.old, root / 'ane/ort', read(plans), cpu_counts)
            proof.update(traces=traces, cpu_traces=cpu_traces,
                         numerical_fallback_warning_counts={device: warning_count(root / device / 'native.log') for device in DEVICES},
                         runtime_counters_exposed={device: (cpu if device == 'cpu' else ane)['details']['runtime_counters_exposed'] for device in DEVICES})
            write_new(directory / 'placement-summary.json', proof)
            return proof
        return self.stage('placement', task, case, 'ane', action, dependencies)

    def timing_basis(self, task, case, device):
        samples, records = [], []
        if self.track == 'default':
            for entry in self.proof_records[task + '/' + case['case'] + '/' + device]:
                record = read(entry['record']['path'])
                samples.extend(record['native']['samples_ms'])
                records.append(entry['record'])
            return self.capture_sizing(samples, records)
        for stage, labels, warmups, iterations in (
            ('comparison', [f'r{i}-{device}' for i in range(1, self.plan['rounds'] + 1)], self.plan['warmups'], self.plan['iterations']),
            ('tuning', [f'{device}-t{self.threads(task, device)}'], self.plan['tune_warmups'], self.plan['tune_iterations'])):
            for label in labels:
                directory = self.run / stage / task / case['case'] / label
                if not (directory / 'record.json').is_file():
                    continue
                wanted = {'stage': stage, 'task': task, 'case': case['case'], 'device': device,
                          'cpu_threads': self.threads(task, device), 'warmups': warmups, 'iterations': iterations, 'thread_mode': 'registered'}
                row = self.bench.verify_record(directory, wanted, self.plan_sha)
                if self.bench.usable(row):
                    values = row['native']['samples_ms']
                    samples.extend(values)
                    records.append({'path': str(directory / 'record.json'), 'sha256': sha(directory / 'record.json')})
            if samples:
                break
        return self.capture_sizing(samples, records)

    def capture_sizing(self, samples, records):
        require(samples and all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in samples),
                'NOT RUN: no valid uninstrumented selected-thread comparison/tuning latency for capture sizing')
        target = max(self.args.minimum_workload_seconds, self.args.capture_seconds - self.args.release_delay_seconds + 1)
        return {'records': records, 'candidate_track': self.track, 'proof_registration_sha256': self.proof_sha,
                'fastest_ms': min(samples), 'median_ms': statistics.median(samples),
                'target_workload_seconds': target, 'iterations': max(1, math.ceil(target * 1000 / min(samples))),
                'quality_filters_timing': False, 'limit': 'Iteration sizing uses the fastest observed native sample; instrumented duration and capture readiness remain observational.'}

    def hardware(self, task, case, device):
        def action(directory, commands):
            sizing = self.timing_basis(task, case, device)
            binding = self.binding(task, case, device)
            command = [sys.executable, str(self.helper_paths['trace_models.py']), '--task', task, '--device', device,
                       '--cpu-threads', str(self.threads(task, device)), '--model-dir', binding['model_directory'],
                       '--binary', binding['binary']['path'], '--iterations', str(sizing['iterations']), '--warmups', '2',
                       '--capture-seconds', str(self.args.capture_seconds), '--release-delay-seconds', str(self.args.release_delay_seconds),
                       '--warmup-timeout', str(self.args.timeout), '--workload-timeout', str(self.args.timeout),
                       '--recording-mode', 'neural-engine', '--out', str(directory / 'capture')]
            for key in ('image', 'audio', 'batch', 'sequence_length'):
                if key in case:
                    command += ['--' + key.replace('_', '-'), str(case[key])]
            env = dict(os.environ, ONNX_ANE_CACHE_DIR=str(self.cache(task, case)))
            # trace_models owns separate native/recorder groups and handles TERM by
            # unwinding them. Allow its cleanup and final provenance hashing to finish.
            run_owned(command, directory, 'hardware', env, self.repo, self.args.hardware_timeout, commands, grace=40)
            details = self.validate_hardware(directory, task, case, device, sizing['iterations'])
            details['iteration_sizing'] = sizing
            return details
        return self.stage('hardware', task, case, device, action)

    def validate_hardware(self, directory, task, case, device, iterations):
        capture = directory / 'capture'
        report = read(capture / 'hardware-summary.json')
        binding = self.binding(task, case, device)
        require(report.get('status') == 'CAPTURED' and report.get('provenance_unchanged') is True, 'hardware capture status/integrity invalid')
        for key, wanted in (('task', task), ('device', device), ('cpu_threads', self.threads(task, device)),
                            ('binary_sha256', binding['binary']['sha256']), ('binary', binding['binary']['path']),
                            ('model_dir', binding['model_directory']), ('iterations', iterations), ('warmups', 2),
                            ('recording_mode', 'neural-engine'), ('script_sha256', self.tools['frozen_helpers']['trace_models.py']['sha256'])):
            require(report.get(key) == wanted, 'hardware binding differs: ' + key)
        require(report.get('pid') is not None and report.get('ready_file_contents', '').strip() == str(report['pid']), 'hardware PID handshake invalid')
        for key in ('image', 'audio', 'batch', 'sequence_length'):
            if key in case:
                require(report['input_arguments'].get(key) == case[key], 'hardware case argument differs: ' + key)
        expected = self.bench.native_command(self.plan, self.run, task, case, device, self.threads(task, device), 2, iterations, capture / 'engine.json')
        require(report['command'][0] == expected[0], 'hardware native executable differs')
        resolved = flags(report['command'])
        for key, value in flags(expected).items():
            require(resolved.get(key) == value, 'hardware native command differs: ' + key)
        before, after = report['provenance_before'], report['provenance_after']
        require(before == after and before['binary']['sha256'] == binding['binary']['sha256'], 'hardware before/after provenance differs')
        require({(item['path'], item['bytes'], item['sha256']) for item in before['model_assets']['files']} ==
                {(item['path'], item['bytes'], item['sha256']) for item in binding['assets']}, 'hardware asset manifest differs from registration')
        for key, item in before['inputs'].items():
            require(any(item == original for original in binding['inputs']), 'hardware input manifest differs from registration: ' + key)
        require(report['capture'].get('requested_seconds') == self.args.capture_seconds and
                report['capture'].get('release_delay_seconds') == self.args.release_delay_seconds and
                report['capture'].get('nominal_workload_overlap_seconds', 0) > 0, 'hardware capture overlap/window invalid')
        require(report.get('engine_output') == fingerprint(capture / 'engine.json'), 'hardware native output hash differs')
        native = read(capture / 'engine.json')
        self.validate_native(native, task, case, device, 2, iterations, False)
        table = choose_hardware_table(report)
        require(sha(capture / (table['schema'] + '.xml')) == report['schemas'][table['schema']]['xml_sha256'], 'hardware interval XML changed')
        return dict(table, pid=report['pid'], numerical_fallback_warning_count=warning_count(capture / 'engine.log'),
                    native_finite_outputs=native.get('finite_outputs'), native_task_structure_valid=native.get('task_structure_valid'),
                    capture=report['capture'], limits=report['limits'])


def flags(command):
    require(len(command) % 2 == 1, 'native command must consist of executable plus flag/value pairs')
    require(len(set(command[1::2])) == len(command[1::2]), 'duplicate native command flags')
    return dict(zip(command[1::2], command[2::2]))


def warning_count(path):
    return sum('ONNX numerical fallback' in line for line in path.read_text(errors='replace').splitlines())


def choose_hardware_table(report):
    # Public and internal tables may contain duplicate intervals; never add them.
    schema = next((name for name in ('ane-hw-intervals', 'ane-hw-intervals-internal') if name in report.get('schemas', {})), None)
    require(schema is not None, 'no exported Neural Engine hardware interval table')
    count = report['schemas'][schema].get('prediction_intervals')
    require(type(count) is int and count >= 0, 'invalid hardware Prediction interval count')
    return {'schema': schema, 'prediction_intervals': count,
            'table_selection': 'Prefer public table, otherwise internal; duplicate tables are never summed.'}


def join_placement(provider_helper, directory, plans, cpu_counts):
    counts, executed, _ = provider_helper.providers(directory)
    strict_executed, malformed = set(), []
    for path in sorted(directory.glob('*.json')):
        graph = path.stem.rsplit('_', 2)[0]  # Same profile-stem rule as providers().
        for event in read(path):
            args = event.get('args', {})
            if args.get('provider') != 'CoreMLExecutionProvider':
                continue
            name = args.get('op_name', '')
            suffix = name.rsplit('CoreML_', 1)[-1]
            if 'CoreML_' not in name or '_' not in suffix:
                malformed.append({'profile': path.name, 'op_name': name})
                continue
            model_id, partition = suffix.rsplit('_', 1)
            strict_executed.add((graph, model_id, partition))
    matched, preferred, all_devices, by_graph, joined = set(), Counter(), Counter(), {}, []
    model_keys = Counter()
    unknown_devices, malformed_models = [], []
    for model in plans.get('models', []):
        parts = Path(model.get('model', '')).parts
        if len(parts) < 4:
            malformed_models.append(model.get('model'))
            continue
        graph, model_id, partition = parts[0], parts[1], parts[2].split('_')[0]
        key = (graph, model_id, partition)
        model_keys[key] += 1
        devices = Counter(operation.get('preferred_device', 'unknown') for operation in model.get('operations', []))
        all_devices.update(devices)
        unknown_devices.extend(device for device in devices if device not in ('cpu', 'ane', 'gpu'))
        if key in strict_executed:
            matched.add(key)
            preferred.update(devices)
            by_graph.setdefault(graph, Counter()).update(devices)
            joined.append({'profile_stem': graph, 'model_id': model_id, 'partition_id': partition,
                           'compiled_model': model['model'], 'preferred_device_counts': dict(devices)})
    matched_legacy = {(graph, partition) for graph, _, partition in matched}
    return {'compute_units': plans.get('compute_units'), 'provider_events': dict(counts),
            'cpu_provider_events': dict(cpu_counts), 'cpu_only': set(cpu_counts) == {'CPUExecutionProvider'},
            'executed_coreml_partitions': sorted(executed), 'strict_executed_partitions': sorted(strict_executed),
            'unmatched_executed_partitions': sorted(executed - matched_legacy),
            'strict_unmatched_executed_partitions': sorted(strict_executed - matched),
            'ambiguous_executed_partitions': sorted(key for key in strict_executed if model_keys[key] > 1),
            'malformed_coreml_events': malformed, 'malformed_model_paths': malformed_models,
            'unknown_preferred_devices': sorted(set(unknown_devices)), 'gpu_ops': all_devices['gpu'],
            'unexpected_providers': sorted((set(counts) | set(cpu_counts)) - PROVIDERS),
            'executed_preferred_device_counts': dict(preferred), 'plan_counts_by_graph': {key: dict(value) for key, value in by_graph.items()},
            'joined_models': joined, 'limit': LIMITS[2]}


def qualified_checks(placement, cpu, ane, selected_valid):
    return {'selected_threads_valid': selected_valid, 'cpu_trace_cpu_only': placement.get('cpu_only') is True,
            'executed_coreml_events_present': placement.get('provider_events', {}).get('CoreMLExecutionProvider', 0) > 0,
            'all_executed_partitions_joined': bool(placement.get('strict_executed_partitions')) and not any(placement.get(key) for key in
                ('unmatched_executed_partitions', 'strict_unmatched_executed_partitions', 'ambiguous_executed_partitions', 'malformed_coreml_events', 'malformed_model_paths')),
            'ane_preferred_operations_present': placement.get('executed_preferred_device_counts', {}).get('ane', 0) > 0,
            'no_gpu_or_unexpected_provider': not placement.get('gpu_ops') and not placement.get('unexpected_providers') and not placement.get('unknown_preferred_devices'),
            'compute_units_cpu_and_ane': placement.get('compute_units') == 'CPUAndNeuralEngine',
            'cpu_hardware_predictions_zero': cpu.get('prediction_intervals') == 0,
            'ane_hardware_predictions_positive': ane.get('prediction_intervals', 0) > 0}


def summary(collection, failures):
    rows = []
    for task in MODELS:
        for case in collection.plan['cases'][task]:
            row = {'task': task, 'case': case['case'], 'verdict': 'UNPROVEN', 'errors': [],
                   'numerical_routing_quantification': {'status': 'UNPROVEN', 'complete_runtime_route_counts': False},
                   'selected_threads': {device: collection.threads(task, device) for device in DEVICES}}
            diagnostics, hardware, placement = {}, {}, None
            for device in DEVICES:
                try:
                    record = collection.read_stage('diagnostics', task, case, device)
                    require(record['status'] == 'COMPLETE', 'diagnostic checkpoint failed; retained without retry')
                    directory = collection.out / 'diagnostics' / task / case['case'] / device
                    collection.validate_native(read(directory / 'native.json'), task, case, device, 1, 1, True)
                    diagnostics[device] = record
                    row['cpu_provider_events' if device == 'cpu' else 'provider_events'] = record['details']['provider_events']
                except Exception as error:
                    row['errors'].append('diagnostics/' + device + ': ' + safe_error(error))
            try:
                require(set(diagnostics) == set(DEVICES), 'placement requires both diagnostics')
                deps = {device: sha(collection.out / 'diagnostics' / task / case['case'] / device / 'checkpoint.json') for device in DEVICES}
                placement_record = collection.read_stage('placement', task, case, 'ane', deps)
                require(placement_record['status'] == 'COMPLETE', 'placement checkpoint failed; retained without retry')
                placement = placement_record['details']
                row.update(executed_preferred_device_counts=placement['executed_preferred_device_counts'],
                           unmatched_partitions=placement['strict_unmatched_executed_partitions'],
                           runtime_counters_exposed=placement['runtime_counters_exposed'])
            except Exception as error:
                row['errors'].append('placement: ' + safe_error(error))
            for device in DEVICES:
                try:
                    record = collection.read_stage('hardware', task, case, device)
                    require(record['status'] == 'COMPLETE', 'hardware checkpoint failed; retained without retry')
                    directory = collection.out / 'hardware' / task / case['case'] / device
                    collection.validate_hardware(directory, task, case, device, record['details']['iteration_sizing']['iterations'])
                    for timing in record['details']['iteration_sizing']['records']:
                        require(collection.bench.verify_file(timing), 'capture sizing timing checkpoint changed: ' + timing['path'])
                    hardware[device] = record
                    row.setdefault('hardware_predictions', {})[device] = record['details']['prediction_intervals']
                    row.setdefault('hardware_tables', {})[device] = record['details']['schema']
                except Exception as error:
                    row['errors'].append('hardware/' + device + ': ' + safe_error(error))
            if placement is not None:
                row['numerical_fallback_warning_counts'] = {'diagnostics': placement['numerical_fallback_warning_counts'],
                    'hardware': {device: record['details']['numerical_fallback_warning_count'] for device, record in hardware.items()}}
                row['numerical_routing_quantification']['observed_initial_nonfinite_retry_warnings'] = sum(
                    sum(counts.values()) for counts in row['numerical_fallback_warning_counts'].values())
                row['numerical_routing_quantification']['limit'] = LIMITS[4]
            if placement is not None and set(hardware) == set(DEVICES):
                cpu, ane = (hardware[device]['details'] for device in DEVICES)
                checks = qualified_checks(placement, cpu, ane, all(collection.selection_valid(task, device) for device in DEVICES))
                stages = [*diagnostics.values(), placement_record, *hardware.values()]
                caches = [value_sha(stage['integrity'][side].get('cache_files')) for stage in stages for side in ('before', 'after')]
                checks['evidence_cache_snapshots_match'] = len(set(caches)) == 1
                row['checks'] = checks
                if all(checks.values()) and not row['errors']:
                    row['verdict'] = 'CORROBORATED'
                else:
                    row['errors'].extend(key for key, value in checks.items() if not value)
            rows.append(row)
    after = collection.guard(full=True)
    if not after['valid']:
        for row in rows:
            row['verdict'] = 'UNPROVEN'
            row['errors'].extend(after['failures'])
    report = {'schema': 'mesh-onnx.registered-evidence-summary.v1', 'plan_sha256': collection.plan_sha,
              'thread_selection_sha256': collection.selection_sha, 'registration_sha256': value_sha(collection.registration),
              'candidate_track': collection.track, 'proof_registration_sha256': collection.proof_sha,
              'utc': datetime.now(timezone.utc).isoformat(), 'rows': rows, 'stage_failures': failures,
              'integrity_after': after, 'hardware_evidence': 'CORROBORATED' if all(row['verdict'] == 'CORROBORATED' for row in rows) else 'UNPROVEN',
              'numerical_routing_quantification': 'UNPROVEN', 'speed_claim': 'UNPROVEN',
              'task_quality': 'UNPROVEN', 'goal_complete': False, 'limits': LIMITS}
    index = 1
    while (collection.out / f'summary-attempt-{index:04d}.json').exists():
        index += 1
    path = collection.out / f'summary-attempt-{index:04d}.json'
    write_new(path, report)
    lines = ['| Model / case | CPU workers (CPU / ANE path) | CPU trace events | Candidate CPU / CoreML events | Preferred ANE ops | CPU / ANE predictions | Initial retry warnings diag / hw (CPU,ANE) | Evidence |',
             '|---|---:|---:|---:|---:|---:|---|---|']
    for row in rows:
        threads = row['selected_threads']
        provider, preferred, predictions = row.get('provider_events', {}), row.get('executed_preferred_device_counts', {}), row.get('hardware_predictions', {})
        def count(counts, key):
            return counts.get(key, 0) if counts else '—'
        warnings = row.get('numerical_fallback_warning_counts', {})
        diag, hw = warnings.get('diagnostics', {}), warnings.get('hardware', {})
        lines.append(f"| {row['task']} / {row['case']} | {threads['cpu']} / {threads['ane']} | {count(row.get('cpu_provider_events', {}), 'CPUExecutionProvider')} | {count(provider, 'CPUExecutionProvider')} / {count(provider, 'CoreMLExecutionProvider')} | {count(preferred, 'ane')} | {predictions.get('cpu', '—')} / {predictions.get('ane', '—')} | ({diag.get('cpu', '—')},{diag.get('ane', '—')}) / ({hw.get('cpu', '—')},{hw.get('ane', '—')}) | {row['verdict']} |")
    lines += ['', 'Numerical routing, speed, task quality and goal completion: UNPROVEN.', '', *['- ' + limit for limit in LIMITS], '', 'Exact errors and bindings: ' + path.name]
    (collection.out / f'summary-attempt-{index:04d}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--placement-tool', type=Path, required=True)
    p.add_argument('--stage', choices=('diagnostics', 'hardware', 'summary', 'all'), default='all')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--candidate-track', choices=('tuned', 'default'), default='tuned',
                   help='tuned: registered per-device workers; default: tuned CPU versus ANE-path default CPU workers 4, with completed balanced default-proof records')
    p.add_argument('--timeout', type=float, default=900)
    p.add_argument('--hardware-timeout', type=float, default=2400)
    p.add_argument('--capture-seconds', type=float, default=8)
    p.add_argument('--release-delay-seconds', type=float, default=3)
    p.add_argument('--minimum-workload-seconds', type=float, default=6)
    return p


def main():
    p = parser()
    args = p.parse_args()
    for key in ('timeout', 'hardware_timeout', 'capture_seconds', 'minimum_workload_seconds'):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            p.error('--' + key.replace('_', '-') + ' must be finite and positive')
    if not math.isfinite(args.release_delay_seconds) or not 0 <= args.release_delay_seconds < args.capture_seconds:
        p.error('release delay must be nonnegative and smaller than capture duration')
    def terminated(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminated)
    with locked(args.run.resolve()):
        collection = Collection(args)
        collection.initialize()
        failures = []
        jobs = []
        if args.stage in ('diagnostics', 'all'):
            for task in MODELS:
                for case in collection.plan['cases'][task]:
                    jobs.extend((task, case, 'diagnostics-' + device, lambda task=task, case=case, device=device: collection.diagnostic(task, case, device)) for device in DEVICES)
                    jobs.append((task, case, 'placement', lambda task=task, case=case: collection.placement(task, case)))
        if args.stage in ('hardware', 'all'):
            for task in MODELS:
                for case in collection.plan['cases'][task]:
                    jobs.extend((task, case, 'hardware-' + device, lambda task=task, case=case, device=device: collection.hardware(task, case, device)) for device in DEVICES)
        for task, case, stage, job in jobs:
            try:
                record = job()
                if record['status'] != 'COMPLETE':
                    raise RuntimeError(record.get('error', record.get('integrity_error', 'retained failed checkpoint; no automatic retry')))
            except Exception as error:
                failure = {'task': task, 'case': case['case'], 'stage': stage, 'status': 'FAILED', 'error': safe_error(error)}
                failures.append(failure)
                index = 1
                while (collection.out / f'failure-attempt-{index:04d}.json').exists():
                    index += 1
                write_new(collection.out / f'failure-attempt-{index:04d}.json', failure)
        report = summary(collection, failures)
        return 1 if failures or not report['integrity_after']['valid'] else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print(safe_error(error), file=sys.stderr)
        sys.exit(1)
