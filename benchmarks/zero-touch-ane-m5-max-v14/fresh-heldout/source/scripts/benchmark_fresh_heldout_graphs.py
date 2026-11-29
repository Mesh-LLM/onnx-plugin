#!/usr/bin/env python3
"""Prospective fresh held-out GRAPH-only supplement; no hardware stage.

Stages: register -> tune-cpu -> aa -> collect -> report. Original graphs stay
byte-identical and every original output is materialized by the frozen binary.
No register/report path launches a model. Native work requires exclusive locks.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time

import graph_record_validators as validators
import heldout_graph_quality as quality_adapter

sys.dont_write_bytecode = True
EXPECTED_RUNTIME_SOURCE = '72425ed7ebd11142a8b3d2544de9b9ad5af50e75e3bc5f88471cce81808f013b'
EXPECTED_RUNTIME_COMMIT = 'a235f69a98154a4d2b3faf417838151e07b4fcb8'
WORKERS = (1, 2, 4, 8, 12, 18)
WORKER_ORDER = [list(WORKERS), list(reversed(WORKERS))]
PAIRED_ORDER = [['cpu', 'ane'] if index % 2 == 0 else ['ane', 'cpu'] for index in range(6)]
MODEL_IDS = ('resnet50', 'minilm-l12')
CASE_NAMES = {'resnet50': ['scan', 'math', 'scan-75pct'], 'minilm-l12': ['b1-s32', 'b1-s128', 'b4-s32', 'b4-s128']}
TIMER = 'graph-only: prebuilt named ORT inputs through extraction/copy of every original graph output; excludes input parsing/allocation, task preprocessing/postprocessing, loading, output validation and JSON serialization'
EXPERIMENT_RULE = 'In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".'
LIMITS = [
    'Fresh model identities were reserved before candidate evaluation; the original publisher graphs are unchanged.',
    'Graph-only named prebuilt inputs through extraction/copy of every original output. Input preparation and task postprocessing are excluded.',
    'This graph-only supplement is never merged with the primary six-model complete-task aggregate.',
    'Fixture decision agreement is not corpus accuracy or general task-quality noninferiority. Numeric drift is diagnostic; no tolerance is introduced.',
    'Input images are existing normalized RGB fixture tensors, not an ImageNet accuracy corpus.',
    'Shared compiled cache is separate per model and stage, initially empty; case/device/process reuse is documented. OS/global caches are not flushed.',
    'Execution counters include warmups and timed Graph calls, including attempts/errors; retries may execute both paths. Counts are not device time.',
    'ANE hardware attribution and qualified speed remain UNPROVEN until separate matched capture. No goal completion is declared.',
]


class IntegrityError(RuntimeError):
    pass


class PartialCheckpoint(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def read(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def value_sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def fingerprint(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def verify_file(item):
    path = Path(item['path'])
    return path.is_file() and sha(path) == item['sha256'] and ('bytes' not in item or path.stat().st_size == item['bytes'])


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encoded(value))


def write_bound(path, value):
    write_new(path, value)
    write_new(path.with_name(path.stem + '-integrity.json'), {'sha256': sha(path)})


def read_bound(path):
    path = Path(path)
    require(sha(path) == read(path.with_name(path.stem + '-integrity.json'))['sha256'], 'bound artifact changed: ' + str(path))
    return read(path)


def inventory(directory, exclude_record=True):
    directory = Path(directory)
    return {str(path.relative_to(directory)): {'bytes': path.stat().st_size, 'sha256': sha(path)} for path in sorted(directory.rglob('*')) if path.is_file() and (not exclude_record or str(path.relative_to(directory)) not in ('record.json', 'record-integrity.json'))}


def environment():
    allowed = ('PATH', 'HOME', 'TMPDIR', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'LC_CTYPE', 'DYLD_LIBRARY_PATH', 'DYLD_FALLBACK_LIBRARY_PATH', 'ORT_DYLIB_PATH')
    return {key: os.environ[key] for key in allowed if key in os.environ}


def process_environment(plan, cache):
    return dict(plan['environment'], ONNX_ANE_CACHE_DIR=str(Path(cache).resolve()))


@contextmanager
def exclusive(runtime_run, out):
    streams = []
    try:
        for path in sorted({Path(runtime_run).resolve() / '.runner.lock', Path(out).resolve() / '.runner.lock'}):
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open('a')
            streams.append(stream)
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise IntegrityError('primary/heldout runner lock is busy; no native job launched: ' + str(path)) from error
        yield
    finally:
        for stream in reversed(streams):
            stream.close()


def stop_group(process):
    process.poll()
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=30)


def active_owner(command):
    """Recognize actual executable/script argv; never inspect shell/code bodies."""
    try:
        argv = shlex.split(command)
    except ValueError:
        return False
    if not argv:
        return False
    executable = Path(argv[0]).name
    scripts = {'trace_models.py', 'trace_default_ane.py', 'collect_default_ane_evidence.py',
               'benchmark_default_ane.py', 'benchmark_fresh_heldout_graphs.py'}
    if executable in scripts:
        return True
    if executable in ('graph_bench', 'models_bench', 'heldout_bench'):
        return True
    if executable == 'xctrace':
        return len(argv) > 1 and argv[1] == 'record'
    if executable == 'xcrun':
        return len(argv) > 2 and argv[1:3] == ['xctrace', 'record']
    if not (executable == 'python' or executable.startswith('python3')):
        return False
    index = 1
    while index < len(argv):
        argument = argv[index]
        if argument in ('-c', '-m') or argument.startswith(('-c', '-m')):
            return False
        if argument in ('-W', '-X'):
            index += 2
            continue
        if argument == '--':
            index += 1
            return index < len(argv) and Path(argv[index]).name in scripts
        if argument.startswith('-'):
            index += 1
            continue
        return Path(argument).name in scripts
    return False


def refuse_active_work():
    """Locks cannot protect against an orphan recorder from an exited parent."""
    output = subprocess.check_output(['ps', '-axo', 'pid=,args='], text=True, timeout=10)
    for line in output.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or int(parts[0]) == os.getpid():
            continue
        if active_owner(parts[1]):
            raise IntegrityError('another native/instrumentation owner is live; clear it before heldout timing: ' + line.strip())


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def f32_payload(inputs):
    result = []
    for tensor in inputs:
        fmt = '<f' if tensor['dtype'] == 'float32' else '<q' if tensor['dtype'] == 'int64' else None
        require(fmt is not None, 'unsupported input dtype')
        result.append((tensor['name'], tensor['dtype'], tensor['shape'], hashlib.sha256(b''.join(struct.pack(fmt, value) for value in tensor['data'])).hexdigest()))
    return result


def expected_outputs(contract, bundle):
    symbols = {}
    actual = {tensor['name']: tensor for tensor in bundle['inputs']}
    require(set(actual) == {row['name'] for row in contract['inputs']}, 'original input names differ')
    for declared in contract['inputs']:
        tensor = actual[declared['name']]
        require(tensor['dtype'] == {'FLOAT': 'float32', 'INT64': 'int64'}[declared['dtype']] and len(tensor['shape']) == len(declared['shape']), 'original input dtype/rank differs')
        require(math.prod(tensor['shape']) == len(tensor['data']), 'input shape/payload mismatch')
        for wanted, size in zip(declared['shape'], tensor['shape']):
            require(type(size) is int and size > 0, 'nonpositive input shape')
            if isinstance(wanted, str):
                require(wanted not in symbols or symbols[wanted] == size, 'shared symbolic dimensions disagree')
                symbols[wanted] = size
            else:
                require(wanted == size, 'fixed original input dimension differs')
    return [{'name': row['name'], 'dtype': {'FLOAT': 'float32', 'INT64': 'int64'}[row['dtype']],
             'shape': [symbols[value] if isinstance(value, str) else value for value in row['shape']]} for row in contract['outputs']]


def register(args):
    out, repo, runtime_run, heldout = args.out.resolve(), args.repo.resolve(), args.runtime_run.resolve(), args.heldout_root.resolve()
    if (out / 'registration.json').is_file():
        require(args.resume, 'existing registration requires --resume')
        plan = read_bound(out / 'registration.json')
        guard(plan)
        return plan
    require(not any((out / name).exists() for name in ('cells', 'cache', 'selection.json', 'aa-binding.json')), 'execution artifacts predate registration')
    out.mkdir(parents=True, exist_ok=True)
    base = read(runtime_run / 'plan.json')
    require(sha(runtime_run / 'plan.json') == read(runtime_run / 'plan-integrity.json')['plan_sha256'], 'runtime plan changed')
    build = read(args.build_binding)
    require(base['source_sha256'] == base['source_freeze']['sha256'] == build['source_sha256'] == EXPECTED_RUNTIME_SOURCE, 'wrong frozen runtime source hash')
    require(base['source_freeze'].get('commit') == EXPECTED_RUNTIME_COMMIT and EXPECTED_RUNTIME_COMMIT.startswith(build['source_commit']), 'wrong frozen runtime commit')
    require(value_sha(base['source_files_sha256']) == EXPECTED_RUNTIME_SOURCE, 'frozen source inventory hash differs')
    source_files = []
    for relative, digest in base['source_files_sha256'].items():
        frozen = runtime_run / 'source' / relative
        require(sha(frozen) == digest, 'frozen source file changed: ' + relative)
        source_files.append(fingerprint(frozen))
        # Evidence-only repository additions are allowed; compiled runtime Rust,
        # graph CLI, Cargo and pooling reference must still equal the freeze.
        if relative.startswith('src/') or relative in ('Cargo.toml', 'Cargo.lock', 'examples/graph_bench.rs', 'examples/heldout_bench.rs'):
            require(sha(repo / relative) == digest, 'live compiled runtime source changed: ' + relative)
            source_files.append(fingerprint(repo / relative))
    origin_binary = args.binary.resolve()
    require(sha(origin_binary) == build['binaries']['graph_bench'] and build['returncode'] == 0 and build['source_unchanged'] is True, 'existing graph binary/build binding differs')
    binary = out / 'bin/graph_bench'
    require(not binary.exists(), 'partial registration binary already exists; preserve it and use a fresh proof output')
    binary.parent.mkdir(parents=True)
    shutil.copy2(origin_binary, binary)
    require(sha(binary) == sha(origin_binary), 'graph binary copy differs')
    metadata = read(heldout / 'metadata-inspection.json')
    downloaded = read(heldout / 'original-download-manifest.json')
    inspection = read(heldout / 'original-contract-inspection.json')
    require(metadata['runtime_source_commit'] == EXPECTED_RUNTIME_COMMIT and downloaded['weights_modified'] is False and downloaded['candidate_executed'] is False and inspection['candidate_executed'] is False, 'fresh reservation metadata invalid')
    require(set(row['model_id'] for row in metadata['models']) == set(MODEL_IDS) and set(row['model_id'] for row in inspection['models']) == set(MODEL_IDS), 'reserved model identities differ')
    require(all(inspection['tokenizer_semantics_vs_frozen_minilm'].get(key) is True for key in ('model', 'normalizer', 'pre_tokenizer', 'post_processor', 'decoder', 'added_tokens')), 'original L12 tokenizer compatibility unproved')
    artifacts = []
    for name in ('metadata-inspection.json', 'original-download-manifest.json', 'original-contract-inspection.json', 'resnet50-publisher-metadata.json', 'minilm-l12-publisher-metadata.json'):
        artifacts.append(fingerprint(heldout / name))
    for item in downloaded['files']:
        require(verify_file(item), 'original publisher file changed: ' + item['path'])
        artifacts.append(fingerprint(item['path']))
    models, inputs = {}, []
    contracts = {row['model_id']: row for row in inspection['models']}
    for model_id in MODEL_IDS:
        published = next(row for row in metadata['models'] if row['model_id'] == model_id)
        publisher_path = heldout / (model_id + '-publisher-metadata.json')
        publisher = read(publisher_path)
        require(sha(publisher_path) == published['metadata_sha256'] and publisher['id'] == published['repo'] and publisher['sha'] == published['revision'], 'publisher metadata reservation changed')
        model_file = 'resnet50-v1-12.onnx' if model_id == 'resnet50' else 'onnx/model.onnx'
        original = next(row for row in downloaded['files'] if row['model_id'] == model_id and row['file'] == model_file)
        require(original['revision'] == published['revision'] and original['sha256'] == contracts[model_id]['artifact_sha256'], 'original model reservation/download contract differs')
        candidate = next(row for row in published['onnx_candidates'] if row['name'] == model_file)
        publisher_candidate = next(row for row in publisher['siblings'] if row['rfilename'] == model_file)
        require(candidate['lfs']['sha256'] == publisher_candidate['lfs']['sha256'] == original['sha256'] and candidate['size'] == publisher_candidate['size'] == original['bytes'], 'publisher model digest/size differs')
        model_path = Path(original['path']).resolve()
        require(not out.is_relative_to(model_path.parent), 'proof output would modify original model directory')
        declarations = validators.model_declarations(model_path)
        for role in ('inputs', 'outputs'):
            require(declarations[role] == [{'name': row['name'], 'onnx_element_type': {'FLOAT': 1, 'INT64': 7}[row['dtype']]} for row in contracts[model_id][role]], 'original ONNX declarations differ from inspected contract')
        rows = []
        for name in CASE_NAMES[model_id]:
            source = repo / 'build/zero-touch-ane/inputs/tensors' / (('mobilenet-' if model_id == 'resnet50' else 'minilm-') + name + '.json')
            frozen_inputs = {str(Path(item['path']).resolve()): item for item in base['input_files']}
            require(str(source.resolve()) in frozen_inputs and verify_file(frozen_inputs[str(source.resolve())]), 'source input recipe differs from authoritative frozen input')
            bundle = read(source)
            require(bundle['schema'] == 'mesh-onnx.graph-inputs.v1', 'unknown input bundle schema')
            source_payload = f32_payload(bundle['inputs'])
            if model_id == 'resnet50':
                require(len(bundle['inputs']) == 1 and bundle['inputs'][0]['name'] == 'input' and bundle['inputs'][0]['shape'] == [1, 3, 224, 224], 'original ImageNet224 recipe changed')
                bundle['inputs'][0]['name'] = 'data'
                bundle['metadata'].update(case='resnet50-' + name, original_model=str(model_path), graph_only_recipe='Same normalized RGB values; only input binding name changes to original data. Fixture recipe, not ImageNet accuracy corpus.')
                expected_payload = [('data', *source_payload[0][1:])]
                batch, sequence = 1, None
            else:
                tokenizer = heldout / 'models/minilm-l12/tokenizer.json'
                old_tokenizer = (repo / bundle['metadata']['tokenizer']).resolve()
                require(sha(tokenizer) == sha(old_tokenizer), 'copied token IDs are not bound to an identical original publisher tokenizer')
                artifacts.append(fingerprint(old_tokenizer))
                batch, sequence = next(row['shape'] for row in bundle['inputs'] if row['name'] == 'attention_mask')
                require(name == f'b{batch}-s{sequence}' and batch in (1, 4) and sequence in (32, 128), 'L12 fixed case differs')
                bundle['metadata'].update(case='minilm-l12-' + name, model=str(model_path), tokenizer=str(tokenizer.resolve()), tokenizer_sha256=sha(tokenizer), original_model_sha256=original['sha256'], tokenizer_semantics_inspection_sha256=sha(heldout / 'original-contract-inspection.json'))
                expected_payload = source_payload
            require(f32_payload(bundle['inputs']) == expected_payload, 'input payload changed beyond authorized name binding')
            bundle['metadata']['source_bundle'] = fingerprint(source)
            target = out / 'inputs' / model_id / (name + '.json')
            write_new(target, bundle)
            inputs += [fingerprint(source), fingerprint(target)]
            rows.append({'case': name, 'tensor_bundle': str(target.resolve()), 'batch': batch, 'sequence_length': sequence, 'expected_outputs': expected_outputs(contracts[model_id], bundle)})
        models[model_id] = {'model': str(model_path), 'kind': 'classifier' if model_id == 'resnet50' else 'embedding', 'publisher': published['repo'], 'revision': published['revision'], 'original_declarations': declarations, 'original_contract': contracts[model_id], 'cases': rows}
    helpers = {}
    directory = Path(__file__).parent
    for name in ('benchmark_fresh_heldout_graphs.py', 'graph_record_validators.py', 'heldout_graph_quality.py', 'test_fresh_heldout_graphs.py'):
        source = directory / name
        target = out / 'helpers' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        helpers[name] = fingerprint(target)
        artifacts.append(fingerprint(source))
    checker = runtime_run / 'source/scripts/check_heldout_quality.py'
    require(sha(checker) == base['source_files_sha256']['scripts/check_heldout_quality.py'] == sha(directory.parent / 'frozen/check_heldout_quality.py'), 'frozen quality checker differs')
    target = out / 'helpers/check_heldout_quality.py'
    shutil.copy2(checker, target)
    helpers['check_heldout_quality.py'] = fingerprint(target)
    artifacts += [fingerprint(args.build_binding), fingerprint(runtime_run / 'plan.json'), fingerprint(runtime_run / 'plan-integrity.json')]
    plan = {'schema': 'mesh-onnx.fresh-heldout-graph-plan.v1', 'repository': str(repo), 'runtime_run': str(runtime_run),
            'runtime_source_sha256': EXPECTED_RUNTIME_SOURCE, 'runtime_source_commit': EXPECTED_RUNTIME_COMMIT,
            'origin_binary': fingerprint(origin_binary), 'binary': fingerprint(binary), 'helpers': helpers,
            'cases': models, 'source_files': source_files, 'fingerprints': artifacts + inputs + [fingerprint(binary)] + list(helpers.values()),
            'environment': environment(), 'worker_grid': list(WORKERS), 'worker_order': WORKER_ORDER, 'round_order': PAIRED_ORDER,
            'warmups': 2, 'iterations': 5, 'timeout_seconds': args.timeout,
            'cache_policy': 'Shared per-model/stage cache across cases/workers/devices/fresh processes; initially empty per stage/model. OS/global caches unflushed.',
            'timer': TIMER, 'default_settings': {'entry': 'Graph::new with public GraphOptions::default; no adapter options', 'graph_format': 'ml_program', 'memory_pattern': True, 'shape_specialization': 'requested true, gated by generic preparation and resolved ANE; false for resolved CPU', 'cpu_ort_optimization': 'frozen ort SessionBuilder default, no raw optimization override', 'ane_ort_optimization': 'Level1', 'ane_compute_units': 'CPUAndNeuralEngine (no GPU)', 'ane_intra_op_spinning': False, 'ane_cli_workers': 'omitted; native default four', 'precision': 'frozen generic compiler policy; original CPU graph; mixed_fp16 only when preparation reports it'}, 'bootstrap': {'draws': 10000, 'seed': 0, 'unit': 'common paired process rounds; all cases/models retained'},
            'reserved_metadata': metadata, 'limits': LIMITS, 'experiment_rule': EXPERIMENT_RULE,
            'include_in_primary_six_model_aggregate': False, 'hardware_attribution': 'UNPROVEN', 'qualified_speed_claim': 'UNPROVEN', 'goal_complete': False}
    write_bound(out / 'registration.json', plan)
    guard(plan)
    return plan


def guard(plan):
    failures = []
    for item in plan['source_files'] + plan['fingerprints']:
        if not verify_file(item):
            failures.append('registered artifact changed: ' + item['path'])
    require(not failures, '; '.join(failures))
    require(environment() == plan['environment'], 'explicit process environment changed')
    return {'valid': True, 'failures': []}


def native_command(plan, requested, directory):
    command = [plan['binary']['path'], '--model', plan['cases'][requested['task']]['model'], '--inputs', requested['inputs'],
               '--device', requested['device'], '--warmups', '2', '--iterations', '5', '--output', str((directory / 'native.json').resolve())]
    if requested['device'] == 'cpu':
        command += ['--cpu-threads', str(requested['cpu_threads'])]
    require(requested['device'] == 'cpu' or requested['cpu_threads'] == 4, 'ANE must use native default workers')
    return command


def request(stage, model_id, case, device, round_number, threads):
    return {'stage': stage, 'task': model_id, 'case': case['case'], 'device': device, 'round': round_number, 'cpu_threads': threads,
            'thread_mode': 'native_default' if device == 'ane' else 'explicit_selected_or_tuning',
            'warmups': 2, 'iterations': 5, 'inputs': case['tensor_bundle']}


def cell_path(out, wanted):
    suffix = f"r{wanted['round']}-cpu-t{wanted['cpu_threads']}" if wanted['stage'] == 'tune-cpu' else f"r{wanted['round']}-{wanted['device']}"
    return Path(out) / 'cells' / wanted['stage'] / wanted['task'] / wanted['case'] / suffix


def native_diagnostics(native, wanted, plan):
    diagnostic = validators.validate_native(native, wanted, plan)
    errors = diagnostic['configuration_errors']
    if type(native.get('cpu_threads')) is not int or native['cpu_threads'] <= 0:
        errors.append('native worker count must be a positive integer')
    if native.get('timer') != plan['timer']:
        errors.append('native graph timer contract differs')
    if native.get('input_metadata') != read(wanted['inputs'])['metadata']:
        errors.append('native input provenance differs')
    case = next(row for row in plan['cases'][wanted['task']]['cases'] if row['case'] == wanted['case'])
    snapshots = [native.get('content', {}).get('outputs', [])] + [row.get('outputs', []) for row in native.get('changed_outputs', [])]
    for outputs in snapshots:
        actual = [{'name': row.get('name'), 'dtype': row.get('dtype'), 'shape': row.get('shape')} for row in outputs]
        if actual != case['expected_outputs']:
            errors.append('original output name/dtype/shape contract differs')
    execution = native.get('execution_info', {})
    preparation = execution.get('preparation', {})
    shape_policy = preparation.get('shape_specialization')
    default_graph = {'format': 'ml_program', 'memory_pattern': True,
                     'specialize_shapes': execution.get('resolved_device') == 'ane' and shape_policy is True}
    if execution.get('graph_options') != default_graph:
        errors.append('native resolved graph default settings differ')
    if any(type(preparation.get(key)) is not int or preparation[key] < 0 for key in ('normalized_nodes', 'transformed_nodes', 'inserted_casts')) or any(type(preparation.get(key)) is not bool for key in ('shape_specialization', 'coreml_candidate', 'retry_safe', 'outputs_checkable')) or preparation.get('precision') not in ('original', 'mixed_fp16') or not isinstance(preparation.get('reasons'), list) or not all(isinstance(value, str) for value in preparation.get('reasons', [])):
        errors.append('native preparation policy metadata invalid')
    if wanted['device'] == 'cpu' and (execution.get('resolved_device') != 'cpu' or preparation != {'normalized_nodes': 0, 'transformed_nodes': 0, 'inserted_casts': 0, 'precision': 'original', 'shape_specialization': False, 'coreml_candidate': False, 'retry_safe': False, 'outputs_checkable': False, 'reasons': []}):
        errors.append('CPU baseline is not the original default graph preparation')
    if execution.get('resolved_device') == 'ane' and not all(preparation.get(key) is True for key in ('coreml_candidate', 'retry_safe', 'outputs_checkable')):
        errors.append('resolved ANE requires candidate, retry-safe and checkable preparation')
    counters = diagnostic['finite_guard']
    attempted = execution.get('attempted_calls')
    if type(attempted) is not int or attempted != 7 or execution.get('requested_device') != wanted['device'] or execution.get('resolved_device') not in ('cpu', 'ane'):
        errors.append('native Graph attempted/device metadata differs')
    values = [counters.get(key) for key in ('nonfinite_retries', 'finite_recoveries', 'nonfinite_cpu_retry_results', 'cpu_routed_calls')]
    if all(type(value) is int and value >= 0 for value in values):
        retry, recovered, nonfinite, routed = values
        if wanted['device'] == 'cpu' and any(values):
            errors.append('original CPU requests cannot have fallback counters')
        if wanted['device'] == 'ane' and execution.get('resolved_device') == 'cpu' and (routed != attempted or retry != 0):
            errors.append('resolved CPU ANE requests must route every attempted call without numerical retries')
        if type(attempted) is not int or not retry <= routed <= attempted or recovered + nonfinite > retry:
            errors.append('native fallback counters inconsistent')
    diagnostic['attempted_calls'] = attempted
    return diagnostic


class Runner:
    def __init__(self, out, resume=False):
        self.out, self.resume = Path(out).resolve(), resume
        self.plan = read_bound(self.out / 'registration.json')
        self.registration_sha = sha(self.out / 'registration.json')
        guard(self.plan)
        for helper in self.plan['helpers'].values():
            require(verify_file(helper), 'frozen helper changed before import')
        self.checker = import_file(self.plan['helpers']['check_heldout_quality.py']['path'], 'fresh_graph_frozen_checker')

    def cache(self, stage, model_id):
        return self.out / 'cache' / stage / model_id

    def verify_cell(self, wanted):
        directory = cell_path(self.out, wanted)
        if not directory.exists():
            return None
        if not (directory / 'record.json').is_file() or not (directory / 'record-integrity.json').is_file():
            raise PartialCheckpoint('partial cell retained without retry: ' + str(directory))
        record = read_bound(directory / 'record.json')
        require(record.get('schema') == 'mesh-onnx.fresh-heldout-graph-cell.v1' and record['requested'] == wanted and record['registration_sha256'] == self.registration_sha, 'cell registration/request/schema changed')
        require(record.get('stage_registration_sha256') == self.stage_registration(wanted['stage']), 'cell stage registration changed')
        require(inventory(directory) == record['files'], 'raw cell artifact inventory/hash changed')
        errors = []
        if record.get('command') != native_command(self.plan, wanted, directory):
            errors.append('raw native command does not match requested workers/default/settings')
        cache = self.cache(wanted['stage'], wanted['task'])
        if record.get('environment') != process_environment(self.plan, cache):
            errors.append('raw native cache/environment differs')
        native, diagnostics = None, None
        if (directory / 'native.json.gz').is_file():
            try:
                native = read(directory / 'native.json.gz')
                diagnostics = native_diagnostics(native, wanted, self.plan)
                errors.extend(diagnostics['configuration_errors'])
            except Exception as error:
                errors.append('native validation error: ' + type(error).__name__ + ': ' + str(error))
        else:
            errors.append('native output missing')
        if type(record.get('returncode')) is not int or record['returncode'] != 0 or record.get('error') is not None:
            errors.append(record.get('error') or 'native returned a nonzero code')
        if not all(record.get('integrity', {}).get(side, {}).get('valid') is True for side in ('before', 'after')):
            errors.append('cell before/after integrity not valid')
        record = dict(record, raw_native=native, recomputed_diagnostics=diagnostics,
                      recomputed_configuration_valid=not errors, configuration_errors=errors,
                      configuration_flag_agrees=record.get('configuration_valid') is (not errors))
        return record

    def snapshot(self, wanted):
        directory = cell_path(self.out, wanted)
        if not directory.exists():
            return {'status': 'MISSING', 'requested': wanted, 'directory': str(directory)}
        try:
            record = self.verify_cell(wanted)
            return {'status': record['status'], 'requested': wanted, 'directory': str(directory),
                    'record': fingerprint(directory / 'record.json'), 'integrity': fingerprint(directory / 'record-integrity.json'),
                    'files': record['files']}
        except PartialCheckpoint as error:
            return {'status': 'PARTIAL', 'requested': wanted, 'directory': str(directory), 'error': str(error), 'files': inventory(directory, exclude_record=False)}

    def run_cell(self, wanted):
        guard(self.plan)
        stage_registration_sha = self.stage_registration(wanted['stage'])
        directory = cell_path(self.out, wanted)
        if directory.exists():
            require(self.resume, 'existing cell requires --resume: ' + str(directory))
            return self.verify_cell(wanted)
        refuse_active_work()
        before = guard(self.plan)
        directory.mkdir(parents=True)
        cache = self.cache(wanted['stage'], wanted['task'])
        cache.mkdir(parents=True, exist_ok=True)
        cache_empty = not any(cache.iterdir())
        prior_requests = list((self.out / 'cells' / wanted['stage'] / wanted['task']).rglob('request.json'))
        require(prior_requests or cache_empty, 'first model/stage cache use must be empty; preserve this partial cell and use a fresh proof output')
        command = native_command(self.plan, wanted, directory)
        env = process_environment(self.plan, cache)
        write_new(directory / 'request.json', {'requested': wanted, 'registration_sha256': self.registration_sha, 'stage_registration_sha256': stage_registration_sha, 'command': command, 'environment': env, 'cache_empty_before': cache_empty})
        process, code, error, native, interrupted = None, None, None, None, False
        start = time.monotonic()
        with (directory / 'native.log').open('x') as log:
            try:
                process = subprocess.Popen(command, cwd=self.plan['repository'], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write_new(directory / 'started.json', {'pid': process.pid, 'owned_process_group': process.pid})
                code = process.wait(timeout=self.plan['timeout_seconds'])
                if code != 0:
                    error = f'native exited {code}; native.log retained'
            except BaseException as exception:
                error = f'{type(exception).__name__}: {exception}'
                interrupted = isinstance(exception, (KeyboardInterrupt, SystemExit))
            finally:
                if process is not None:
                    stop_group(process)
                    code = process.returncode
        output = directory / 'native.json'
        if output.is_file():
            try:
                native = read(output)
            except Exception as exception:
                error = error or f'invalid native JSON: {type(exception).__name__}: {exception}'
            with output.open('rb') as source, (directory / 'native.json.gz').open('xb') as target:
                with gzip.GzipFile(fileobj=target, mode='wb', mtime=0) as compressed:
                    shutil.copyfileobj(source, compressed)
            output.unlink()
        else:
            error = error or 'native wrote no output'
        if code not in (None, 0):
            error = (error or f'native exited {code}') + '\n' + (directory / 'native.log').read_text(errors='replace')
        integrity_error = None
        try:
            after = guard(self.plan)
            require(self.stage_registration(wanted['stage']) == stage_registration_sha, 'stage dependency changed during native process')
        except IntegrityError as exception:
            after = {'valid': False, 'failures': [str(exception)]}
            integrity_error = exception
        diagnostics = None
        if native is not None:
            try:
                diagnostics = native_diagnostics(native, wanted, self.plan)
            except Exception as exception:
                error = error or f'native validation error: {type(exception).__name__}: {exception}'
        samples = native.get('samples_ms') if isinstance(native, dict) else None
        measured = isinstance(samples, list) and len(samples) == 5 and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in samples)
        record = {'schema': 'mesh-onnx.fresh-heldout-graph-cell.v1', 'requested': wanted, 'registration_sha256': self.registration_sha, 'stage_registration_sha256': stage_registration_sha,
                  'status': 'measured' if measured else 'NOT RUN', 'returncode': code, 'error': error,
                  'configuration_valid': diagnostics is not None and not diagnostics['configuration_errors'] and error is None and code == 0 and after['valid'],
                  'command': command, 'environment': env, 'cache_directory': str(cache), 'plugin_cache_empty_before': cache_empty,
                  'wall_seconds': time.monotonic() - start, 'integrity': {'before': before, 'after': after},
                  'native': {key: native.get(key) for key in ('load_ms', 'warmup_ms', 'samples_ms', 'execution_info', 'finite_outputs', 'repeat_content_exact')} if isinstance(native, dict) else {},
                  'files': inventory(directory)}
        write_bound(directory / 'record.json', record)
        if integrity_error:
            raise integrity_error
        if interrupted:
            raise KeyboardInterrupt
        return self.verify_cell(wanted)

    def schedule(self, stage, jobs):
        guard(self.plan)
        event = {'stage': stage, 'registration_sha256': self.registration_sha, 'started_utc': datetime.now(timezone.utc).isoformat(), 'completed': False, 'issues': [], 'error': None}
        try:
            for wanted in jobs:
                try:
                    self.run_cell(wanted)
                except PartialCheckpoint as error:
                    event['issues'].append({'requested': wanted, 'status': 'PARTIAL', 'error': str(error)})
            event['completed'] = True
        except BaseException as error:
            event['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            event['finished_utc'] = datetime.now(timezone.utc).isoformat()
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
            write_new(self.out / 'stage-events' / f'{stage}-{stamp}.json', event)
        return event

    def tune_jobs(self):
        return [request('tune-cpu', task, case, 'cpu', repeat, worker) for repeat, order in enumerate(WORKER_ORDER, 1)
                for task in MODEL_IDS for worker in order for case in self.plan['cases'][task]['cases']]

    def recompute_selection(self):
        models, manifest = {}, {}
        for task in MODEL_IDS:
            candidates = []
            for worker in WORKERS:
                medians, errors, per_case = [], [], {}
                for case in self.plan['cases'][task]['cases']:
                    rounds = []
                    for repeat in (1, 2):
                        wanted = request('tune-cpu', task, case, 'cpu', repeat, worker)
                        manifest[str(cell_path(self.out, wanted).relative_to(self.out))] = self.snapshot(wanted)
                        try:
                            row = self.verify_cell(wanted)
                            if row is None or not row['recomputed_configuration_valid']:
                                errors.append({'case': case['case'], 'round': repeat, 'errors': row['configuration_errors'] if row else ['missing tuner cell']})
                            else:
                                rounds.append(statistics.median(row['raw_native']['samples_ms']))
                        except PartialCheckpoint as error:
                            errors.append({'case': case['case'], 'round': repeat, 'errors': [str(error)]})
                    per_case[case['case']] = {'eligible_round_medians_ms': rounds, 'median_ms': statistics.median(rounds) if len(rounds) == 2 else None}
                    if len(rounds) == 2:
                        medians.append(statistics.median(rounds))
                score = geomean(medians) if len(medians) == len(self.plan['cases'][task]['cases']) and not errors else None
                candidates.append({'cpu_threads': worker, 'eligible': score is not None, 'equal_case_geomean_ms': score, 'per_case': per_case, 'errors': errors})
            valid = [row for row in candidates if row['eligible']]
            winner = min(valid, key=lambda row: (row['equal_case_geomean_ms'], row['cpu_threads'])) if valid else None
            models[task] = {'selection_valid': winner is not None, 'winner': winner['cpu_threads'] if winner else None,
                            'cpu_threads': winner['cpu_threads'] if winner else 4,
                            'reason': 'lowest equal-case geometric mean of per-case median over balanced round medians' if winner else 'no eligible worker; explicit default four only to retain all A/A and timing attempts; qualified ratios UNPROVEN',
                            'candidates': candidates}
        return {'schema': 'mesh-onnx.fresh-heldout-cpu-selection.v1', 'registration_sha256': self.registration_sha,
                'models': models, 'raw_tuner_manifest': manifest, 'quality_filters_selection': False}

    def tune(self):
        self.same_bound('tuning-registration.json', {'registration_sha256': self.registration_sha, 'worker_grid': list(WORKERS), 'worker_order': WORKER_ORDER, 'quality_filters_timing': False})
        self.schedule('tune-cpu', self.tune_jobs())
        value = self.recompute_selection()
        self.same_bound('selection.json', value)
        return value

    def same_bound(self, name, value):
        path = self.out / name
        if path.exists():
            require(self.resume and read_bound(path) == value, 'immutable stage binding differs: ' + name)
        else:
            write_bound(path, value)

    def selection(self):
        stored = read_bound(self.out / 'selection.json')
        actual = self.recompute_selection()
        require(stored == actual, 'selection/winner/raw tuner manifest differs from independent recomputation')
        return actual

    def aa_jobs(self, selected):
        return [request('aa', task, case, 'cpu', repeat, selected['models'][task]['cpu_threads']) for repeat in (1, 2)
                for task in MODEL_IDS for case in self.plan['cases'][task]['cases']]

    def verify_snapshot(self, snapshot):
        directory = Path(snapshot['directory'])
        if snapshot['status'] == 'MISSING':
            require(not directory.exists(), 'previously missing cell appeared after binding')
            return
        if snapshot['status'] == 'PARTIAL':
            require(inventory(directory, exclude_record=False) == snapshot['files'], 'bound partial cell changed')
            return
        require(verify_file(snapshot['record']) and verify_file(snapshot['integrity']) and inventory(directory) == snapshot['files'], 'bound raw reference cell changed')

    def stage_registration(self, stage):
        names = {'tune-cpu': 'tuning-registration.json', 'aa': 'aa-registration.json', 'collect': 'comparison-registration.json'}
        path = self.out / names[stage]
        value = read_bound(path)
        require(value['registration_sha256'] == self.registration_sha, 'stage belongs to another registration')
        if stage == 'aa':
            require(verify_file(value['selection']) and verify_file(value['selection_integrity']), 'bound selection changed')
            for snapshot in value['raw_tuner_manifest'].values():
                self.verify_snapshot(snapshot)
        elif stage == 'collect':
            require(all(verify_file(value[key]) for key in ('selection', 'aa_binding', 'aa_binding_integrity')), 'comparison prerequisite changed')
            aa = read_bound(value['aa_binding']['path'])
            require(verify_file(aa['aa_registration']), 'A/A registration changed')
            self.stage_registration('aa')
            for snapshot in aa['records'].values():
                self.verify_snapshot(snapshot)
        return sha(path)

    def aa_registration_value(self, selected):
        return {'registration_sha256': self.registration_sha, 'selection': fingerprint(self.out / 'selection.json'), 'selection_integrity': fingerprint(self.out / 'selection-integrity.json'), 'raw_tuner_manifest': selected['raw_tuner_manifest']}

    def comparison_value(self):
        return {'registration_sha256': self.registration_sha, 'selection': fingerprint(self.out / 'selection.json'), 'aa_binding': fingerprint(self.out / 'aa-binding.json'), 'aa_binding_integrity': fingerprint(self.out / 'aa-binding-integrity.json'), 'round_order': PAIRED_ORDER}

    def aa(self):
        selected = self.selection()
        self.same_bound('aa-registration.json', self.aa_registration_value(selected))
        self.schedule('aa', self.aa_jobs(selected))
        self.same_bound('aa-binding.json', self.aa_value(selected))

    def aa_value(self, selected):
        require(read_bound(self.out / 'aa-registration.json') == self.aa_registration_value(selected), 'A/A registration/selection differs')
        return {'schema': 'mesh-onnx.fresh-heldout-aa-binding.v1', 'registration_sha256': self.registration_sha,
                'selection': fingerprint(self.out / 'selection.json'), 'aa_registration': fingerprint(self.out / 'aa-registration.json'),
                'records': {str(cell_path(self.out, wanted).relative_to(self.out)): self.snapshot(wanted) for wanted in self.aa_jobs(selected)},
                'gallery': 'minilm-l12/b4-s{sequence_length}, both selected-CPU A/A processes, every changed snapshot; missing/invalid gallery remains UNPROVEN'}

    def collect(self):
        selected = self.selection()
        require(read_bound(self.out / 'aa-binding.json') == self.aa_value(selected), 'A/A/gallery manifest changed before candidate evaluation')
        self.same_bound('comparison-registration.json', self.comparison_value())
        jobs = [request('collect', task, case, device, repeat, selected['models'][task]['cpu_threads'] if device == 'cpu' else 4)
                for repeat, order in enumerate(PAIRED_ORDER, 1) for task in MODEL_IDS for case in self.plan['cases'][task]['cases'] for device in order]
        self.schedule('collect', jobs)

    def usable_native(self, stage, task, case, device, repeat, threads):
        try:
            row = self.verify_cell(request(stage, task, case, device, repeat, threads))
            return row['raw_native'] if row and row['recomputed_configuration_valid'] else None
        except PartialCheckpoint:
            return None

    def quality(self, selected, task, case, native):
        if native is None:
            return {'verdict': 'UNPROVEN', 'reason': 'candidate native output/configuration missing or invalid', 'decision_signature': None, 'snapshot_decisions': []}
        threads = selected['models'][task]['cpu_threads']
        reference, repeat = [self.usable_native('aa', task, case, 'cpu', index, threads) for index in (1, 2)]
        gallery = None
        if task == 'minilm-l12' and case['batch'] == 1:
            gallery_case = next(row for row in self.plan['cases'][task]['cases'] if row['batch'] == 4 and row['sequence_length'] == case['sequence_length'])
            gallery = (*[self.usable_native('aa', task, gallery_case, 'cpu', index, threads) for index in (1, 2)], read(gallery_case['tensor_bundle']))
        return quality_adapter.compare(self.plan['cases'][task]['kind'], reference, repeat, native, read(case['tensor_bundle']), self.checker, gallery)

    def report(self):
        guard(self.plan)
        selected = self.selection()
        aa_binding = read_bound(self.out / 'aa-binding.json')
        require(aa_binding == self.aa_value(selected), 'A/A/gallery binding changed during report')
        if (self.out / 'comparison-registration.json').exists():
            require(read_bound(self.out / 'comparison-registration.json') == self.comparison_value(), 'comparison registration changed during report')
        models, qualities, all_rows, statuses = {}, [], {}, []
        for task in MODEL_IDS:
            entries = {}
            for case in self.plan['cases'][task]['cases']:
                by_device, cell_quality = {}, []
                for device in ('cpu', 'ane'):
                    rows = []
                    for repeat in range(1, 7):
                        threads = selected['models'][task]['cpu_threads'] if device == 'cpu' else 4
                        wanted = request('collect', task, case, device, repeat, threads)
                        try:
                            row = self.verify_cell(wanted)
                        except PartialCheckpoint as error:
                            row = None
                            statuses.append({'requested': wanted, 'status': 'PARTIAL', 'error': str(error)})
                        else:
                            statuses.append({'requested': wanted, 'status': row['status'] if row else 'PENDING', 'error': row.get('error') if row else 'cell not yet attempted', 'configuration_errors': row.get('configuration_errors') if row else []})
                        rows.append(row)
                        native = row['raw_native'] if row and row['recomputed_configuration_valid'] else None
                        current_quality = self.quality(selected, task, case, native)
                        cell_quality.append({'device': device, 'round': repeat, **current_quality})
                        raw_samples = row['raw_native'].get('samples_ms') if row and isinstance(row.get('raw_native'), dict) else None
                        statuses[-1].update(observed_warm_median_ms=statistics.median(raw_samples) if valid_samples(raw_samples) else None, quality=current_quality['verdict'])
                        qualities.append(current_quality) if task == 'minilm-l12' else None
                    by_device[device] = metrics(rows)
                    all_rows[task, case['case'], device] = rows
                aa_quality = [self.quality(selected, task, case, self.usable_native('aa', task, case, 'cpu', index, selected['models'][task]['cpu_threads'])) for index in (1, 2)]
                if task == 'minilm-l12':
                    qualities.extend(aa_quality)
                left, right = (by_device[device]['round_medians_ms'] for device in ('cpu', 'ane'))
                observed_ratio = statistics.median(left) / statistics.median(right) if all(value is not None for value in left + right) else None
                valid = selected['models'][task]['selection_valid'] and all(value['all_configurations_valid'] for value in by_device.values())
                entries[case['case']] = {'devices': by_device, 'observed_cpu_over_ane': observed_ratio,
                    'configuration_qualified_ratio': observed_ratio if valid else None, 'ratio_status': 'BOUND_GRAPH_TIMINGS' if valid else 'UNPROVEN',
                    'quality': self.checker.combine([row['verdict'] for row in cell_quality + aa_quality]), 'cell_quality': cell_quality, 'aa_quality': aa_quality}
            ratios = [row['observed_cpu_over_ane'] for row in entries.values()]
            model_valid = all(row['ratio_status'] == 'BOUND_GRAPH_TIMINGS' for row in entries.values())
            models[task] = {'cases': entries, 'observed_equal_case_geomean_cpu_over_ane': geomean(ratios) if all(value is not None for value in ratios) else None,
                'configuration_qualified_ratio': geomean(ratios) if model_valid else None, 'ratio_status': 'BOUND_GRAPH_TIMINGS' if model_valid else 'UNPROVEN',
                'quality': self.checker.combine([row['quality'] for row in entries.values()]), 'selection_valid': selected['models'][task]['selection_valid']}
        cross = quality_adapter.cross_case(qualities, all(row['devices'][device]['complete'] for row in models['minilm-l12']['cases'].values() for device in ('cpu', 'ane')))
        models['minilm-l12']['quality'] = self.checker.combine([models['minilm-l12']['quality'], cross['verdict']])
        supplemental_cells = []
        for stage, jobs in (('tune-cpu', self.tune_jobs()), ('aa', self.aa_jobs(selected))):
            for wanted in jobs:
                case = next(row for row in self.plan['cases'][wanted['task']]['cases'] if row['case'] == wanted['case'])
                try:
                    row = self.verify_cell(wanted)
                except PartialCheckpoint as error:
                    row = None
                    status, exact_error = 'PARTIAL', str(error)
                else:
                    status, exact_error = (row['status'], row.get('error')) if row else ('PENDING', 'cell not yet attempted')
                native = row['raw_native'] if row and row['recomputed_configuration_valid'] else None
                outcome = self.quality(selected, wanted['task'], case, native)
                samples = row['raw_native'].get('samples_ms') if row and isinstance(row.get('raw_native'), dict) else None
                supplemental_cells.append({'requested': wanted, 'status': status, 'error': exact_error,
                    'configuration_errors': row['configuration_errors'] if row else [],
                    'observed_warm_median_ms': statistics.median(samples) if valid_samples(samples) else None,
                    'quality': outcome})
        bootstrap = bootstrap_intervals(models, self.plan['bootstrap'])
        ratios = [models[task]['observed_equal_case_geomean_cpu_over_ane'] for task in MODEL_IDS]
        report = {'schema': 'mesh-onnx.fresh-heldout-graph-summary.v1', 'registration_sha256': self.registration_sha,
            'selection': selected, 'aa_binding': fingerprint(self.out / 'aa-binding.json'), 'models': models,
            'observed_equal_model_geomean_cpu_over_ane': geomean(ratios) if all(value is not None for value in ratios) else None,
            'configuration_qualified_ratio': geomean(ratios) if all(row['ratio_status'] == 'BOUND_GRAPH_TIMINGS' for row in models.values()) else None,
            'bootstrap': bootstrap, 'quality': self.checker.combine([row['quality'] for row in models.values()]), 'minilm_cross_case': cross,
            'cells': statuses, 'tuning_and_aa_cells': supplemental_cells, 'limits': self.plan['limits'], 'experiment_rule': EXPERIMENT_RULE,
            'include_in_primary_six_model_aggregate': False, 'hardware_attribution': 'UNPROVEN', 'qualified_speed_claim': 'UNPROVEN', 'goal_complete': False}
        path = self.out / 'reports' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        write_bound(path / 'summary.json', report)
        (path / 'summary.md').write_text(markdown(report))
        write_new(path / 'markdown-integrity.json', {'sha256': sha(path / 'summary.md')})
        print(markdown(report), flush=True)
        return report


def geomean(values):
    return math.exp(statistics.mean(math.log(value) for value in values))


def metrics(rows):
    timed = [row for row in rows if row and isinstance(row.get('raw_native'), dict) and valid_samples(row['raw_native'].get('samples_ms'))]
    medians = [statistics.median(row['raw_native']['samples_ms']) if row and isinstance(row.get('raw_native'), dict) and valid_samples(row['raw_native'].get('samples_ms')) else None for row in rows]
    startup = [{'round': row['requested']['round'], 'plugin_cache_empty_before': row['plugin_cache_empty_before'],
                'load_plus_first_ms': row['raw_native']['load_ms'] + row['raw_native']['warmup_ms'][0]} for row in timed if type(row['raw_native'].get('load_ms')) in (int, float) and row['raw_native'].get('warmup_ms')]
    keys = ('attempted_calls', 'nonfinite_retries', 'finite_recoveries', 'nonfinite_cpu_retry_results', 'cpu_routed_calls')
    telemetry, missing = {}, []
    for key in keys:
        values = [row['raw_native'].get('execution_info', {}).get(key) if key == 'attempted_calls' else row['raw_native'].get('execution_info', {}).get('finite_guard', {}).get(key) for row in timed]
        if len(values) != len(rows) or not all(type(value) is int and value >= 0 for value in values):
            telemetry[key] = None
            missing.append(key)
        else:
            telemetry[key] = sum(values)
    starts = lambda empty: [row['load_plus_first_ms'] for row in startup if row['plugin_cache_empty_before'] is empty]
    return {'complete': len(rows) == 6 and len(timed) == 6, 'measured_processes': len(timed),
            'all_configurations_valid': len(rows) == 6 and all(row and row['recomputed_configuration_valid'] for row in rows),
            'round_medians_ms': medians, 'warm_median_ms': statistics.median([value for value in medians if value is not None]) if timed else None,
            'load_plus_first': startup, 'first_plugin_empty_load_plus_first_ms': starts(True)[0] if starts(True) else None,
            'plugin_nonempty_load_plus_first_median_ms': statistics.median(starts(False)) if starts(False) else None,
            'execution_info_totals': telemetry, 'missing_counter_fields': missing,
            'counter_scope': 'All Graph calls in retained fresh processes, warmups plus timed calls; not device time. Missing counts UNPROVEN, never zero-filled.'}


def valid_samples(values):
    return isinstance(values, list) and len(values) == 5 and all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in values)


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_intervals(models, settings):
    rng = random.Random(settings['seed'])
    case_draws = {(task, name): [] for task in MODEL_IDS for name in models[task]['cases']}
    model_draws, suite = {task: [] for task in MODEL_IDS}, []
    for _ in range(settings['draws']):
        indices = [rng.randrange(6) for _ in range(6)]
        model_values = []
        for task in MODEL_IDS:
            values = []
            for name, case in models[task]['cases'].items():
                left, right = (case['devices'][device]['round_medians_ms'] for device in ('cpu', 'ane'))
                if not all(value is not None for value in left + right):
                    continue
                ratio = statistics.median(left[index] for index in indices) / statistics.median(right[index] for index in indices)
                case_draws[task, name].append(ratio)
                values.append(ratio)
            if len(values) == len(models[task]['cases']):
                value = geomean(values)
                model_draws[task].append(value)
                model_values.append(value)
        if len(model_values) == len(MODEL_IDS):
            suite.append(geomean(model_values))
    interval = lambda values: [percentile(values, .025), percentile(values, .975)] if values else None
    return {'paired_round_common_indices': True, 'settings': settings,
            'cases': {task + '/' + name: interval(values) for (task, name), values in case_draws.items()},
            'models': {task: interval(values) for task, values in model_draws.items()}, 'supplement_suite': interval(suite)}


def markdown(report):
    fmt = lambda value: 'UNPROVEN' if value is None else f'{value:.4f}' if isinstance(value, float) else str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['# Fresh held-out graph-only supplement', '', *report['limits'], '',
             '| Supplement metric | Result |', '|---|---|',
             f"| Observed equal-model CPU/ANE ratio | {fmt(report['observed_equal_model_geomean_cpu_over_ane'])} |",
             f"| Common paired-round interval | {report['bootstrap']['supplement_suite']} |",
             f"| Configuration-qualified ratio | {fmt(report['configuration_qualified_ratio'])} |",
             f"| Fixture quality | {report['quality']} |", '| Qualified speed / hardware attribution | UNPROVEN / UNPROVEN |',
             '| Primary aggregate inclusion / goal complete | False / False |', '',
             '| Model | Observed CPU/ANE ratio | Paired interval | Selection / ratio status | Fixture quality |', '|---|---:|---|---|---|']
    for task, model in report['models'].items():
        lines.append(f"| {task} | {fmt(model['observed_equal_case_geomean_cpu_over_ane'])} | {report['bootstrap']['models'][task]} | {model['selection_valid']} / {model['ratio_status']} | {model['quality']} |")
    lines += ['', '| Model/case | CPU warm median ms | Default ANE warm median ms | Observed ratio | Paired interval | Quality |', '|---|---:|---:|---:|---|---|']
    for task, model in report['models'].items():
        for name, case in model['cases'].items():
            lines.append(f"| {task}/{name} | {fmt(case['devices']['cpu']['warm_median_ms'])} | {fmt(case['devices']['ane']['warm_median_ms'])} | {fmt(case['observed_cpu_over_ane'])} | {report['bootstrap']['cases'][task + '/' + name]} | {case['quality']} |")
    lines += ['', '| Model/case/device | Measured processes | First plugin-empty load+first ms | Plugin-nonempty load+first median ms | Attempted / CPU routes / retries / recoveries |', '|---|---:|---:|---:|---|']
    for task, model in report['models'].items():
        for name, case in model['cases'].items():
            for device, row in case['devices'].items():
                counts = row['execution_info_totals']
                lines.append(f"| {task}/{name}/{device} | {row['measured_processes']} | {fmt(row['first_plugin_empty_load_plus_first_ms'])} | {fmt(row['plugin_nonempty_load_plus_first_median_ms'])} | " + ' / '.join(fmt(counts[key]) for key in ('attempted_calls', 'cpu_routed_calls', 'nonfinite_retries', 'finite_recoveries')) + ' |')
    lines += ['', '| Tuning / A/A process | CPU workers | Observed warm median ms | Quality | Timing/configuration status and exact error |', '|---|---:|---:|---|---|']
    for row in report['tuning_and_aa_cells']:
        wanted = row['requested']
        lines.append(f"| {wanted['stage']}/{wanted['task']}/{wanted['case']}/r{wanted['round']} | {wanted['cpu_threads']} | {fmt(row['observed_warm_median_ms'])} | {row['quality']['verdict']} | {row['status']}; {fmt(row['error'])}; {fmt(row['configuration_errors'])} |")
    lines += ['', '| Retained comparison process | CPU workers | Observed warm median ms | Quality | Timing status | Exact error / configuration errors |', '|---|---:|---:|---|---|---|']
    for row in report['cells']:
        wanted = row['requested']
        lines.append(f"| {wanted['task']}/{wanted['case']}/r{wanted['round']}-{wanted['device']} | {wanted['cpu_threads']} | {fmt(row['observed_warm_median_ms'])} | {row['quality']} | {row['status']} | {fmt(row.get('error'))}; {fmt(row.get('configuration_errors'))} |")
    lines += ['', EXPERIMENT_RULE, '']
    return '\n'.join(lines) + '\n'


def parser():
    repo = next((path for path in Path(__file__).resolve().parents if (path / 'Cargo.toml').is_file() and (path / 'src/execution.rs').is_file()), Path.cwd())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('register', 'tune-cpu', 'aa', 'collect', 'report'), required=True)
    p.add_argument('--repo', type=Path, default=repo)
    p.add_argument('--runtime-run', type=Path, default=repo / 'build/zero-touch-ane/registered-v14-default')
    p.add_argument('--heldout-root', type=Path, default=repo / 'build/zero-touch-ane/heldout-v14')
    p.add_argument('--build-binding', type=Path, default=repo / 'build/zero-touch-ane/v14-build-binding.json')
    p.add_argument('--binary', type=Path, default=repo / 'target/release/examples/graph_bench')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--timeout', type=float, default=900)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error('timeout must be finite and positive')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))
    with exclusive(args.runtime_run, args.out):
        if args.stage == 'register':
            register(args)
        else:
            runner = Runner(args.out, args.resume)
            require(Path(runner.plan['runtime_run']) == args.runtime_run.resolve(), 'runtime lock target differs from registered source')
            getattr(runner, {'tune-cpu': 'tune', 'aa': 'aa', 'collect': 'collect', 'report': 'report'}[args.stage])()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        raise SystemExit(1)
