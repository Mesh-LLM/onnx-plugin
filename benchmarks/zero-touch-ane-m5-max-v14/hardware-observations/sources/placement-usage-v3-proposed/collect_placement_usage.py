#!/usr/bin/env python3
"""Prospective evidence-only register -> collect -> report; originals stay sealed.

This launches only the separately built compute-plan inspector, never inference,
timing, a compiler or a recorder. All inspector outcomes are excluded from speed.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from placement_usage_assessment import placement_assessment, LIMITS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[1]
RUNTIME = ROOT / 'registered-v14-default'
PRIMARY = ROOT / 'v14-native-evidence'
EXPERIMENT_RULE = 'In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never "skipped because of quality".'
STATIC_RULE = 'Keep every frozen nonhardware qualified_checks predicate; replace only the old conflated unknown-device safety predicate with validated nil-usage/known-enum/no-preferred-GPU/configuration checks. Original strict verdicts remain visible. Physical matched CPU-zero/ANE-positive and gated activity, quality, performance, routing completeness and goal completion are separate requirements.'


class ProvenanceError(RuntimeError):
    pass


class PartialAttempt(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ProvenanceError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def value_sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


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


def inventory(root, excluded=()):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), 'missing/symlinked inventory root: ' + str(root))
    result = {}
    for path in sorted(root.rglob('*')):
        require(not path.is_symlink(), 'unsupported symlink in exact inventory: ' + str(path))
        relative = path.relative_to(root).as_posix()
        if path.is_file() and relative not in excluded:
            result[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    return result


def compiled_models(root):
    candidates = sorted(path for path in root.rglob('*.mlmodelc') if path.is_dir())
    # Match Swift's skipDescendants behavior, without silently accepting nesting.
    return sorted(path.relative_to(root).as_posix() for path in candidates
                  if not any(other != path and other in path.parents for other in candidates))


def import_bound(item, name):
    require(fingerprint(item['path']) == item, 'helper changed before import: ' + item['path'])
    path = Path(item['path'])
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def environment():
    keys = ('PATH', 'HOME', 'TMPDIR', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'LC_CTYPE',
            'DYLD_LIBRARY_PATH', 'DYLD_FALLBACK_LIBRARY_PATH', 'ORT_DYLIB_PATH')
    return {key: os.environ[key] for key in keys if key in os.environ}


@contextmanager
def locked(runtime, out):
    streams = []
    try:
        for path in sorted({runtime / '.runner.lock', out / '.runner.lock'}):
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open('a'); streams.append(stream)
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ProvenanceError('another native/evidence owner holds ' + str(path)) from error
        yield
    finally:
        for stream in reversed(streams):
            stream.close()


def refuse_active_work(owner, inspector):
    owner.refuse_active_work()  # Exact frozen parser of executable/script owners.
    # Also detect an orphaned plan inspector, which the earlier parser predates.
    listing = subprocess.check_output(['ps', '-axo', 'pid=,args='], text=True, timeout=10)
    for line in listing.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2 or int(fields[0]) == os.getpid():
            continue
        try:
            command = shlex.split(fields[1])
        except ValueError:
            continue
        if command and Path(command[0]).name == Path(inspector).name:
            raise ProvenanceError('another compute-plan inspector is live: ' + line.strip())


def verify_original_checkpoint(directory, registration_sha, expected_kind, task, case, device):
    record = read_bound(directory / 'checkpoint.json')
    require(record['registration_sha256'] == registration_sha and record['status'] == 'COMPLETE',
            'original checkpoint incomplete or belongs to another registration: ' + str(directory))
    wanted = record['requested']
    require(wanted['kind'] == expected_kind and wanted['binding']['task'] == task and
            wanted['binding']['case'] == case and wanted['binding']['device'] == device,
            'original checkpoint task/case/device differs: ' + str(directory))
    require(all(record['integrity'][side]['valid'] is True for side in ('before', 'after')),
            'original checkpoint integrity failed: ' + str(directory))
    require(inventory(directory, ('checkpoint.json', 'checkpoint-integrity.json')) == record['files'],
            'original checkpoint artifact inventory changed: ' + str(directory))
    return record


def build_identity(args, repository):
    binding = read(args.build_binding)
    require(binding.get('source_unchanged') is True and binding.get('returncode') == 0 and
            binding.get('source_sha256') == sha(args.inspector_source) and
            binding.get('binary_sha256') == sha(args.inspector) and
            binding.get('log_sha256') == sha(args.build_log),
            'inspector source/build/binary/log binding is incomplete or differs')
    command = binding.get('command', [])
    require(isinstance(command, list) and all(isinstance(part, str) for part in command) and '-o' in command,
            'inspector compiler command missing')
    resolve = lambda value: (repository / value).resolve()
    require(any(resolve(part) == args.inspector_source.resolve() for part in command if part.endswith('.swift')) and
            resolve(command[command.index('-o') + 1]) == args.inspector.resolve(), 'inspector build command source/output differs')
    return {name: fingerprint(getattr(args, name)) for name in ('inspector', 'inspector_source', 'build_binding', 'build_log')}


class Collection:
    def __init__(self, args, registration):
        self.args, self.registration = args, registration
        self.out = args.out.resolve()
        self.runtime, self.primary = Path(registration['runtime_run']), Path(registration['primary'])
        self.core = import_bound(registration['helpers']['core'], 'placement_usage_frozen_core')
        self.bench = import_bound(registration['helpers']['benchmark'], 'placement_usage_frozen_benchmark')
        self.provider = import_bound(registration['helpers']['provider'], 'placement_usage_frozen_provider')
        self.owner = import_bound(registration['helpers']['owner'], 'placement_usage_frozen_owner')
        self.bench.REPO = Path(registration['repository'])
        self.plan = self.bench.load_plan(self.runtime)
        require(args.timeout == registration['timeout_seconds'], 'registered timeout differs')
        for field in ('inspector', 'inspector_source', 'build_binding', 'build_log'):
            require(str(getattr(args, field).resolve()) == registration['tools'][field]['path'], 'registered tool argument differs: ' + field)
        require(str(args.runtime_run.resolve()) == str(self.runtime) and str(args.primary.resolve()) == str(self.primary)
                and str(args.primary_summary.resolve()) == registration['original_summary']['path'], 'registered source arguments differ')

    def global_guard(self, full=False):
        require(read_bound(self.out / 'collection-plan.json') == self.registration, 'reassessment registration changed')
        require(environment() == self.registration['environment'] and sys.version == self.registration['python_version'] and
                fingerprint(sys.executable) == self.registration['tools']['python'], 'registered interpreter/environment changed')
        for item in self.registration['fingerprints']:
            require(fingerprint(item['path']) == item, 'registered metadata/helper/tool changed: ' + item['path'])
        state = self.bench.guard(self.plan, self.runtime, full=full, live_sources=True)
        require(state['valid'], 'runtime source/binary/input binding changed: ' + '; '.join(state['failures']))
        return state

    def case_guard(self, case):
        self.global_guard()
        states = {}
        for kind, entry in case['originals'].items():
            observed = inventory(Path(entry['directory']))
            require(observed == entry['files'], 'original full inventory changed: ' + entry['directory'])
            states[kind] = value_sha(observed)
        root = Path(case['compiled_root'])
        paths = compiled_models(root)
        require(paths == case['compiled_model_paths'], 'compiled model path inventory changed')
        # All compiled files are already included in the ANE diagnostic inventory.
        return {'valid': True, 'original_inventory_sha256': states,
                'compiled_root': str(root), 'compiled_model_paths': paths,
                'compiled_files_sha256': case['compiled_files_sha256']}

    def assessment(self, raw, case):
        oldraw = read(Path(case['originals']['placement']['directory']) / 'placement.json')
        cpu_counts, _, _ = self.provider.providers(Path(case['originals']['cpu']['directory']) / 'ort')
        return placement_assessment(raw, oldraw, Path(case['originals']['ane']['directory']) / 'ort', cpu_counts,
            joiner=lambda value, root, counts: self.core.join_placement(self.provider, root, value, counts),
            qualified_checks=self.core.qualified_checks, selected_valid=case['selected_threads_valid'])

    def checkpoint(self, case):
        directory = self.out / 'inspections' / case['task'] / case['case']['case']
        if not (directory / 'checkpoint.json').is_file() or not (directory / 'checkpoint-integrity.json').is_file():
            raise PartialAttempt('partial inspection retained; use a fresh output, never retry: ' + str(directory))
        record = read_bound(directory / 'checkpoint.json')
        require(record['registration_sha256'] == value_sha(self.registration) and record['case_binding'] == case,
                'inspection checkpoint binding changed')
        require(record['files'] == inventory(directory, ('checkpoint.json', 'checkpoint-integrity.json')),
                'inspection checkpoint artifacts changed')
        return record

    def collect_case(self, case):
        directory = self.out / 'inspections' / case['task'] / case['case']['case']
        if directory.exists():
            require(self.args.resume, 'existing inspection requires --resume')
            return self.checkpoint(case)  # Completed failures are never retried.
        before = self.case_guard(case)
        refuse_active_work(self.owner, self.registration['tools']['inspector']['path'])
        directory.mkdir(parents=True)
        record = {'schema': 'mesh-onnx.placement-usage-checkpoint.v1', 'status': 'FAILED',
                  'registration_sha256': value_sha(self.registration), 'case_binding': case,
                  'integrity': {'before': before}, 'commands': [], 'errors': [],
                  'timings_excluded_from_speed': True}
        interrupted, changed = None, None
        started = time.monotonic()
        try:
            self.core.run_owned([self.registration['tools']['inspector']['path'], case['compiled_root']],
                directory, 'inspector', dict(self.registration['environment'], ONNX_ANE_CACHE_DIR=case['original_cache_directory']),
                Path(self.registration['repository']), self.registration['timeout_seconds'], record['commands'],
                stdout=directory / 'placement-usage.json')
            record['assessment'] = self.assessment(read(directory / 'placement-usage.json'), case)
            if record['assessment']['model_paths'] != case['compiled_model_paths']:
                raise ValueError('inspector model paths differ from compiled root')
            record['status'] = 'COMPLETE'
        except BaseException as error:
            record['errors'].append(type(error).__name__ + ': ' + str(error))
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                interrupted = error
            if isinstance(error, ProvenanceError):
                changed = error
        finally:
            record['inspector_elapsed_ms'] = (time.monotonic() - started) * 1000
            try:
                record['integrity']['after'] = self.case_guard(case)
            except Exception as error:
                record['status'] = 'FAILED'
                record['errors'].append(type(error).__name__ + ': ' + str(error))
                changed = error
            record['files'] = inventory(directory, ('checkpoint.json', 'checkpoint-integrity.json'))
            write_bound(directory / 'checkpoint.json', record)
        if interrupted is not None:
            raise interrupted
        if changed is not None:
            raise ProvenanceError('provenance changed; further inspection stopped: ' + str(changed))
        return record


def register(args):
    out, runtime, primary = args.out.resolve(), args.runtime_run.resolve(), args.primary.resolve()
    require(not any((out / name).exists() for name in ('collection-plan.json', 'collection-plan-integrity.json', 'inspections', 'reports')),
            'existing or partial reassessment preserved; use --resume with complete registration, or a fresh output')
    require(not out.is_relative_to(runtime / 'source') and not out.is_relative_to(runtime / 'cache') and
            not out.is_relative_to(primary), 'reassessment output must be outside original source/cache/evidence')
    plan = read(runtime / 'plan.json')
    provenance = read(HERE / 'source-provenance.json')
    require(plan['source_sha256'] == provenance['runtime_source_sha256'] and
            sha(runtime / 'plan.json') == provenance['original_plan_sha256'], 'reviewed original runtime/plan identity differs')
    for relative, digest in provenance['references'].items():
        require(sha(Path(plan['repository']) / relative) == digest, 'reviewed source reference differs: ' + relative)
    require(sha(args.inspector_source) == provenance['references']['build/zero-touch-ane/coreml_placement_usage.swift'] and
            sha(args.inspector) == provenance['root_built_inspector_sha256'] and
            sha(args.owner_guard) == provenance['references']['build/zero-touch-ane/heldout-v14/proposed/scripts/benchmark_fresh_heldout_graphs.py'],
            'reviewed inspector or actual-owner guard identity differs')
    core_path = runtime / 'source/scripts/collect_default_ane_evidence.py'
    benchmark_path = runtime / 'source/scripts/benchmark_zero_touch.py'
    provider_path = runtime / 'source/scripts/collect_models_evidence.py'
    for path in (core_path, benchmark_path, provider_path):
        require(sha(path) == plan['source_files_sha256']['scripts/' + path.name], 'frozen evidence helper differs')
    helpers = {'core': fingerprint(core_path), 'benchmark': fingerprint(benchmark_path), 'provider': fingerprint(provider_path),
               'owner': fingerprint(args.owner_guard)}
    core = import_bound(helpers['core'], 'placement_usage_register_core')
    bench = import_bound(helpers['benchmark'], 'placement_usage_register_benchmark')
    bench.REPO = Path(plan['repository'])
    require(bench.load_plan(runtime) == plan, 'base plan differs from frozen runner')
    state = bench.guard(plan, runtime, full=True, live_sources=True)
    require(state['valid'], 'runtime registration invalid before reassessment')
    original_registration = read(primary / 'collection-plan.json')
    require(original_registration['plan_sha256'] == sha(runtime / 'plan.json') and
            original_registration['source_sha256'] == plan['source_sha256'], 'original collection belongs to another runtime')
    original_sha = core.value_sha(original_registration)
    summary = read(args.primary_summary)
    require(summary['schema'] == 'mesh-onnx.default-ane-evidence-summary.v1' and
            summary['registration_sha256'] == original_sha and summary['plan_sha256'] == sha(runtime / 'plan.json') and
            summary['integrity_after']['valid'] is True, 'terminal original summary invalid or unbound')
    require(args.primary_summary.resolve().parent == primary and args.primary_summary.name == 'summary-attempt-0002.json',
            'this reassessment binds the retained original terminal summary-attempt-0002.json')
    cases, expected_keys = [], {(task, case['case']) for task, values in plan['cases'].items() for case in values}
    require({(row['task'], row['case']) for row in summary['rows']} == expected_keys and
            len(summary['rows']) == len(expected_keys) == 22, 'original fixed case coverage differs')
    selected = core.read(runtime / 'thread-selection.json')
    require(sha(runtime / 'thread-selection.json') == read(runtime / 'thread-selection-integrity.json')['sha256'] and
            selected['plan_sha256'] == sha(runtime / 'plan.json'), 'CPU thread selection differs')
    for task, values in plan['cases'].items():
        for case in values:
            originals, records = {}, {}
            for key, kind, device in (('cpu', 'diagnostics', 'cpu'), ('ane', 'diagnostics', 'ane'), ('placement', 'placement', 'ane')):
                directory = primary / kind / task / case['case'] / device
                record = verify_original_checkpoint(directory, original_sha, kind, task, case, device)
                records[key] = record
                originals[key] = {'directory': str(directory), 'checkpoint': fingerprint(directory / 'checkpoint.json'),
                                  'files': inventory(directory)}
            dependencies = {device: originals[device]['checkpoint']['sha256'] for device in ('cpu', 'ane')}
            require(records['placement']['requested']['dependencies'] == dependencies, 'original placement diagnostic join differs')
            for device in ('cpu', 'ane'):
                binding = records[device]['requested']['binding']
                expected_threads = selected['models'][task]['cpu']['cpu_threads'] if device == 'cpu' else 4
                require(binding['cpu_threads'] == original_registration['selected_threads'][task][device] == expected_threads and
                        binding['source_sha256'] == plan['source_sha256'] and binding['plan_sha256'] == sha(runtime / 'plan.json'),
                        'original diagnostic worker/source/plan binding differs')
            require(read(Path(originals['placement']['directory']) / 'placement-summary.json') == records['placement']['details'],
                    'old placement details/raw summary differ')
            root = Path(originals['ane']['directory']) / 'ort/models'
            oldraw = read(Path(originals['placement']['directory']) / 'placement.json')
            paths = compiled_models(root)
            require(sorted(model['model'] for model in oldraw['models']) == paths and len(paths) == len(oldraw['models']),
                    'old inspector model set does not equal exact compiled-model inventory')
            compiled = {name[len('ort/models/'):]: item for name, item in originals['ane']['files'].items() if name.startswith('ort/models/')}
            cases.append({'task': task, 'case': case, 'originals': originals,
                          'compiled_root': str(root), 'compiled_model_paths': paths,
                          'compiled_files_sha256': value_sha(compiled), 'original_cache_directory': records['ane']['requested']['binding']['cache_directory'],
                          'selected_threads_valid': selected['models'][task]['cpu']['selection_valid'] is True})
    tools = build_identity(args, Path(plan['repository']))
    tools['python'] = fingerprint(sys.executable)
    # Bind the active-owner parser and its import dependencies, without running it.
    own_sources = [fingerprint(path) for path in sorted(HERE.iterdir()) if path.is_file()]
    owner_sources = [fingerprint(path) for path in sorted(args.owner_guard.resolve().parent.glob('*.py'))]
    references = [fingerprint(primary / 'collection-plan.json'), fingerprint(args.primary_summary),
                  fingerprint(runtime / 'plan.json'), fingerprint(runtime / 'plan-integrity.json'),
                  fingerprint(runtime / 'thread-selection.json'), fingerprint(runtime / 'thread-selection-integrity.json')]
    registration = {'schema': 'mesh-onnx.placement-usage-registration.v1', 'registered_utc': datetime.now(timezone.utc).isoformat(),
                    'repository': plan['repository'], 'runtime_run': str(runtime), 'primary': str(primary),
                    'plan_sha256': sha(runtime / 'plan.json'), 'source_sha256': plan['source_sha256'],
                    'original_registration_sha256': sha(primary / 'collection-plan.json'),
                    'original_summary': fingerprint(args.primary_summary), 'helpers': helpers, 'tools': tools,
                    'fingerprints': references + own_sources + owner_sources + list(helpers.values()) + list(tools.values()),
                    'environment': environment(), 'python_version': sys.version, 'timeout_seconds': args.timeout,
                    'cases': cases, 'method': STATIC_RULE, 'limits': LIMITS,
                    'hardware_evidence': 'UNPROVEN', 'speed_claim': 'UNPROVEN', 'goal_complete': False,
                    'experiment_rule': EXPERIMENT_RULE}
    write_bound(out / 'collection-plan.json', registration)
    return Collection(args, registration)


def report(collection):
    collection.global_guard(full=True)
    rows = []
    for case in collection.registration['cases']:
        directory = collection.out / 'inspections' / case['task'] / case['case']['case']
        row = {'task': case['task'], 'case': case['case']['case'], 'assessment': {'verdict': 'UNPROVEN'},
               'checkpoint_sha256': None, 'status': 'NOT RUN', 'errors': [], 'original_bindings': case['originals']}
        try:
            collection.case_guard(case)
            if directory.exists():
                record = collection.checkpoint(case)
                row.update(status=record['status'], checkpoint_sha256=sha(directory / 'checkpoint.json'),
                           errors=record.get('errors', []), inspector_elapsed_ms=record.get('inspector_elapsed_ms'))
                if record['status'] == 'COMPLETE':
                    raw = read(directory / 'placement-usage.json')
                    assessment = collection.assessment(raw, case)
                    require(assessment == record['assessment'], 'recomputed placement assessment differs')
                    require(assessment['model_paths'] == case['compiled_model_paths'], 'model paths differ from registration')
                    row['assessment'] = assessment
            else:
                row['errors'].append('inspection was not attempted')
        except PartialAttempt as error:
            row.update(status='UNPROVEN_PARTIAL', errors=[str(error)], retained_files=inventory(directory))
        except ProvenanceError:
            raise  # A changed original, helper or sealed checkpoint stops promotion.
        except Exception as error:
            row.update(status='FAILED', errors=[type(error).__name__ + ': ' + str(error)])
        rows.append(row)
    collection.global_guard(full=True)
    result = {'schema': 'mesh-onnx.placement-usage-summary.v1',
              'placement_evidence': 'BOUND_PARTIAL_PLACEMENT' if len(rows) == 22 and all(row['assessment'].get('verdict') == 'BOUND_PARTIAL_PLACEMENT' for row in rows) else 'UNPROVEN',
              'registration_sha256': sha(collection.out / 'collection-plan.json'),
              'original_registration_sha256': collection.registration['original_registration_sha256'],
              'original_summary_sha256': collection.registration['original_summary']['sha256'],
              'source_sha256': collection.registration['source_sha256'], 'plan_sha256': collection.registration['plan_sha256'],
              'rows': rows, 'limits': LIMITS, 'hardware_evidence': 'UNPROVEN', 'speed_claim': 'UNPROVEN',
              'complete_internal_cpu_fallback_quantification': 'UNPROVEN', 'goal_complete': False,
              'experiment_rule': EXPERIMENT_RULE}
    destination = collection.out / 'reports' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') / 'summary.json'
    write_bound(destination, result)
    lines = ['| Task / case | Inspection | Reassessment | Known plan-preferred CPU / ANE ops in executed partitions | Unassigned plan ops in executed partitions | Original strict static checks |',
             '|---|---|---|---:|---:|---|']
    for row in rows:
        assessment = row['assessment']; counts = assessment.get('executed_available_preferred_counts', {})
        lines.append('| ' + row['task'] + '/' + row['case'] + ' | ' + row['status'] + ' | ' + assessment['verdict'] +
                     ' | ' + str(counts.get('cpu', 'UNPROVEN')) + ' / ' + str(counts.get('ane', 'UNPROVEN')) +
                     ' | ' + str(assessment.get('unassigned_operations', {}).get('executed_total', 'UNPROVEN')) +
                     ' | ' + str(assessment.get('old_strict_static_checks', 'UNPROVEN')).replace('|', '\\|') + ' |')
    lines += ['', 'Known plan preferences, capabilities and unassigned operations are not device time or percentages. Hardware, speed, task quality, complete internal fallback and goal completion remain independently unqualified.', '',
              'Exact checkpoint errors and all original/new bindings: ' + destination.name, '', *LIMITS, '', EXPERIMENT_RULE, '']
    markdown = destination.with_suffix('.md')
    with markdown.open('x') as stream:
        stream.write('\n'.join(lines))
    write_new(markdown.with_name('markdown-integrity.json'), {'sha256': sha(markdown)})
    print(str(destination))
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, choices=('register', 'collect', 'report'))
    p.add_argument('--out', type=Path, default=ROOT / 'v14-placement-usage-evidence')
    p.add_argument('--runtime-run', type=Path, default=RUNTIME)
    p.add_argument('--primary', type=Path, default=PRIMARY)
    p.add_argument('--primary-summary', type=Path, default=PRIMARY / 'summary-attempt-0002.json')
    p.add_argument('--inspector', type=Path, default=ROOT / 'coreml-placement-usage-v3')
    p.add_argument('--inspector-source', type=Path, default=ROOT / 'coreml_placement_usage.swift')
    p.add_argument('--build-binding', type=Path, default=ROOT / 'v14-placement-usage-build-binding-v2.json')
    p.add_argument('--build-log', type=Path, default=ROOT / 'v14-placement-usage-build.log')
    p.add_argument('--owner-guard', type=Path, default=ROOT / 'heldout-v14/proposed/scripts/benchmark_fresh_heldout_graphs.py')
    p.add_argument('--timeout', type=float, default=900)
    p.add_argument('--resume', action='store_true')
    return p


def main():
    args = parser().parse_args()
    require(type(args.timeout) in (int, float) and 0 < args.timeout < float('inf'), 'timeout must be positive and finite')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(SystemExit(128 + signum)))
    with locked(args.runtime_run.resolve(), args.out.resolve()):
        if args.stage == 'register':
            collection = register(args)
            print('Registered evidence-only placement reassessment; no inspection launched')
            return
        collection = Collection(args, read_bound(args.out.resolve() / 'collection-plan.json'))
        collection.global_guard(full=True)
        if args.stage == 'collect':
            for case in collection.registration['cases']:
                try:
                    collection.collect_case(case)
                except PartialAttempt:
                    continue  # Retained partial slot; later independent cases still run.
        report(collection)


if __name__ == '__main__':
    main()
