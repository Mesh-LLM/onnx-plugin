#!/usr/bin/env python3
"""Read-only closure of the registered placement reassessment's inventory gap.

No inspector, model, compiler, recorder or subprocess is launched. The reusable
verifier only rehashes explicit seals and never trusts a stored PASS alone.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = frozenset(('selected_threads_valid', 'cpu_trace_cpu_only', 'executed_coreml_events_present',
    'all_executed_partitions_joined', 'ane_preferred_operations_present', 'no_gpu_or_unexpected_provider', 'compute_units_cpu_and_ane'))
INTEGRITY = frozenset(('usage_schema_valid', 'original_model_and_operation_multisets_preserved',
    'unavailable_usage_is_explicitly_unassigned', 'no_unrecognized_compute_device_enum',
    'strict_frozen_static_check_contract_available', 'assessment_errors_absent', 'unchanged_frozen_static_checks_preserved'))
LIMITS = ['Read-only reassessment closure, not an additional device inspection or inference experiment.',
    'Unavailable usage remains unassigned. Anticipated preferences/capabilities and inventories inside joined partitions do not prove per-operation execution.',
    'Physical hardware evidence, speed, task quality and complete internal CPU time/fallback quantification remain independently UNPROVEN.',
    'Full before/after and local snapshots establish equality at observations, not absence of transient changes. Original artifacts are never rewritten.']


class AuditError(RuntimeError): pass


def require(value, message):
    if not value: raise AuditError(message)


def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
def value_sha(value): return hashlib.sha256(encoded(value)).hexdigest()
def same_json(left, right): return encoded(left) == encoded(right)
def read(path): return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def fingerprint(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def read_bound(path):
    path = Path(path)
    require(sha(path) == read(path.with_name(path.stem + '-integrity.json'))['sha256'], 'bound JSON changed: ' + str(path))
    return read(path)


def write_bound(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream: stream.write(encoded(value))
    with path.with_name(path.stem + '-integrity.json').open('xb') as stream: stream.write(encoded({'sha256': sha(path)}))


def inventory(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), 'missing/symlink inventory root: ' + str(root))
    result = {}
    for path in sorted(root.rglob('*')):
        require(not path.is_symlink(), 'symlink in inventory: ' + str(path))
        if path.is_file(): result[path.relative_to(root).as_posix()] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    return result


def inventory_seal(root):
    return {'path': str(Path(root).resolve()), 'inventory_sha256': value_sha(inventory(root))}


def model_paths(root):
    root = Path(root)
    candidates = sorted(path for path in root.rglob('*.mlmodelc') if path.is_dir())
    return sorted(path.relative_to(root).as_posix() for path in candidates if not any(other != path and other in path.parents for other in candidates))


def environment():
    keys = ('PATH', 'HOME', 'TMPDIR', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'LC_CTYPE', 'DYLD_LIBRARY_PATH', 'DYLD_FALLBACK_LIBRARY_PATH', 'ORT_DYLIB_PATH')
    return {key: os.environ[key] for key in keys if key in os.environ}


def verify_bindings(items):
    for item in items: require(fingerprint(item['path']) == item, 'bound source/tool/summary/checkpoint changed: ' + item['path'])


def expected_cases(collection):
    keys = {(task, case['case']) for task, cases in collection.plan['cases'].items() for case in cases}
    registered = [(case['task'], case['case']['case']) for case in collection.registration['cases']]
    require(len(keys) == len(registered) == 22 and set(registered) == keys, 'exact registered case set differs')
    return keys


def exact_rows(rows, expected):
    require(isinstance(rows, list), 'summary rows missing')
    keys = [(row['task'], row['case']) for row in rows]
    require(len(keys) == len(expected) == 22 and set(keys) == expected, 'missing/duplicate/extra summary case')
    return dict(zip(keys, rows))


def inspection_layout(collection, expected):
    root = collection.out / 'inspections'
    require(root.is_dir(), 'inspection root missing')
    actual = {(task.name, case.name) for task in root.iterdir() if task.is_dir() for case in task.iterdir() if case.is_dir()}
    checkpoints = {tuple(path.relative_to(root).parts[:2]) for path in root.glob('*/*/checkpoint.json')}
    require(actual == checkpoints == expected, 'missing/extra/partial inspection checkpoint directories')
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'symlink in inspections')
        if path.is_file(): require(len(path.relative_to(root).parts) >= 3 and tuple(path.relative_to(root).parts[:2]) in expected, 'unregistered inspection artifact')


def validate_assessment(actual, case):
    require(actual.get('schema') == 'mesh-onnx.placement-usage-assessment.v1', 'assessment schema differs')
    checks = actual.get('revised_static_checks')
    require(isinstance(checks, dict) and set(checks) == STATIC and all(type(value) is bool for value in checks.values()), 'incomplete/nonboolean static assessment checks')
    integrity = actual.get('assessment_integrity_checks')
    require(isinstance(integrity, dict) and set(integrity) == INTEGRITY and all(value is True for value in integrity.values()), 'incomplete/nonboolean/false assessment integrity checks')
    qualification = 'BOUND_PARTIAL_PLACEMENT' if all(checks.values()) else 'UNPROVEN'
    require(actual.get('verdict') == qualification, 'assessment verdict contradicts retained Boolean static gates')
    old = actual.get('old_strict_static_checks')
    require(isinstance(old, dict) and set(old) == STATIC and all(type(value) is bool for value in old.values()), 'old frozen static contract differs')
    require(all(actual['revised_static_checks'][key] is old[key] for key in STATIC - {'no_gpu_or_unexpected_provider'}), 'an unchanged legacy predicate changed')
    require(actual.get('model_paths') == case['compiled_model_paths'] and set(actual.get('per_model', {})) == set(case['compiled_model_paths']), 'exact model paths changed')
    require(actual.get('hardware_evidence') == actual.get('speed_claim') == actual.get('complete_internal_cpu_fallback_quantification') == 'UNPROVEN', 'assessment makes unsupported device/time/speed claims')


def case_snapshot(collection, case):
    state = collection.case_guard(case)
    require(state.get('valid') is True, 'case guard failed')
    record = collection.checkpoint(case)
    require(record.get('schema') == 'mesh-onnx.placement-usage-checkpoint.v1' and record.get('status') == 'COMPLETE' and record.get('errors') == [], 'failed/partial inspection cannot pass')
    require(all(record.get('integrity', {}).get(side) == state for side in ('before', 'after')), 'inspection before/after original/compiled state differs')
    directory = collection.out / 'inspections' / case['task'] / case['case']['case']
    roots = [inventory_seal(entry['directory']) for entry in case['originals'].values()]
    roots += [inventory_seal(case['compiled_root']), inventory_seal(directory)]
    snapshot = {'case_guard': state, 'inventory_roots': roots, 'checkpoint': fingerprint(directory / 'checkpoint.json'),
                'checkpoint_integrity': fingerprint(directory / 'checkpoint-integrity.json'),
                'raw': fingerprint(directory / 'placement-usage.json'),
                'compiled_model_root': {'path': case['compiled_root'], 'model_paths': model_paths(Path(case['compiled_root']))}}
    require(snapshot['compiled_model_root']['model_paths'] == case['compiled_model_paths'], 'compiled-model directory path set differs')
    return snapshot, record


def all_snapshots(collection, expected):
    collection.global_guard(full=True)
    inspection_layout(collection, expected)
    snapshots, records = {}, {}
    for case in collection.registration['cases']:
        key = case['task'] + '/' + case['case']['case']
        snapshots[key], records[key] = case_snapshot(collection, case)
    return snapshots, records


def audit_collection(collection, summary, bindings):
    expected = expected_cases(collection)
    rows = exact_rows(summary['rows'], expected)
    require(summary.get('schema') == 'mesh-onnx.placement-usage-summary.v1', 'summary schema differs')
    require(summary.get('registration_sha256') == sha(collection.out / 'collection-plan.json'), 'summary registration differs')
    verify_bindings(bindings)
    before, records = all_snapshots(collection, expected)
    assessments = []
    for case in collection.registration['cases']:
        key = case['task'] + '/' + case['case']['case']; identity = (case['task'], case['case']['case'])
        local_before, _ = case_snapshot(collection, case)
        require(local_before == before[key], 'case changed after suite-before snapshot')
        record, reported = records[key], rows[identity]
        require(reported.get('status') == 'COMPLETE' and reported.get('checkpoint_sha256') == before[key]['checkpoint']['sha256'], 'summary checkpoint incomplete/differs')
        actual = collection.assessment(read(before[key]['raw']['path']), case)
        validate_assessment(actual, case)
        require(same_json(actual, record.get('assessment')) and same_json(actual, reported.get('assessment')), 'canonical raw/stored/reported assessments differ')
        local_after, _ = case_snapshot(collection, case)
        require(local_after == local_before, 'case changed during raw assessment recomputation')
        assessments.append({'task': case['task'], 'case': case['case']['case'], 'assessment_sha256': value_sha(actual),
                            'revised_static_checks': actual['revised_static_checks'], 'assessment_integrity_checks': actual['assessment_integrity_checks'],
                            'placement_qualification': actual['verdict'], 'failed_static_checks': sorted(key for key, value in actual['revised_static_checks'].items() if value is False),
                            'known_plan_preferred_counts': actual.get('available_preferred_counts', {}),
                            'known_plan_preferred_in_joined_partitions': actual.get('executed_available_preferred_counts', {}),
                            'unassigned_plan_inventory': actual.get('unassigned_operations', {})})
    after, _ = all_snapshots(collection, expected)
    require(after == before, 'late mutation after an earlier case assessment')
    verify_bindings(bindings)
    placement = 'BOUND_PARTIAL_PLACEMENT' if all(row['placement_qualification'] == 'BOUND_PARTIAL_PLACEMENT' for row in assessments) else 'UNPROVEN'
    require(summary.get('placement_evidence') == placement, 'summary qualification contradicts its negative cases')
    return {'audit_integrity': 'PASS', 'placement_qualification': placement, 'case_keys': [list(key) for key in sorted(expected)], 'assessments': assessments,
            'suite_before': before, 'suite_after': after}


def live_sources(repository):
    repo = Path(repository)
    files = [repo / 'Cargo.toml', repo / 'Cargo.lock', repo / 'docs/ane-zero-touch-protocol.md', repo / 'docs/ANE.md']
    for folder, suffix in (('src', '.rs'), ('examples', '.rs'), ('tests', '.rs'), ('scripts', '.py')):
        files += [path for path in (repo / folder).rglob('*' + suffix) if path.is_file()]
    return {str(path.relative_to(repo)): sha(path) for path in sorted(set(files))}


def verify_audit_artifact(path):
    """No device calls/imports: verify stored PASS, every fingerprint and inventory."""
    artifact = read_bound(path)
    require(artifact.get('schema') == 'mesh-onnx.placement-usage-final-audit.v1' and artifact.get('verdict') == artifact.get('audit_integrity') == 'PASS', 'audit artifact integrity is not PASS')
    require(environment() == artifact['environment'] and sys.version == artifact['python_version'], 'audit interpreter/environment changed')
    verify_bindings(artifact['bindings'])
    registration = read_bound(artifact['registration']['path'])
    require(fingerprint(sys.executable) == registration['tools']['python'], 'audit verifier interpreter differs from registered interpreter')
    expected = {(case['task'], case['case']['case']) for case in registration['cases']}
    require(len(expected) == len(registration['cases']) == 22 and set(map(tuple, artifact['case_keys'])) == expected and len(artifact['case_keys']) == 22, 'audit exact registered coverage differs')
    require(artifact['suite_before'] == artifact['suite_after'] and set(artifact['suite_after']) == {task + '/' + case for task, case in expected}, 'audit suite coverage/seals differ')
    require(exact_rows(artifact['assessments'], expected), 'audit assessment coverage differs')
    for row in artifact['assessments']:
        require(set(row['revised_static_checks']) == STATIC and all(type(value) is bool for value in row['revised_static_checks'].values()) and set(row['assessment_integrity_checks']) == INTEGRITY and all(value is True for value in row['assessment_integrity_checks'].values()), 'audit assessment checks malformed')
        require(row['placement_qualification'] == ('BOUND_PARTIAL_PLACEMENT' if all(row['revised_static_checks'].values()) else 'UNPROVEN'), 'audit row qualification contradicts negative gates')
    placement = 'BOUND_PARTIAL_PLACEMENT' if all(row['placement_qualification'] == 'BOUND_PARTIAL_PLACEMENT' for row in artifact['assessments']) else 'UNPROVEN'
    require(artifact['placement_qualification'] == placement, 'audit overall qualification contradicts negative cases')
    for case in registration['cases']:
        task, name = case['task'], case['case']['case']
        snapshot = artifact['suite_after'][task + '/' + name]
        directory = Path(artifact['registration']['path']).parent / 'inspections' / task / name
        expected_roots = {str(Path(entry['directory']).resolve()) for entry in case['originals'].values()} | {str(Path(case['compiled_root']).resolve()), str(directory.resolve())}
        require(len(snapshot['inventory_roots']) == len(expected_roots) and {entry['path'] for entry in snapshot['inventory_roots']} == expected_roots, 'incomplete inventory root coverage')
        require(snapshot['checkpoint']['path'] == str((directory / 'checkpoint.json').resolve()) and snapshot['raw']['path'] == str((directory / 'placement-usage.json').resolve()), 'audit checkpoint/raw identity differs')
        record = read_bound(directory / 'checkpoint.json')
        require(record.get('status') == 'COMPLETE' and record.get('schema') == 'mesh-onnx.placement-usage-checkpoint.v1' and record.get('errors') == [] and record.get('case_binding') == case and record.get('registration_sha256') == value_sha(registration), 'audit checkpoint is failed/partial/differently bound')
        for sealed in snapshot['inventory_roots']:
            require(inventory_seal(sealed['path']) == sealed, 'complete original/compiled/inspection inventory changed: ' + sealed['path'])
        model = snapshot['compiled_model_root']
        require(model_paths(Path(model['path'])) == model['model_paths'], 'compiled-model directory path set changed')
        verify_bindings([snapshot[key] for key in ('checkpoint', 'checkpoint_integrity', 'raw')])
    layout = artifact['inspection_layout']
    actual_keys = {(task.name, case.name) for task in Path(layout['path']).iterdir() if task.is_dir() for case in task.iterdir() if case.is_dir()}
    require(actual_keys == expected, 'extra/missing inspection case directory')
    require(inventory_seal(layout['path']) == layout, 'full inspection root changed, including missing/extra case artifacts')
    source = artifact['live_source_inventory']
    require(live_sources(source['repository']) == source['files_sha256'], 'live runtime source path/hash inventory changed')
    return {'verdict': 'PASS', 'audit_integrity': 'PASS', 'placement_qualification': placement, 'audit': fingerprint(path), 'case_keys': artifact['case_keys'], 'limits': LIMITS}


def bound_collection(args):
    registration_path = args.registered_out / 'collection-plan.json'
    registration = read_bound(registration_path)
    provenance = read(HERE / 'source-provenance.json')
    require(fingerprint(registration_path) == provenance['registered_plan'], 'registered inspection identity differs from reviewed proposal')
    verify_bindings(registration['fingerprints'])
    require(environment() == registration['environment'] and sys.version == registration['python_version'] and fingerprint(sys.executable) == registration['tools']['python'], 'registered interpreter/environment differs')
    expected = next((item for item in registration['fingerprints'] if item['path'] == str(args.collector.resolve())), None)
    require(expected is not None and fingerprint(args.collector) == expected, 'collector is not the frozen registered source')
    helper = args.collector.with_name('placement_usage_assessment.py')
    require(any(item == fingerprint(helper) for item in registration['fingerprints']), 'registered assessment helper differs')
    sys.path.insert(0, str(args.collector.parent))
    spec = importlib.util.spec_from_file_location('final_audit_registered_collector', args.collector)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    argv = ['--stage', 'report', '--out', str(args.registered_out), '--runtime-run', registration['runtime_run'], '--primary', registration['primary'],
            '--primary-summary', registration['original_summary']['path'], '--timeout', str(registration['timeout_seconds'])]
    for name in ('inspector', 'inspector_source', 'build_binding', 'build_log'): argv += ['--' + name.replace('_', '-'), registration['tools'][name]['path']]
    argv += ['--owner-guard', registration['helpers']['owner']['path']]
    collection = module.Collection(module.parser().parse_args(argv), registration)
    return module, collection


def checkpoint_summary(collection, registration, failure):
    """Reconstruct JSON from sealed checkpoints, retaining the original report error."""
    expected = expected_cases(collection); inspection_layout(collection, expected)
    rows = []
    for case in registration['cases']:
        record = collection.checkpoint(case)
        path = collection.out / 'inspections' / case['task'] / case['case']['case'] / 'checkpoint.json'
        rows.append({'task': case['task'], 'case': case['case']['case'], 'status': record['status'],
                     'checkpoint_sha256': sha(path), 'assessment': record['assessment'],
                     'errors': record.get('errors', []), 'inspector_elapsed_ms': record.get('inspector_elapsed_ms')})
    return {'schema': 'mesh-onnx.placement-usage-summary.v1',
        'placement_evidence': 'BOUND_PARTIAL_PLACEMENT' if all(row['assessment']['verdict'] == 'BOUND_PARTIAL_PLACEMENT' for row in rows) else 'UNPROVEN',
        'registration_sha256': sha(collection.out / 'collection-plan.json'),
        'original_registration_sha256': registration['original_registration_sha256'],
        'original_summary_sha256': registration['original_summary']['sha256'], 'source_sha256': registration['source_sha256'],
        'plan_sha256': registration['plan_sha256'], 'rows': rows, 'read_only_reconstruction': True,
        'original_report_failure': failure, 'normalization': 'Canonical JSON structural identity; tuple/list serialization differences only. False static gates remain false.',
        'hardware_evidence': 'UNPROVEN', 'speed_claim': 'UNPROVEN', 'goal_complete': False,
        'complete_internal_cpu_fallback_quantification': 'UNPROVEN', 'limits': LIMITS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', type=Path, help='Existing immutable report, if one was written successfully')
    p.add_argument('--report-failure', type=Path, default=ROOT / 'v14-placement-usage-collect-attempt1.log')
    p.add_argument('--out', type=Path, default=ROOT / 'v14-placement-usage-final-audit')
    p.add_argument('--registered-out', type=Path, default=ROOT / 'v14-placement-usage-evidence')
    p.add_argument('--collector', type=Path, default=ROOT / 'placement-usage-v3-proposed/collect_placement_usage.py')
    args = p.parse_args()
    require(not args.out.exists(), 'audit output exists; preserve it and use a fresh --out')
    proposed_registration = read(args.registered_out / 'collection-plan.json')
    protected = (args.registered_out, args.collector.parent, HERE, Path(proposed_registration['runtime_run']), Path(proposed_registration['primary']))
    require(not any(args.out.resolve().is_relative_to(Path(path).resolve()) for path in protected), 'audit output must be outside all original/registered/source artifacts')
    result = {'schema': 'mesh-onnx.placement-usage-final-audit.v1', 'verdict': 'FAIL', 'audit_integrity': 'FAIL', 'placement_qualification': 'UNPROVEN',
              'errors': [], 'limits': LIMITS, 'hardware_evidence': 'UNPROVEN', 'speed_claim': 'UNPROVEN', 'complete_internal_cpu_time': 'UNPROVEN'}
    try:
        module, collection = bound_collection(args)
        with module.locked(Path(collection.registration['runtime_run']), collection.out):
            registration = collection.registration
            bindings = registration['fingerprints'] + [fingerprint(collection.out / 'collection-plan.json'), fingerprint(collection.out / 'collection-plan-integrity.json')]
            failure = None
            if args.summary:
                require(args.summary.resolve().is_relative_to(collection.out / 'reports'), 'provided original summary is outside registered reports')
                summary = read_bound(args.summary)
                bindings += [fingerprint(args.summary), fingerprint(args.summary.with_name(args.summary.stem + '-integrity.json'))]
            else:
                text = args.report_failure.read_text()
                require('recomputed placement assessment differs' in text, 'original report failure log missing exact structural-comparison error')
                failure = fingerprint(args.report_failure)
                require(failure == read(HERE / 'source-provenance.json')['original_report_failure'], 'original report failure differs from reviewed immutable attempt')
                bindings.append(failure)
                summary = checkpoint_summary(collection, registration, failure)
            manifest = read(HERE / 'proposal-manifest.json')
            for item in manifest['files']:
                fact = fingerprint(HERE / item['file']); require(fact['sha256'] == item['sha256'], 'appendix source manifest changed'); bindings.append(fact)
            bindings.append(fingerprint(HERE / 'proposal-manifest.json'))
            require(summary.get('hardware_evidence') == summary.get('speed_claim') == summary.get('complete_internal_cpu_fallback_quantification') == 'UNPROVEN' and summary.get('goal_complete') is False, 'summary contains unsupported hardware/speed/internal-time/goal claim')
            original = read(registration['original_summary']['path'])
            require(original['schema'] == 'mesh-onnx.default-ane-evidence-summary.v1' and original['integrity_after']['valid'] is True, 'immutable original summary invalid')
            require(original['plan_sha256'] == registration['plan_sha256'] and summary['plan_sha256'] == registration['plan_sha256'] and summary['source_sha256'] == registration['source_sha256'] and summary['original_registration_sha256'] == registration['original_registration_sha256'] and summary['original_summary_sha256'] == registration['original_summary']['sha256'], 'original/reassessment source/summary registrations differ')
            for relative, digest in collection.plan['source_files_sha256'].items():
                for path in (Path(registration['runtime_run']) / 'source' / relative, Path(registration['repository']) / relative):
                    fact = fingerprint(path); require(fact['sha256'] == digest, 'bound runtime source differs'); bindings.append(fact)
            bindings += collection.plan['input_files'] + collection.plan['asset_files']
            bindings += [fingerprint(Path(registration['runtime_run']) / item['artifact']) for item in collection.plan['binaries'].values()]
            checked = audit_collection(collection, summary, bindings)
            summary_path = args.summary
            if summary_path is None:
                summary_path = args.out / 'corrected-summary.json'; write_bound(summary_path, summary)
                bindings += [fingerprint(summary_path), fingerprint(summary_path.with_name('corrected-summary-integrity.json'))]
            result.update(checked, bindings=bindings, inspection_layout=inventory_seal(collection.out / 'inspections'),
                live_source_inventory={'repository': registration['repository'], 'files_sha256': collection.plan['source_files_sha256']},
                environment=registration['environment'], python_version=registration['python_version'],
                registered_summary=fingerprint(summary_path), registration=fingerprint(collection.out / 'collection-plan.json'),
                original_report_failure=failure, experiment_rule=registration['experiment_rule'], completed_utc=datetime.now(timezone.utc).isoformat(), verdict='PASS')
    except Exception as error:
        result['verdict'] = result['audit_integrity'] = 'FAIL'; result['errors'].append(type(error).__name__ + ': ' + str(error))
    lines = ['| Closure | Result |', '|---|---|', '| Audit integrity | ' + result['audit_integrity'] + ' |', '| Placement qualification | ' + result['placement_qualification'] + ' |', '| Hardware / speed / complete internal CPU time | UNPROVEN / UNPROVEN / UNPROVEN |', '', '| Task / case | Placement | False static gates | Known anticipated CPU / ANE plan operations in joined partitions | Unassigned plan inventory in joined partitions |', '|---|---|---|---:|---:|']
    for row in result.get('assessments', []):
        counts = row['known_plan_preferred_in_joined_partitions']
        lines.append('| ' + row['task'] + '/' + row['case'] + ' | ' + row['placement_qualification'] + ' | ' + ', '.join(row['failed_static_checks']) + ' | ' + str(counts.get('cpu', 0)) + ' / ' + str(counts.get('ane', 0)) + ' | ' + str(row['unassigned_plan_inventory'].get('executed_total', 'UNPROVEN')) + ' |')
    lines += ['', *LIMITS, '', 'Canonical JSON comparison changes serialization representation only. Original failed report, raw outputs, Boolean negative gates and inspector elapsed times remain retained.', '', str(result.get('errors', []))]
    args.out.mkdir(parents=True, exist_ok=True)
    markdown = args.out / 'audit.md'
    with markdown.open('x') as stream: stream.write('\n'.join(lines) + '\n')
    if result['verdict'] == 'PASS': result['bindings'].append(fingerprint(markdown))
    write_bound(args.out / 'audit.json', result)
    if result['verdict'] == 'PASS': verify_audit_artifact(args.out / 'audit.json')
    print(json.dumps({'audit_integrity': result['audit_integrity'], 'placement_qualification': result['placement_qualification'], 'artifact': str(args.out / 'audit.json')}))
    if result['verdict'] != 'PASS': raise SystemExit(1)


if __name__ == '__main__': main()
