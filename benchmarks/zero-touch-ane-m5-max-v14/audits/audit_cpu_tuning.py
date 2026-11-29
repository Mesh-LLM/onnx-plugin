"""Independently rederive the frozen CPU selection from every raw native cell.

Read-only with respect to the registered run. No inference, builds, quality
filtering or timing retries. Save a separate immutable audit appendix.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def audit(run):
    helper = run / 'source/scripts/benchmark_zero_touch.py'
    spec = importlib.util.spec_from_file_location('audited_frozen_cpu_runner', helper)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    plan = runner.read(run / 'plan.json')
    runner.REPO = Path(plan['repository'])
    plan = runner.load_plan(run)
    require(sha(helper) == plan['source_files_sha256']['scripts/benchmark_zero_touch.py'], 'frozen CPU runner changed')
    plan_sha = sha(run / 'plan.json')
    selection = runner.load_selection(run, plan, complete=True)
    require(selection.get('mode') == 'cpu-only' and selection.get('quality_filters_selection') is False,
            'expected CPU-only selection with no quality filter')
    schedule = plan['cpu_only_tuning']
    require(selection['schedule'] == schedule and schedule['rounds'] == 2 and
            schedule['worker_order'] == [plan['thread_search'], list(reversed(plan['thread_search']))] and
            schedule['warmups'] == 2 and schedule['iterations'] == 3, 'registered CPU schedule changed')
    events = []
    for path in sorted((run / 'stage-events').glob('*.json')):
        event = runner.read(path)
        if event.get('stage') == 'tune-cpu':
            require(event.get('plan_sha256') == plan_sha and event.get('completed') is True and
                    event.get('error') is None and event.get('before', {}).get('valid') is True and
                    event.get('after', {}).get('valid') is True, 'CPU tuning stage did not complete with valid bindings')
            events.append({'path': str(path.relative_to(run)), 'sha256': sha(path)})
    require(events, 'completed CPU tuning stage event missing')
    manifest, models = {}, {}
    for task in runner.MODELS:
        scores = []
        for threads in plan['thread_search']:
            case_rows, valid = [], True
            for case in plan['cases'][task]:
                medians = []
                for round_number in (1, 2):
                    directory = run / 'tuning-cpu' / task / case['case'] / f'r{round_number}-cpu-t{threads}'
                    wanted = dict(stage='tuning-cpu', task=task, case=case['case'], device='cpu',
                                  cpu_threads=threads, warmups=2, iterations=3, thread_mode='registered')
                    record = runner.verify_record(directory, wanted, plan_sha)
                    command = runner.native_command(plan, run, task, case, 'cpu', threads, 2, 3,
                                                    directory / 'native.json', default=False)
                    require(record['command'] == command, f'CPU tuner command changed: {directory}')
                    require(record['cache_directory'] == str((run / 'cache/tuning-cpu' / task / case['case']).resolve()),
                            f'CPU tuner cache path differs: {directory}')
                    native_path = directory / 'native.json.gz'
                    native, payload_error = None, None
                    if native_path.is_file():
                        try:
                            native = runner.read(native_path)
                        except (ValueError, OSError) as error:
                            payload_error = f'{type(error).__name__}: {error}'
                    samples = native.get('samples_ms', []) if isinstance(native, dict) else []
                    raw_measured = bool(samples) and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples)
                    require(record['status'] == ('measured' if raw_measured else 'NOT RUN'),
                            f'stored measurement status differs from raw payload: {directory}')
                    errors = []
                    if isinstance(native, dict):
                        try:
                            errors = runner.validate_native(native, task, case, 'cpu', threads, 2, 3)
                        except (ValueError, TypeError, KeyError, RuntimeError) as error:
                            payload_error = f'{type(error).__name__}: {error}'
                    if payload_error:
                        require(record['error'] is not None, f'raw payload failure has no retained error: {directory}')
                    config_valid = bool(isinstance(native, dict) and not payload_error and not errors and
                                        raw_measured and record['returncode'] == 0 and record['error'] is None)
                    require(type(record['configuration_valid']) is bool and record['configuration_valid'] == config_valid,
                            f'stored configuration eligibility differs from independently derived raw evidence: {directory}')
                    require(record['configuration_errors'] == errors, f'stored native metadata errors differ: {directory}')
                    usable = config_valid and all(record['integrity'][side]['valid'] is True for side in ('before', 'after'))
                    require(usable == runner.usable(record), f'stored usable result differs from derived eligibility: {directory}')
                    valid = valid and usable
                    if record['status'] == 'measured':
                        require(native is not None, f'measured CPU tuner payload missing: {directory}')
                        require(native['samples_ms'] == record['native']['samples_ms'], f'raw tuner samples differ: {directory}')
                    medians.append(statistics.median(native['samples_ms']) if record['status'] == 'measured' else None)
                    manifest[str(directory.relative_to(run))] = {
                        'record_sha256': sha(directory / 'record.json'),
                        'record_integrity_sha256': sha(directory / 'record-integrity.json'),
                        'native_sha256': sha(native_path) if native_path.is_file() else None,
                        'usable': usable, 'status': record['status'], 'error': record['error']}
                case_rows.append({'case': case['case'], 'round_medians_ms': medians,
                                  'median_ms': statistics.median(medians) if all(x is not None for x in medians) else None})
            score = (math.exp(math.fsum(math.log(row['median_ms']) for row in case_rows) / len(case_rows))
                     if valid else None)
            scores.append({'cpu_threads': threads, 'complete': valid, 'cases': case_rows, 'geomean_ms': score})
        stored = selection['models'][task]['cpu']
        require(len(stored['screens']) == len(scores), f'missing worker candidate in stored selection: {task}')
        for actual, expected in zip(scores, stored['screens']):
            require(actual['cpu_threads'] == expected['cpu_threads'] and actual['complete'] == expected['complete'],
                    f'candidate completeness/ordering differs: {task}')
            require([row['round_medians_ms'] for row in actual['cases']] == expected['case_round_medians_ms'] and
                    [row['median_ms'] for row in actual['cases']] == expected['case_medians_ms'],
                    f'stored candidate medians differ from raw native cells: {task}')
            require((actual['geomean_ms'] is None and expected['geomean_ms'] is None) or
                    (actual['geomean_ms'] is not None and expected['geomean_ms'] is not None and
                     math.isclose(actual['geomean_ms'], expected['geomean_ms'], rel_tol=1e-12, abs_tol=0)),
                    f'stored geometric mean differs from recomputed raw cells: {task}')
        eligible = [row for row in scores if row['complete']]
        require(eligible, f'no complete worker candidate: {task}')
        winner = min(eligible, key=lambda row: (row['geomean_ms'], row['cpu_threads']))
        require(stored['selection_valid'] is True and stored['cpu_threads'] == winner['cpu_threads'],
                f'selected CPU workers are not the registered winner: {task}')
        models[task] = {'cpu_threads': winner['cpu_threads'], 'scores': scores, 'recomputed_winner_matches': True}
    actual_paths = {str(path.parent.relative_to(run)) for path in (run / 'tuning-cpu').glob('*/*/*/record.json')}
    require(actual_paths == set(manifest), 'unregistered extra/missing CPU tuner cells')
    require(len(manifest) == 264, 'fixed CPU tuning grid incomplete')
    return {'schema': 'mesh-onnx.independent-cpu-tuning-audit.v1', 'verdict': 'PASS',
            'plan_sha256': plan_sha, 'source_sha256': plan['source_sha256'],
            'selection_sha256': sha(run / 'thread-selection.json'), 'auditor_sha256': sha(__file__),
            'frozen_runner_sha256': sha(helper), 'completed_stage_events': events,
            'records': manifest, 'models': models,
            'limits': ['This audits the registered worker search and raw evidence; it does not establish global optimal CPU performance.',
                       'Selection includes all registered cases and successful timings, independent of task quality.',
                       'Background workload is uncontrolled and retained in stage/cell environment evidence.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run.resolve())
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / 'audit.json').write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
    lines = ['| Model | Recomputed selected CPU workers | Tuning audit |', '|---|---:|---|']
    lines += [f"| {task} | {row['cpu_threads']} | PASS |" for task, row in result['models'].items()]
    (args.out / 'audit.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
