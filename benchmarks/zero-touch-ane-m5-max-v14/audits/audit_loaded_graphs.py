"""Qualify observed routing counts against the independent fixed Graph inventory.

This appendix supplements the collector's observed-set checks. It launches no
native workload and never promotes speed, task quality or hardware attribution.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def inventory_check(expected, routing):
    """Missing receipt+trace, duplicates and invalid receipts cannot disappear."""
    observed = []
    errors = []
    for row in routing.get('receipts', []):
        if row.get('status') != 'BOUND_RECEIPT':
            errors.append('invalid/missing receipt retained')
        else:
            source = row.get('identity', {}).get('source_model')
            if not source:
                errors.append('bound receipt lacks original source identity')
            observed.append(source)
    if Counter(observed) != Counter(expected):
        errors.append('expected/observed loaded Graph multiplicities differ')
    if routing.get('complete_runtime_route_counts') is not True:
        errors.append('identity/process/profile/retry coverage remains unproven')
    return {'verdict': 'PASS' if not errors else 'UNPROVEN', 'errors': errors,
            'expected': expected, 'observed': observed,
            'missing': list((Counter(expected) - Counter(observed)).elements()),
            'unexpected_or_duplicate': list((Counter(observed) - Counter(expected)).elements())}


def audit(run, evidence, summary_path):
    plan = read(run / 'plan.json')
    require(sha(run / 'plan.json') == read(run / 'plan-integrity.json')['plan_sha256'], 'base plan changed')
    expected_path = run / 'expected-loaded-graphs.json'
    expected = read(expected_path)
    require(expected['plan_sha256'] == sha(run / 'plan.json') and expected['source_sha256'] == plan['source_sha256'],
            'expected Graph inventory belongs to another source or plan')
    registration_path = evidence / 'collection-plan.json'
    registration = read(registration_path)
    require(registration['plan_sha256'] == sha(run / 'plan.json') and registration['source_sha256'] == plan['source_sha256'],
            'evidence registration belongs to another source or plan')
    anchored = [item for item in registration['tools']['frozen_helpers'].values()
                if Path(item['path']).resolve() == expected_path.resolve() and item['sha256'] == sha(expected_path)]
    require(len(anchored) == 1, 'expected inventory was not hash-anchored before instrumentation')
    for name, digest in expected['loader_source_sha256'].items():
        require(sha(run / 'source' / name) == digest == plan['source_files_sha256'][name], 'reviewed loader source changed')
    summary = read(summary_path)
    require(summary['plan_sha256'] == sha(run / 'plan.json') and summary['integrity_after']['valid'] is True,
            'evidence summary is not valid/bound')
    registration_value_sha = hashlib.sha256((json.dumps(registration, sort_keys=True, indent=2,
        ensure_ascii=False, allow_nan=False) + '\n').encode()).hexdigest()
    require(summary['registration_sha256'] == registration_value_sha, 'summary/evidence registration changed')
    rows, expected_keys = [], set()
    summary_rows = {(row['task'], row['case']): row for row in summary['rows']}
    require(len(summary_rows) == len(summary['rows']) == 22, 'duplicate or missing summary cases')
    for task, cases in plan['cases'].items():
        model_directory = Path(plan['assets'][task]['directory']).resolve()
        assets = {str(Path(item['path']).resolve()): item['sha256'] for item in plan['asset_files']
                  if Path(item['path']).is_relative_to(model_directory) and Path(item['path']).suffix == '.onnx'}
        graphs = expected['models'][task]['original_graphs']
        require({item['path']: item['sha256'] for item in graphs} == assets and len(graphs) == len(assets),
                'expected Graph inventory differs from reviewed fixed assets')
        for case in cases:
            for device in ('cpu', 'ane'):
                key = task, case['case'], device
                expected_keys.add(key)
                row = summary_rows[task, case['case']]
                directory = evidence / 'diagnostics' / task / case['case'] / device
                checkpoint_path = directory / 'checkpoint.json'
                require(sha(checkpoint_path) == read(directory / 'checkpoint-integrity.json')['sha256'], 'diagnostic checkpoint changed')
                checkpoint = read(checkpoint_path)
                require(checkpoint['registration_sha256'] == registration_value_sha, 'checkpoint/evidence registration changed')
                require(checkpoint['requested']['binding']['task'] == task and
                        checkpoint['requested']['binding']['case'] == case and
                        checkpoint['requested']['binding']['device'] == device, 'diagnostic task/case/device differs')
                actual_files = {str(path.relative_to(directory)): {'bytes': path.stat().st_size, 'sha256': sha(path)}
                    for path in directory.rglob('*') if path.is_file() and str(path.relative_to(directory)) not in ('checkpoint.json', 'checkpoint-integrity.json')}
                require(actual_files == checkpoint['files'], 'diagnostic artifact set changed')
                routing = row['bound_graph_receipts'][device]
                require(routing == read(directory / 'routing-receipts.json'), 'summary routing differs from bound diagnostic receipt assessment')
                result = inventory_check(list(assets), routing)
                if checkpoint['status'] != 'COMPLETE' or not all(checkpoint['integrity'][side]['valid'] is True for side in ('before', 'after')):
                    result['verdict'] = 'UNPROVEN'
                    result['errors'].append('diagnostic process/checkpoint did not complete with valid bindings')
                rows.append(dict(task=task, case=case['case'], device=device, **result))
    actual_keys = {(path.parent.parent.name, path.parent.name, path.name)
                   for path in (evidence / 'diagnostics').glob('*/*/*') if path.is_dir()}
    require(actual_keys == expected_keys, 'unexpected/missing diagnostic case or device directories')
    return {'schema': 'mesh-onnx.expected-graph-routing-audit.v1',
            'verdict': 'PASS' if all(row['verdict'] == 'PASS' for row in rows) else 'UNPROVEN',
            'plan_sha256': sha(run / 'plan.json'), 'expected_graphs_sha256': sha(expected_path),
            'evidence_registration_sha256': sha(registration_path), 'evidence_summary_sha256': sha(summary_path),
            'auditor_sha256': sha(__file__), 'rows': rows,
            'limits': ['Fixed reviewed loaders/bundles only; not an assumption for arbitrary model directories.',
                       'Bound diagnostic process counts only, not time or counts extrapolated to timing/hardware runs.',
                       'No speed, task-quality, hardware or goal completion verdict is supplied.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run.resolve(), args.evidence.resolve(), args.summary.resolve())
    with args.out.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2); stream.write('\n')
    print(result['verdict'])
