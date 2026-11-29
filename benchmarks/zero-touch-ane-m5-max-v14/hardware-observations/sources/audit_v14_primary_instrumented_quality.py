"""Evaluate every primary retained diagnostic/trace output with frozen policy.

Separate from future confirmation coverage. Partial capture provenance is never
promoted. Reuses the reviewed output adapter and exact blinded Depth identities.
"""
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
RUN = ROOT / 'registered-v14-default'
PRIMARY = ROOT / 'v14-native-evidence'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    sys.path.insert(0, str(REPO / 'scripts'))
    core = load(REPO / 'scripts/collect_default_ane_evidence.py', 'v14_primary_quality_core')
    adapter_path = ROOT / 'audit_v14_instrumented_quality.py'
    adapter = load(adapter_path, 'v14_primary_quality_adapter')
    with core.locked(RUN):
        plan = core.read(RUN / 'plan.json')
        core.require(core.sha(RUN / 'plan.json') == core.read(RUN / 'plan-integrity.json')['plan_sha256'], 'plan changed')
        for name in ('benchmark_zero_touch.py', 'benchmark_default_ane.py', 'benchmark_models.py', 'check_zero_touch_quality.py', 'check_heldout_quality.py'):
            core.require(core.sha(RUN / 'source/scripts' / name) == plan['source_files_sha256']['scripts/' + name], 'frozen quality source changed')
        runner = load(RUN / 'source/scripts/benchmark_zero_touch.py', 'v14_primary_quality_runner')
        runner.REPO = REPO
        driver = load(RUN / 'source/scripts/benchmark_default_ane.py', 'v14_primary_quality_controls')
        selected = runner.load_selection(RUN, plan, devices=('cpu',), complete=True)
        registration = RUN / 'default-proof-registration.json'
        core.require(core.sha(registration) == core.read(RUN / 'default-proof-registration-integrity.json')['sha256'], 'default proof registration changed')
        before = driver.verify_controls(runner, RUN, plan, selected)
        core.require(before == core.read(registration)['quality_reference_manifest'], 'CPU A/A quality references changed')
        helpers = {'tasks': runner.load_helper(RUN, 'check_zero_touch_quality.py'),
                   'heldout': runner.load_helper(RUN, 'check_heldout_quality.py')}
        known_maps = adapter.reviewed_depth(core, runner)
        rows = []
        for task in core.MODELS:
            for case in plan['cases'][task]:
                for kind, filename in [('diagnostics', 'native.json'), ('hardware', 'capture/engine.json')]:
                    for device in ('cpu', 'ane'):
                        path = PRIMARY / kind / task / case['case'] / device / filename
                        if path.is_file():
                            quality, errors = adapter.check_output(path, core, runner, plan, task, case, device, helpers, known_maps)
                            artifact = core.fingerprint(path)
                        else:
                            quality, errors, artifact = {'verdict': 'UNPROVEN', 'reason': 'native output missing'}, ['native output missing'], None
                        rows.append({'task': task, 'case': case['case'], 'kind': kind, 'device': device,
                                     'quality': quality, 'errors': errors, 'artifact': artifact})
        core.require(driver.verify_controls(runner, RUN, plan, selected) == before, 'quality references changed during audit')
        for row in rows:
            if row['artifact'] is not None:
                core.require(core.fingerprint(row['artifact']['path']) == row['artifact'], 'retained output changed during audit')
        result = {'schema': 'mesh-onnx.primary-instrumented-task-agreement.v1',
                  'task_agreement': adapter.aggregate(row['quality']['verdict'] for row in rows),
                  'rows': rows, 'expected_outputs': 88, 'complete_output_coverage': len(rows) == 88 and all(row['artifact'] is not None for row in rows),
                  'source_sha256': plan['source_sha256'], 'plan_sha256': core.sha(RUN / 'plan.json'),
                  'quality_reference_manifest_sha256': core.value_sha(before),
                  'adapter_sha256': core.sha(adapter_path), 'auditor_sha256': core.sha(__file__),
                  'limits': ['Primary diagnostic and hardware raw outputs only; confirmation outputs need their separate appendix.',
                             'Task agreement never repairs interrupted capture provenance or failed hardware/placement controls.',
                             'Every retained initial/changed snapshot participates, including the interrupted inner capture.',
                             'No native process, performance promotion, broad accuracy claim or goal completion.']}
        core.write_new(ROOT / 'v14-primary-instrumented-quality-audit.json', result)
        print(result['task_agreement'])


if __name__ == '__main__': main()
