"""Check every retained diagnostic/trace output against frozen CPU A/A quality.

Read-only; run after all native collectors are terminal. Failed and partial
capture outputs are included diagnostically, never promoted into hardware proof.
No timing qualification, relaxed quality tolerance, or new inference is involved.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
RUN = ROOT / 'registered-v14-default'
PRIMARY = ROOT / 'v14-native-evidence'
CONFIRMATION = ROOT / 'v14-hardware-confirmation'
DEPTH = ROOT / 'v14-depth-review'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def depth_agreement(screen, contents, reviewed_hashes, value_sha):
    """Promote only a complete region screen and previously reviewed exact maps."""
    if screen.get('verdict') == 'FAIL':
        return dict(screen, exact_reviewed_maps=False)
    groups = [screen.get(name) for name in ('cpu_aa', 'candidate_checks')]
    if not all(isinstance(group, list) and group and
               all(row.get('task_decisions_pass') is True for row in group)
               for group in groups):
        return dict(screen, verdict='UNPROVEN', exact_reviewed_maps=False)
    hashes = [value_sha(content) for content in contents]
    known = bool(hashes) and all(digest in reviewed_hashes for digest in hashes)
    return dict(screen, verdict='PASS' if known else 'UNPROVEN',
                exact_reviewed_maps=known, content_sha256=hashes,
                structural_review_basis='Exact complete content identity to a bound CPU reference or independently reviewed candidate map; no numerical approximation.')


def reviewed_depth(core, runner):
    synthesis = core.read(DEPTH / 'quality-synthesis.json')
    core.require(synthesis['depth_fixture_quality'] == 'PASS', 'completed depth review missing')
    for key, path in [('packet_manifest_sha256', DEPTH / 'manifest.json'),
                      ('method_sha256', DEPTH / 'method.json'),
                      ('blinded_review_sha256', DEPTH / 'public/review.json'),
                      ('unblinding_sha256', DEPTH / 'private/unblinding.json'),
                      ('completed_summary_sha256', RUN / 'default-proof-summary.json')]:
        core.require(synthesis[key] == core.sha(path), 'depth review binding changed: ' + key)
    review = core.read(DEPTH / 'public/review.json')
    core.require(review['verdict'] == 'PASS', 'independent depth review is not PASS')
    panels = core.read(DEPTH / 'private/unblinding.json')['panels']
    reviewed = {row['panel_id']: row for row in review['panels']}
    core.require(len(reviewed) == len(review['panels']) == len(panels) and
                 set(reviewed) == {row['panel_id'] for row in panels}, 'depth panel coverage differs')
    result = {}
    for panel in panels:
        decision = reviewed[panel['panel_id']]
        core.require(decision['same_quality_small_differences'] is True and
                     all(decision[field] is False for field in
                         ('missing_structure', 'changed_boundaries', 'distortions_or_artifacts')),
                     'independent depth panel concern')
        core.require(core.sha(DEPTH / 'public' / f"panel-{panel['panel_id']}.png") == panel['panel_sha256'], 'depth panel changed')
        occurrences = [panel['reference']['occurrence'], *panel['candidate']['occurrences']]
        for occurrence in occurrences:
            directory = Path(occurrence['checkpoint'])
            core.require(directory.is_relative_to(RUN), 'depth occurrence outside registered run')
            for name, key in [('record.json', 'record_sha256'), ('native.json.gz', 'native_artifact_sha256')]:
                core.require(core.sha(directory / name) == occurrence[key], 'reviewed depth raw artifact changed')
            native = runner.read(directory / 'native.json.gz')
            snapshots = {0: native['content'], **{row['iteration']: row['content'] for row in native['changed_outputs']}}
            content = snapshots[occurrence['iteration']]
            result.setdefault(panel['case'], set()).add(core.value_sha(content))
    return result


def aggregate(verdicts):
    values = list(verdicts)
    return 'FAIL' if 'FAIL' in values else 'PASS' if values and all(x == 'PASS' for x in values) else 'UNPROVEN'


def check_output(path, core, runner, plan, task, case, device, helpers, known_maps):
    """Keep malformed payloads as explicit failures without stopping coverage."""
    try:
        native = core.read(path)
        core.require(native.get('task') == task and native.get('device') == device,
                     'native task/device identity differs: ' + str(path))
        quality = runner.quality(SimpleNamespace(out=RUN), plan, task, case, path.parent, native, helpers)
        if task == 'depth':
            contents = helpers['tasks'].snapshots(native)
            quality = depth_agreement(quality, contents, known_maps.get(case['case'], set()), core.value_sha)
        return quality, []
    except Exception as error:
        detail = f'{type(error).__name__}: {error}'
        return {'verdict': 'FAIL', 'reason': 'Retained task output cannot be validated: ' + detail}, [detail]


def expected_slots(primary_name, confirmation_name, cases, selection, require):
    selected = {(item['task'], item['case']['case']) for item in selection['selected']}
    require(len(selected) == len(selection['selected']) and selected <= set(cases),
            'duplicate or unregistered confirmation selection')
    expected = {(primary_name, kind, task, name, device) for task, name in cases
                for kind in ('diagnostics', 'hardware') for device in ('cpu', 'ane')}
    expected.update((confirmation_name, 'hardware', task, name, device)
                    for task, name in selected for device in ('cpu', 'ane'))
    return expected


def main(out):
    sys.path.insert(0, str(REPO / 'scripts'))
    core = load(REPO / 'scripts/collect_default_ane_evidence.py', 'v14_instrumented_quality_core')
    core.require(core.read(ROOT / 'v14-confirmation-job-state.json').get('terminal') is True,
                 'confirmation collector is still live')
    with core.locked(RUN):
        # Reuse the original quality policy and helper implementations by hash.
        plan = core.read(RUN / 'plan.json')
        runner = load(RUN / 'source/scripts/benchmark_zero_touch.py', 'v14_instrumented_quality_runner')
        runner.REPO = REPO
        core.require(core.sha(RUN / 'plan.json') == core.read(RUN / 'plan-integrity.json')['plan_sha256'], 'plan changed')
        for name in ('benchmark_zero_touch.py', 'benchmark_default_ane.py', 'benchmark_models.py', 'check_zero_touch_quality.py', 'check_heldout_quality.py'):
            core.require(core.sha(RUN / 'source/scripts' / name) == plan['source_files_sha256']['scripts/' + name], 'frozen quality source changed: ' + name)
        driver = load(RUN / 'source/scripts/benchmark_default_ane.py', 'v14_instrumented_quality_controls')
        selected = runner.load_selection(RUN, plan, devices=('cpu',), complete=True)
        registration = RUN / 'default-proof-registration.json'
        core.require(core.sha(registration) == core.read(RUN / 'default-proof-registration-integrity.json')['sha256'], 'default proof registration changed')
        controls = driver.verify_controls(runner, RUN, plan, selected)
        core.require(controls == core.read(registration)['quality_reference_manifest'], 'CPU A/A quality references changed')
        selection_path = ROOT / 'v14-hardware-confirmation-selection.json'
        selection = core.read(selection_path)
        core.require(selection['base_plan_sha256'] == core.sha(RUN / 'plan.json'), 'confirmation selection plan changed')
        references = [selection_path, ROOT / 'v14-hardware-confirmation-method-v2.json',
                      ROOT / 'confirm_v14_hardware.py', Path(selection['primary_terminal_summary'])]
        core.require(selection['method_sha256'] == core.sha(references[1]) and
                     selection['driver_sha256'] == core.sha(references[2]) and
                     selection['primary_terminal_summary_sha256'] == core.sha(references[3]),
                     'confirmation selection/method/terminal summary changed')
        confirmation_registration = core.read(CONFIRMATION / 'collection-plan.json')
        bound_helpers = confirmation_registration['tools']['frozen_helpers'].values()
        core.require(all(core.fingerprint(path) in bound_helpers for path in references),
                     'confirmation registration does not bind selection provenance')
        helpers = {'tasks': runner.load_helper(RUN, 'check_zero_touch_quality.py'),
                   'heldout': runner.load_helper(RUN, 'check_heldout_quality.py')}
        known_maps = reviewed_depth(core, runner)
        cases = {(task, case['case']): case for task in core.MODELS for case in plan['cases'][task]}
        rows = []
        for collection in (PRIMARY, CONFIRMATION):
            for kind, filename in [('diagnostics', 'native.json'), ('hardware', 'capture/engine.json')]:
                for path in sorted((collection / kind).glob('*/*/*/' + filename)):
                    task, case_name, device = path.relative_to(collection / kind).parts[:3]
                    core.require((task, case_name) in cases and device in ('cpu', 'ane'), 'unregistered instrumented output: ' + str(path))
                    directory = collection / kind / task / case_name / device
                    quality, errors = check_output(path, core, runner, plan, task, cases[task, case_name], device, helpers, known_maps)
                    metadata = directory / 'checkpoint.json'
                    binding = 'UNPROVEN_PARTIAL'
                    checkpoint_sha = None
                    try:
                        if metadata.is_file():
                            checkpoint_sha = core.sha(metadata)
                            core.require(checkpoint_sha == core.read(directory / 'checkpoint-integrity.json')['sha256'], 'checkpoint metadata changed')
                            record = core.read(metadata)
                            core.require(record['files'] == core.inventory(directory, ('checkpoint.json', 'checkpoint-integrity.json')), 'instrumented artifact inventory changed')
                            binding = record['status']
                    except Exception as error:
                        errors.append(f'{type(error).__name__}: {error}')
                        binding = 'UNPROVEN_INTEGRITY'
                    rows.append({'collection': collection.name, 'kind': kind, 'task': task, 'case': case_name, 'device': device,
                                 'artifact': core.fingerprint(path), 'checkpoint_sha256': checkpoint_sha,
                                 'capture_binding': binding, 'quality': quality, 'errors': errors,
                                 'limits': 'Task agreement only; partial/failed captures remain unqualified hardware evidence.'})
        # Every original and prospectively selected confirmation slot must
        # appear. Missing/crashed captures never vanish from the denominator.
        # A missing primary capture is UNPROVEN even if confirmation supplies it.
        expected = expected_slots(PRIMARY.name, CONFIRMATION.name, cases, selection, core.require)
        present = {(row['collection'], row['kind'], row['task'], row['case'], row['device']) for row in rows}
        missing = sorted(expected - present)
        for collection_name, kind, task, name, device in missing:
            directory = ROOT / collection_name / kind / task / name / device
            checkpoint = directory / 'checkpoint.json'
            try:
                failure = core.read(checkpoint).get('error', 'no retained task output') if checkpoint.is_file() else 'capture has no completion checkpoint or retained task output'
            except Exception as error:
                failure = f'{type(error).__name__}: {error}'
            rows.append({'collection': collection_name, 'kind': kind, 'task': task, 'case': name, 'device': device,
                         'artifact': None, 'capture_binding': 'NOT RUN', 'errors': [failure],
                         'quality': {'verdict': 'UNPROVEN', 'reason': failure}})
        verdict = aggregate(row['quality']['verdict'] for row in rows)
        if (missing or any(row['capture_binding'] == 'UNPROVEN_INTEGRITY' for row in rows)) and verdict != 'FAIL': verdict = 'UNPROVEN'
        result = {'schema': 'mesh-onnx.instrumented-fixture-quality.v1', 'task_agreement': verdict,
                  'plan_sha256': core.sha(RUN / 'plan.json'), 'source_sha256': plan['source_sha256'],
                  'quality_reference_manifest_sha256': core.value_sha(controls),
                  'confirmation_selection_sha256': core.sha(selection_path),
                  'confirmation_registration_sha256': core.sha(CONFIRMATION / 'collection-plan.json'),
                  'depth_synthesis_sha256': core.sha(DEPTH / 'quality-synthesis.json'),
                  'auditor_sha256': core.sha(__file__), 'rows': rows, 'missing_expected_outputs': missing,
                  'speed_claim': 'UNPROVEN: profiling and diagnostic runs do not establish speed',
                  'limits': ['All retained initial and changed snapshots participate, including failed and partial captures.',
                             'Fixed fixture agreement only; no broad task accuracy claim.',
                             'This quality appendix does not establish capture provenance, placement, hardware attribution, or goal completion.']}
        core.write_new(out, result)
        print(verdict)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
