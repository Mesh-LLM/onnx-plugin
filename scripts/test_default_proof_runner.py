"""Synthetic proof lifecycle checks. Never launch a model or native subprocess."""
from contextlib import redirect_stdout
import copy
import gzip
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def module(name):
    path = Path(__file__).with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


core = module('benchmark_zero_touch')
proof = module('benchmark_default_ane')


def plan():
    cases = {task: [{'case': name} for name in
                   (core.OCR_CASES if task == 'indra' else core.AUDIO_CASES if task == 'whisper' else core.IMAGE_CASES)]
             for task in core.MODELS}
    for case in cases['whisper']:
        case['audio_seconds'] = 3.0
    cases['minilm'] = [{'case': f'b{batch}-s{length}', 'batch': batch, 'sequence_length': length}
                       for batch in (1, 4) for length in (32, 128)]
    return {'cases': cases, 'cpu_only_tuning': core.cpu_tuning_schedule(),
            'default_cpu_threads': 4, 'rounds': 6, 'warmups': 2, 'iterations': 5,
            'round_order': proof.ORDER, 'source_files_sha256': {}, 'source_sha256': 'synthetic',
            'binaries': {'models_bench': {'artifact': 'bin/models_bench'}, 'heldout_bench': {'artifact': 'bin/heldout_bench'}}, 'input_files': [], 'asset_files': [],
            'assets': {task: {'directory': '/synthetic/' + task} for task in core.MODELS},
            'hardware_proof': {'status': 'PENDING'}}


class ProofLifecycle(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='proof-synthetic-')
        self.addCleanup(self.temporary.cleanup)
        self.out = Path(self.temporary.name)
        self.args = SimpleNamespace(out=self.out, resume=False)
        self.plan = plan()
        core.write_new(self.out/'plan.json', self.plan)
        self.forbid_native = patch.object(core.subprocess, 'Popen', side_effect=AssertionError('native forbidden in synthetic tests'))
        self.forbid_native.start()
        self.addCleanup(self.forbid_native.stop)

    def selected(self):
        value = {'plan_sha256': core.digest(self.out/'plan.json'), 'models': {
            task: {'cpu': {'cpu_threads': 4, 'selection_valid': True}} for task in core.MODELS}}
        core.write_new(self.out/'thread-selection.json', value)
        core.write_new(self.out/'thread-selection-integrity.json', {'sha256': core.digest(self.out/'thread-selection.json')})
        return value

    def test_cpu_schedule_balanced_complete_and_never_quality_filtered(self):
        calls = []
        def fake(args, registered, stage, task, case, device, threads, label, warmups, iterations):
            calls.append((stage, task, case['case'], device, threads, label, warmups, iterations))
            # Fastest measured setting has a broken configuration; every cell remains retained.
            latency = 0.5 if threads == 1 else 2.0 if threads == 4 else float(threads + 4)
            return {'status': 'measured', 'configuration_valid': not (threads == 1 and case == registered['cases'][task][-1]),
                    'native': {'samples_ms': [latency]*3}, 'quality': 'FAIL',
                    'integrity': {'before': {'valid': True}, 'after': {'valid': True}}}
        with patch.object(core, 'run_cell', side_effect=fake):
            core.tune_cpu(self.args, self.plan)
        self.assertEqual(len(calls), 264)
        self.assertTrue(all(row[3] == 'cpu' and row[6:] == (2, 3) for row in calls))
        self.assertEqual([row[4] for row in calls[:36:6]], list(core.THREADS))
        self.assertEqual([row[4] for row in calls[132:168:6]], list(reversed(core.THREADS)))
        chosen = core.read(self.out/'thread-selection.json')
        self.assertFalse(chosen['quality_filters_selection'])
        for value in chosen['models'].values():
            self.assertEqual(set(value), {'cpu'})
            self.assertEqual(value['cpu']['cpu_threads'], 4)
            self.assertEqual(len(value['cpu']['screens']), 6)
            self.assertFalse(value['cpu']['screens'][0]['complete'])
        self.args.resume = True
        with patch.object(core, 'run_cell', side_effect=fake):
            core.tune_cpu(self.args, self.plan)
        bad = copy.deepcopy(self.plan)
        bad['cpu_only_tuning']['worker_order'][1].reverse()
        with self.assertRaisesRegex(RuntimeError, 'pinned'):
            core.tune_cpu(self.args, bad)

    def test_cpu_only_compare_fails_before_native_or_registration(self):
        self.selected()
        with patch.object(core, 'run_cell', side_effect=AssertionError('preflight must stop')):
            with self.assertRaisesRegex(RuntimeError, 'missing ane selection'):
                core.compare(self.args, self.plan)
        self.assertFalse((self.out/'comparison-registration.json').exists())

    def test_cpu_only_report_is_unproven(self):
        self.selected()
        with patch.object(core, 'load_helper', return_value=None), patch.object(core, 'guard', return_value={'valid': True, 'failures': []}), redirect_stdout(io.StringIO()):
            core.report(self.args, self.plan)
        report = core.read(next((self.out/'reports').glob('*.json')))
        self.assertFalse(report['thread_selection_valid'])
        self.assertEqual(report['performance_target_verdict'], 'UNPROVEN')
        self.assertTrue(report['speed_claim'].startswith('UNPROVEN'))

    def test_main_report_known_quality_failure_keeps_target_and_timings(self):
        selected = self.selected()
        for value in selected['models'].values():
            value['ane'] = dict(value['cpu'])
        (self.out/'thread-selection.json').write_bytes(core.encoded(selected))
        (self.out/'thread-selection-integrity.json').write_bytes(core.encoded({'sha256': core.digest(self.out/'thread-selection.json')}))
        core.write_new(self.out/'stage-events/compare.json', {'stage': 'compare', 'error': None,
                       'before': {'valid': True}, 'after': {'valid': True}})
        for task, cases in self.plan['cases'].items():
            for case in cases:
                for round_number in range(1, 7):
                    for device in ('cpu', 'ane'):
                        row = {'requested': {'task': task, 'case': case['case'], 'device': device, 'cpu_threads': 4},
                               'status': 'measured', 'configuration_valid': True, 'error': None,
                               'native': {'samples_ms': [2. if device == 'cpu' else 1.]*5,
                                          'warmup_ms': [1., 1.], 'load_ms': 1.},
                               'plugin_cache_empty_before': round_number == 1,
                               'integrity': {'before': {'valid': True}, 'after': {'valid': True}}}
                        core.write_new(self.out/f'comparison/{task}/{case["case"]}/r{round_number}-{device}/record.json', row)
        original_read = core.read
        def read_native(path):
            path = Path(path)
            return original_read(path.with_name('record.json'))['native'] if path.name == 'native.json.gz' else original_read(path)
        def report_with(quality):
            with patch.object(core, 'load_helper', return_value=None), patch.object(core, 'guard', return_value={'valid': True, 'failures': []}), \
                    patch.object(core, 'verify_record', side_effect=lambda directory, *_: original_read(directory/'record.json')), \
                    patch.object(core, 'read', side_effect=read_native), patch.object(core, 'quality', side_effect=quality), redirect_stdout(io.StringIO()):
                core.report(self.args, self.plan)
            return core.read(sorted((self.out/'reports').glob('*.json'))[-1])
        failed = report_with(lambda _args, _plan, task, *_rest: {'verdict': 'FAIL' if task == 'depth' else 'UNPROVEN'})
        unreviewed = report_with(lambda *_args: {'verdict': 'UNPROVEN'})
        self.assertTrue(failed['comparison_protocol_integrity'])
        self.assertEqual(failed['performance_target_verdict'], 'PASS')
        self.assertEqual(failed['quality'], 'FAIL')
        self.assertTrue(failed['speed_claim'].startswith('FAIL: task quality failed'))
        self.assertTrue(unreviewed['speed_claim'].startswith('UNPROVEN'))
        self.assertEqual(failed['suite_geomean_cpu_over_ane'], unreviewed['suite_geomean_cpu_over_ane'])
        self.assertEqual(failed['suite_paired_round_bootstrap_ci95'], unreviewed['suite_paired_round_bootstrap_ci95'])
        self.assertEqual(failed['records'], unreviewed['records'])
        self.assertEqual(len(failed['records']), 264)

    def aa_records(self):
        selected = self.selected()
        def fake(args, registered, stage, task, case, device, threads, label, warmups, iterations):
            directory = args.out/stage/task/case['case']/label
            expected = dict(proof.request(task, case, device, 1, selected), stage=stage)
            command = core.native_command(registered, args.out, task, case, device, threads, warmups, iterations, directory/'native.json')
            row = {'requested': expected, 'plan_sha256': core.digest(self.out/'plan.json'),
                   'status': 'NOT RUN', 'error': 'synthetic runtime failure', 'command': command, 'files': {}}
            core.write_new(directory/'record.json', row)
            core.write_new(directory/'record-integrity.json', {'sha256': core.digest(directory/'record.json')})
            return row
        self.plan['binaries'] = {'models_bench': {'artifact': 'bin/models_bench'}, 'heldout_bench': {'artifact': 'bin/heldout_bench'}}
        with patch.object(core, 'run_cell', side_effect=fake) as called:
            core.aa(self.args, self.plan)
        self.assertEqual(called.call_count, 44)
        event = {'stage': 'aa', 'completed': True, 'error': None,
                 'plan_sha256': core.digest(self.out/'plan.json'),
                 'thread_selection_sha256': core.digest(self.out/'thread-selection.json'),
                 'aa_registration_sha256': core.digest(self.out/'aa-registration.json'),
                 'before': {'valid': True}, 'after': {'valid': True}}
        core.write_new(self.out/'stage-events/aa.json', event)
        return selected

    def test_aa_exact_lifecycle_binds_selection_and_completed_stage(self):
        selected = self.aa_records()
        manifest = proof.verify_controls(core, self.out, self.plan, selected)
        self.assertEqual(len(manifest), 45)
        self.assertEqual(sum(value.get('status') == 'NOT RUN' for value in manifest.values()), 44)
        event = self.out/'stage-events/aa.json'
        event.unlink()
        with self.assertRaisesRegex(RuntimeError, 'completed, bound A/A'):
            proof.verify_controls(core, self.out, self.plan, selected)
        self.args.resume = True
        (self.out/'thread-selection.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'selection changed'):
            core.aa(self.args, self.plan)

    def test_checkpoint_metadata_native_tamper_wrong_plan_and_partial(self):
        directory = self.out/'checkpoint'
        expected = {'task': 'clip'}
        row = {'requested': expected, 'plan_sha256': 'plan', 'files': {}, 'status': 'NOT RUN'}
        core.write_new(directory/'record.json', row)
        core.write_new(directory/'record-integrity.json', {'sha256': core.digest(directory/'record.json')})
        self.assertEqual(core.verify_record(directory, expected, 'plan'), row)
        with self.assertRaisesRegex(RuntimeError, 'metadata differs'):
            core.verify_record(directory, expected, 'other-plan')
        (directory/'record.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'metadata changed'):
            core.verify_record(directory, expected, 'plan')
        partial = self.out/'partial'
        partial.mkdir()
        with self.assertRaisesRegex(RuntimeError, 'partial checkpoint'):
            core.verify_record(partial, expected, 'plan')
        directory = self.out/'native-tamper'
        core.write_new(directory/'native.json', {'task': 'clip'})
        artifact = directory/'native.json'
        row = {'requested': expected, 'plan_sha256': 'plan', 'status': 'NOT RUN',
               'files': {'native': {'name': 'native.json', 'sha256': core.digest(artifact)}}}
        core.write_new(directory/'record.json', row)
        core.write_new(directory/'record-integrity.json', {'sha256': core.digest(directory/'record.json')})
        artifact.write_text('{"task":"depth"}')
        with self.assertRaisesRegex(RuntimeError, 'artifact changed'):
            core.verify_record(directory, expected, 'plan')

    def test_historical_default_selftests_and_missing_proof(self):
        # Reuses historical 264-cell lifecycle/resume/bootstrap checks with no subprocess.
        with redirect_stdout(io.StringIO()):
            proof.self_test(core, self.plan)

    def test_default_registration_requires_aa_and_rejects_retrospective_cells(self):
        selected = self.selected()
        with patch.object(core, 'guard', return_value={'valid': True, 'failures': []}):
            with self.assertRaisesRegex(RuntimeError, 'A/A registration'):
                proof.register(self.args, core, self.plan, selected)
        with patch.object(core, 'guard', return_value={'valid': True, 'failures': []}), patch.object(proof, 'registration_value', return_value={}):
            (self.out/proof.STAGE).mkdir()
            with self.assertRaisesRegex(RuntimeError, 'predate registration'):
                proof.register(self.args, core, self.plan, selected)

    def test_load_any_explicit_source_freeze_and_reject_collector_tamper(self):
        # Validates both freeze kinds with arbitrary source hashes, not a V13 digest.
        snapshot = self.out/'source/scripts'
        snapshot.mkdir(parents=True)
        for name in ('benchmark_zero_touch.py', 'benchmark_default_ane.py'):
            (snapshot/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        registered = copy.deepcopy(self.plan)
        registered['schema'] = 'mesh-onnx.zero-touch-plan.v1'
        registered['repository'] = str(Path.cwd())
        registered['source_files_sha256'] = {f'scripts/{path.name}': core.digest(path) for path in snapshot.iterdir()}
        registered['source_sha256'] = core.source_hash(registered['source_files_sha256'])
        for kind in ('explicit_source_hash', 'source_commit'):
            registered['source_freeze'] = {'kind': kind, 'sha256': registered['source_sha256']}
            if kind == 'source_commit':
                registered['source_freeze']['commit'] = 'synthetic-commit-identity'
            (self.out/'plan.json').unlink()
            core.write_new(self.out/'plan.json', registered)
            (self.out/'plan-integrity.json').unlink(missing_ok=True)
            core.write_new(self.out/'plan-integrity.json', {'plan_sha256': core.digest(self.out/'plan.json')})
            with patch.object(proof, 'REPO', Path.cwd()):
                _, actual = proof.load_runner(self.out)
                self.assertEqual(actual, registered)
        registered['source_files_sha256']['scripts/benchmark_default_ane.py'] = 'changed'
        (self.out/'plan.json').unlink()
        core.write_new(self.out/'plan.json', registered)
        (self.out/'plan-integrity.json').unlink()
        core.write_new(self.out/'plan-integrity.json', {'plan_sha256': core.digest(self.out/'plan.json')})
        with patch.object(proof, 'REPO', Path.cwd()):
            with self.assertRaisesRegex(RuntimeError, 'collector must match'):
                proof.load_runner(self.out)


if __name__ == '__main__':
    unittest.main()
