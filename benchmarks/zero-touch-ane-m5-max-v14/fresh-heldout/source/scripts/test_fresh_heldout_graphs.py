"""Source-only until the device owner authorizes execution. Native Popen forbidden.

These tests use explicit synthetic records only and never invoke a benchmark,
recorder, compiler, model loader, tokenizer or inference engine.
"""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import benchmark_fresh_heldout_graphs as proof
import heldout_graph_quality as adapter


def tensor(name, shape, values):
    values = [adapter.f32(value) for value in values]
    return {'name': name, 'dtype': 'float32', 'shape': shape, 'data': values,
            'bits': [adapter.word(value) for value in values]}


def bundle(batch=1, length=32):
    return {'schema': 'mesh-onnx.graph-inputs.v1', 'metadata': {'synthetic': True}, 'inputs': [
        {'name': name, 'dtype': 'int64', 'shape': [batch, length],
         'data': ([1] * batch * length if name == 'attention_mask' else list(range(length)) * batch)}
        for name in ('input_ids', 'attention_mask', 'token_type_ids')]}


def synthetic_plan(root):
    models = {}
    for task in proof.MODEL_IDS:
        cases = []
        for name in proof.CASE_NAMES[task]:
            path = root / (task + '-' + name + '.json')
            b = bundle()
            proof.write_new(path, b)
            cases.append({'case': name, 'tensor_bundle': str(path), 'batch': 1,
                          'sequence_length': 32, 'expected_outputs': [{'name': 'result', 'dtype': 'float32', 'shape': [1]}]})
        models[task] = {'model': str(root / (task + '.onnx')), 'kind': 'classifier', 'cases': cases,
                        'original_declarations': {'inputs': [{'name': x, 'onnx_element_type': 7} for x in ('input_ids', 'attention_mask', 'token_type_ids')],
                                                  'outputs': [{'name': 'result', 'onnx_element_type': 1}]}}
    return {'cases': models, 'binary': {'path': '/frozen/graph_bench'}, 'environment': {}, 'timer': proof.TIMER,
            'repository': str(root), 'timeout_seconds': 1, 'source_files': [], 'fingerprints': []}


def native(plan, wanted, ms=2):
    declarations = plan['cases'][wanted['task']]['original_declarations']
    return {'schema': 'mesh-onnx.graph-benchmark.v1', 'device': wanted['device'], 'cpu_threads': wanted['cpu_threads'],
            'model': plan['cases'][wanted['task']]['model'], 'inputs': wanted['inputs'],
            'diagnostic': False, 'raw_cpu_optimization': None, 'coreml_cpu_only': False,
            'dimension_overrides': [], 'profiles': [], 'timer': proof.TIMER,
            'input_metadata': proof.read(wanted['inputs'])['metadata'],
            'load_ms': 3, 'warmup_ms': [ms, ms], 'samples_ms': [ms] * 5,
            'declared_inputs': declarations['inputs'], 'declared_outputs': declarations['outputs'],
            'content': {'outputs': [tensor('result', [1], [1])]}, 'changed_outputs': [],
            'finite_outputs': True, 'repeat_content_exact': True,
            'execution_info': {'graph_options': {'format': 'ml_program', 'memory_pattern': True, 'specialize_shapes': False}, 'preparation': {'normalized_nodes': 0, 'transformed_nodes': 0, 'inserted_casts': 0, 'precision': 'original', 'shape_specialization': False, 'coreml_candidate': False, 'retry_safe': False, 'outputs_checkable': False, 'reasons': []}, 'attempted_calls': 7, 'requested_device': wanted['device'], 'resolved_device': wanted['device'],
                               'finite_guard': {'nonfinite_retries': 0, 'finite_recoveries': 0, 'nonfinite_cpu_retry_results': 0, 'cpu_routed_calls': 0}}}


class SourceOnlyProofTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.no_native = patch.object(proof.subprocess, 'Popen', side_effect=AssertionError('native Popen forbidden in tests'))
        self.no_native.start()
        self.addCleanup(self.no_native.stop)
        self.runner = proof.Runner.__new__(proof.Runner)
        self.runner.out, self.runner.resume = self.root, True
        self.runner.plan = synthetic_plan(self.root)
        self.runner.registration_sha = 'synthetic-registration'
        self.checker = proof.import_file(Path(__file__).parents[1] / 'frozen/check_heldout_quality.py', 'synthetic_frozen_checker')
        self.runner.checker = self.checker

    def wanted(self, stage='tune-cpu', device='cpu', worker=2):
        return proof.request(stage, 'resnet50', self.runner.plan['cases']['resnet50']['cases'][0], device, 1, worker)

    def write_cell(self, wanted, raw=None, **changes):
        directory = proof.cell_path(self.root, wanted)
        directory.mkdir(parents=True)
        raw = raw if raw is not None else native(self.runner.plan, wanted)
        with gzip.open(directory / 'native.json.gz', 'wt') as stream:
            json.dump(raw, stream)
        record = {'schema': 'mesh-onnx.fresh-heldout-graph-cell.v1', 'requested': wanted,
                  'registration_sha256': self.runner.registration_sha, 'stage_registration_sha256': 'stage',
                  'status': 'measured', 'returncode': 0, 'error': None, 'configuration_valid': True,
                  'command': proof.native_command(self.runner.plan, wanted, directory),
                  'environment': proof.process_environment(self.runner.plan, self.runner.cache(wanted['stage'], wanted['task'])),
                  'plugin_cache_empty_before': True, 'integrity': {'before': {'valid': True}, 'after': {'valid': True}},
                  'files': proof.inventory(directory)}
        record.update(changes)
        proof.write_bound(directory / 'record.json', record)
        return directory

    def test_lifecycle_has_all_fixed_cases_and_balanced_orders(self):
        jobs = self.runner.tune_jobs()
        self.assertEqual(len(jobs), 84)
        self.assertEqual({(x['task'], x['case']) for x in jobs}, {(m, c) for m in proof.MODEL_IDS for c in proof.CASE_NAMES[m]})
        self.assertEqual([x['cpu_threads'] for x in jobs if x['task'] == 'resnet50' and x['case'] == 'scan' and x['round'] == 1], list(proof.WORKERS))
        self.assertEqual([x['cpu_threads'] for x in jobs if x['task'] == 'resnet50' and x['case'] == 'scan' and x['round'] == 2], list(reversed(proof.WORKERS)))
        selected = {'models': {task: {'cpu_threads': 8} for task in proof.MODEL_IDS}}
        self.assertEqual(len(self.runner.aa_jobs(selected)), 14)
        captured = []
        with patch.object(self.runner, 'selection', return_value=selected), patch.object(self.runner, 'aa_value', return_value={}), patch.object(proof, 'read_bound', return_value={}), patch.object(self.runner, 'comparison_value', return_value={}), patch.object(self.runner, 'same_bound') as bound, patch.object(self.runner, 'schedule', side_effect=lambda stage, values: captured.extend(values)):
            self.runner.collect()
        bound.assert_called_once_with('comparison-registration.json', {})
        self.assertEqual(len(captured), 84)
        self.assertEqual([x['device'] for x in captured[:2]], ['cpu', 'ane'])
        self.assertEqual([x['device'] for x in captured[14:16]], ['ane', 'cpu'])

    def test_process_owner_recognizes_argv_not_shell_status_or_code(self):
        for command in ('/bin/zsh -lc "ps aux | rg trace_default_ane.py"',
                        'python3 -c "print(\"trace_default_ane.py\")"',
                        'rg trace_models.py README.md', 'cat /tmp/graph_bench',
                        'xctrace list devices', 'python3 unrelated.py trace_models.py'):
            self.assertFalse(proof.active_owner(command), command)
        for command in ('/usr/bin/python3 /frozen/scripts/trace_default_ane.py --out evidence',
                        'python3 -u -B /frozen/trace_models.py model.onnx',
                        'python3 -X dev /frozen/collect_default_ane_evidence.py --resume',
                        '/proof/bin/graph_bench --model original.onnx',
                        'xcrun xctrace record --template Neural', 'xctrace record --template Neural'):
            self.assertTrue(proof.active_owner(command), command)
        with patch.object(proof.subprocess, 'check_output', return_value='999999 python3 /frozen/trace_models.py --out evidence'):
            with self.assertRaises(proof.IntegrityError): proof.refuse_active_work()
        with patch.object(proof.subprocess, 'check_output', return_value='999999 /bin/zsh -lc "cat trace_models.py"'):
            proof.refuse_active_work()

    def test_default_ane_omits_worker_and_raw_flags_cpu_is_explicit(self):
        ane = self.wanted('collect', 'ane', 4)
        command = proof.native_command(self.runner.plan, ane, self.root)
        self.assertNotIn('--cpu-threads', command)
        self.assertFalse(any('diagnostic' in x or 'dimension' in x or 'raw' in x for x in command))
        cpu = proof.native_command(self.runner.plan, self.wanted(worker=12), self.root)
        self.assertEqual(cpu[-2:], ['--cpu-threads', '12'])
        with self.assertRaises(proof.IntegrityError):
            proof.native_command(self.runner.plan, self.wanted('collect', 'ane', 8), self.root)

    def test_independent_tuner_recompute_does_not_trust_stored_flag(self):
        def row(wanted):
            # Deliberately false cached flag, but independently valid metadata.
            return {'configuration_valid': False, 'recomputed_configuration_valid': True,
                    'configuration_errors': [], 'raw_native': {'samples_ms': [abs(wanted['cpu_threads'] - 8) + 1] * 5}}
        with patch.object(self.runner, 'verify_cell', side_effect=row), patch.object(self.runner, 'snapshot', side_effect=lambda x: {'requested': x}):
            selected = self.runner.recompute_selection()
        self.assertEqual(len(selected['raw_tuner_manifest']), 84)
        self.assertEqual([x['winner'] for x in selected['models'].values()], [8, 8])
        with patch.object(self.runner, 'verify_cell', return_value=None), patch.object(self.runner, 'snapshot', return_value={'status': 'MISSING'}):
            invalid = self.runner.recompute_selection()
        self.assertTrue(all(not row['selection_valid'] and row['winner'] is None and row['cpu_threads'] == 4 for row in invalid['models'].values()))
        self.assertEqual(len(self.runner.aa_jobs(invalid)), 14)

    def test_raw_worker_mislabel_is_rejected_even_with_config_true(self):
        wanted = self.wanted()
        raw = native(self.runner.plan, wanted)
        raw['cpu_threads'] = 4
        self.write_cell(wanted, raw)
        with patch.object(self.runner, 'stage_registration', return_value='stage'):
            result = self.runner.verify_cell(wanted)
        self.assertFalse(result['recomputed_configuration_valid'])
        self.assertFalse(result['configuration_flag_agrees'])
        self.assertIn('native cpu_threads differs from request', result['configuration_errors'])
        self.assertIsNotNone(proof.metrics([result] * 6)['warm_median_ms'])

    def test_tamper_partial_and_failed_cells_are_preserved_not_retried(self):
        wanted = self.wanted()
        directory = self.write_cell(wanted, returncode=9, error='native exited 9: exact failure')
        with patch.object(self.runner, 'stage_registration', return_value='stage'), patch.object(proof, 'guard', return_value={'valid': True}):
            resumed = self.runner.run_cell(wanted)
        self.assertEqual(resumed['returncode'], 9)
        self.assertFalse(resumed['recomputed_configuration_valid'])
        (directory / 'extra.txt').write_text('tampered')
        with patch.object(self.runner, 'stage_registration', return_value='stage'), self.assertRaises(proof.IntegrityError):
            self.runner.verify_cell(wanted)
        other = self.wanted(worker=4)
        proof.cell_path(self.root, other).mkdir(parents=True)
        with patch.object(self.runner, 'stage_registration', return_value='stage'), patch.object(proof, 'guard', return_value={'valid': True}), self.assertRaises(proof.PartialCheckpoint):
            self.runner.run_cell(other)

    def test_bound_lifecycle_dependencies_and_partial_snapshot_tamper(self):
        partial = self.root / 'partial'
        partial.mkdir()
        (partial / 'started.json').write_text('{}')
        snapshot = {'status': 'PARTIAL', 'directory': str(partial), 'files': proof.inventory(partial, False)}
        self.runner.verify_snapshot(snapshot)
        (partial / 'started.json').write_text('{"pid":1}')
        with self.assertRaises(proof.IntegrityError):
            self.runner.verify_snapshot(snapshot)
        path = self.root / 'immutable.json'
        proof.write_bound(path, {'status': 'before first execution'})
        self.assertEqual(proof.read_bound(path)['status'], 'before first execution')
        path.write_text('{}')
        with self.assertRaises(proof.IntegrityError):
            proof.read_bound(path)

    def test_quality_failure_cannot_filter_schedule_or_timing(self):
        jobs = self.runner.tune_jobs()
        seen = []
        with patch.object(proof, 'guard', return_value={'valid': True}), patch.object(self.runner, 'quality', side_effect=AssertionError('quality must not be consulted by schedule')), patch.object(self.runner, 'run_cell', side_effect=lambda wanted: seen.append(wanted) or {'quality': 'FAIL', 'samples_ms': [2] * 5}):
            self.runner.schedule('tune-cpu', jobs)
        self.assertEqual(seen, jobs)
        rows = [{'requested': {'round': r}, 'plugin_cache_empty_before': r == 1, 'recomputed_configuration_valid': True,
                 'quality': 'FAIL', 'raw_native': {'samples_ms': [2] * 5, 'warmup_ms': [3, 3], 'load_ms': 4, 'execution_info': {}}} for r in range(1, 7)]
        result = proof.metrics(rows)
        self.assertEqual(result['warm_median_ms'], 2)
        self.assertEqual(result['measured_processes'], 6)
        self.assertIsNone(result['execution_info_totals']['cpu_routed_calls'])
        self.assertEqual(result['first_plugin_empty_load_plus_first_ms'], 7)

    def test_original_output_contracts_and_counter_consistency(self):
        wanted = self.wanted()
        raw = native(self.runner.plan, wanted)
        self.assertFalse(proof.native_diagnostics(raw, wanted, self.runner.plan)['configuration_errors'])
        for mutation in ('shape', 'name', 'bits', 'counter', 'rawflag'):
            broken = copy.deepcopy(raw)
            if mutation == 'shape': broken['content']['outputs'][0]['shape'] = [1, 1]
            if mutation == 'name': broken['content']['outputs'][0]['name'] = 'alias'
            if mutation == 'bits': broken['content']['outputs'][0]['bits'] = []
            if mutation == 'counter': broken['execution_info']['finite_guard']['cpu_routed_calls'] = 8
            if mutation == 'rawflag': broken['raw_cpu_optimization'] = 'all'
            self.assertTrue(proof.native_diagnostics(broken, wanted, self.runner.plan)['configuration_errors'], mutation)

    def test_resolved_ane_requires_all_generic_preparation_safety_facts(self):
        wanted = self.wanted('collect', 'ane', 4)
        raw = native(self.runner.plan, wanted)
        for key in ('coreml_candidate', 'retry_safe', 'outputs_checkable'):
            raw['execution_info']['preparation'][key] = True
        self.assertFalse(proof.native_diagnostics(raw, wanted, self.runner.plan)['configuration_errors'])
        for key in ('coreml_candidate', 'retry_safe', 'outputs_checkable'):
            with self.subTest(key=key):
                broken = copy.deepcopy(raw)
                broken['execution_info']['preparation'][key] = False
                errors = proof.native_diagnostics(broken, wanted, self.runner.plan)['configuration_errors']
                self.assertIn('resolved ANE requires candidate, retry-safe and checkable preparation', errors)

    def test_original_cpu_cannot_report_whole_graph_or_numerical_fallback(self):
        wanted = self.wanted()
        raw = native(self.runner.plan, wanted)
        for counters in ({'cpu_routed_calls': 1},
                         {'cpu_routed_calls': 1, 'nonfinite_retries': 1, 'finite_recoveries': 1},
                         {'cpu_routed_calls': 1, 'nonfinite_retries': 1, 'nonfinite_cpu_retry_results': 1}):
            with self.subTest(counters=counters):
                broken = copy.deepcopy(raw)
                broken['execution_info']['finite_guard'].update(counters)
                errors = proof.native_diagnostics(broken, wanted, self.runner.plan)['configuration_errors']
                self.assertIn('original CPU requests cannot have fallback counters', errors)

    def test_requested_ane_resolved_cpu_routes_every_call_without_retries(self):
        wanted = self.wanted('collect', 'ane', 4)
        raw = native(self.runner.plan, wanted)
        raw['execution_info']['resolved_device'] = 'cpu'
        raw['execution_info']['finite_guard']['cpu_routed_calls'] = 7
        self.assertFalse(proof.native_diagnostics(raw, wanted, self.runner.plan)['configuration_errors'])
        for changes in ({'cpu_routed_calls': 0}, {'cpu_routed_calls': 6},
                        {'nonfinite_retries': 1, 'finite_recoveries': 1}):
            with self.subTest(changes=changes):
                broken = copy.deepcopy(raw)
                broken['execution_info']['finite_guard'].update(changes)
                errors = proof.native_diagnostics(broken, wanted, self.runner.plan)['configuration_errors']
                self.assertIn('resolved CPU ANE requests must route every attempted call without numerical retries', errors)

    def test_expected_outputs_proves_shared_dimensions(self):
        b = bundle(4, 128)
        contract = {'inputs': [{'name': x['name'], 'dtype': 'INT64', 'shape': ['B', 'S']} for x in b['inputs']],
                    'outputs': [{'name': 'last_hidden_state', 'dtype': 'FLOAT', 'shape': ['B', 'S', 384]}]}
        self.assertEqual(proof.expected_outputs(contract, b)[0]['shape'], [4, 128, 384])
        b['inputs'][0]['shape'] = [1, 512]
        with self.assertRaises(proof.IntegrityError): proof.expected_outputs(contract, b)

    def graph_record(self, outputs, changes=None):
        changes = changes or []
        return {'content': {'outputs': outputs}, 'changed_outputs': changes, 'model': '/original/model.onnx',
                'device': 'cpu', 'finite_outputs': True, 'repeat_content_exact': not changes, 'warmup_ms': [1, 1], 'samples_ms': [1] * 5}

    def test_classifier_initial_and_changed_snapshots_are_all_checked(self):
        b = {'inputs': [{'name': 'data', 'dtype': 'float32', 'shape': [1, 3, 224, 224], 'data': [1] * (3 * 224 * 224)}]}
        values = list(reversed(range(1000)))
        reference = self.graph_record([tensor('original-output', [1, 1000], values)])
        changed = values[:]
        changed[10] = 2000
        candidate = self.graph_record(reference['content']['outputs'], [{'iteration': 1, 'outputs': [tensor('original-output', [1, 1000], changed)]}])
        adapted = adapter.adapt(candidate, b, 'classifier', self.checker)
        self.assertEqual(adapted['content']['outputs'][0]['name'], 'original-output')
        self.assertEqual(len(adapted['changed_outputs']), 1)
        result = adapter.compare('classifier', reference, reference, candidate, b, self.checker)
        self.assertEqual(result['verdict'], 'FAIL')
        self.assertEqual(len(result['postprocessed_candidate_snapshots']), 2)

    def test_masked_f32_pooling_and_singleton_missing_gallery(self):
        b = bundle()
        b['inputs'][1]['data'] = [1, 1] + [0] * 30
        values = [3, 0, 0, 4] + [100, -100] * 30
        raw = self.graph_record([tensor('last_hidden_state', [1, 32, 2], values)])
        derived = adapter.derive('embedding', raw['content']['outputs'], b, self.checker)
        self.assertEqual(derived['pooled_embeddings'][0], [adapter.f32(.6), adapter.f32(.8)])
        result = adapter.compare('embedding', raw, raw, raw, b, self.checker)
        self.assertEqual(result['verdict'], 'UNPROVEN')
        self.assertIn('gallery', str(result).lower())

    def test_full_cosine_matrix_and_cross_padding_rank_change(self):
        b = bundle(4)
        directions = [[1, 0], [3, 1], [1, 5], [-1, .1]]
        values = [value for direction in directions for _ in range(32) for value in direction]
        raw = self.graph_record([tensor('last_hidden_state', [4, 32, 2], values)])
        result = adapter.compare('embedding', raw, raw, raw, b, self.checker)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(len(result['postprocessed_candidate_snapshots'][0]['derived']['cosine_similarities']), 4)
        self.assertEqual(adapter.cross_case([result], True)['verdict'], 'PASS')
        drift = copy.deepcopy(result)
        drift['decision_signature']['ordered_neighbors'][0] = list(reversed(drift['decision_signature']['ordered_neighbors'][0]))
        self.assertEqual(adapter.cross_case([result, drift], True)['verdict'], 'FAIL')

    def test_missing_case_never_shrinks_aggregate_denominator(self):
        models = {task: {'cases': {name: {'devices': {device: {'round_medians_ms': [2 if device == 'cpu' else 1] * 6} for device in ('cpu', 'ane')}} for name in proof.CASE_NAMES[task]}} for task in proof.MODEL_IDS}
        first = proof.bootstrap_intervals(models, {'draws': 10, 'seed': 0})
        self.assertEqual(first['supplement_suite'], [2, 2])
        models['resnet50']['cases']['math']['devices']['ane']['round_medians_ms'][0] = None
        incomplete = proof.bootstrap_intervals(models, {'draws': 10, 'seed': 0})
        self.assertIsNone(incomplete['models']['resnet50'])
        self.assertIsNone(incomplete['supplement_suite'])
        self.assertIsNotNone(incomplete['models']['minilm-l12'])

    def test_source_or_input_integrity_change_hard_stops(self):
        artifact = self.root / 'bound'
        artifact.write_text('original')
        plan = {'source_files': [proof.fingerprint(artifact)], 'fingerprints': [], 'environment': proof.environment()}
        proof.guard(plan)
        artifact.write_text('changed')
        with self.assertRaises(proof.IntegrityError): proof.guard(plan)


if __name__ == '__main__':
    unittest.main()
