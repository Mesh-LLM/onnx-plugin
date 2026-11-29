"""Synthetic source proposal; execution PENDING. Every test forbids native Popen."""
from collections import Counter
import copy
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import collect_placement_usage as collector
from placement_usage_assessment import placement_assessment, STATIC_CHECKS


MODEL = 'graph/MID/0_dynamic_mlprogram/model/compiled_model.mlmodelc'


def qualified(placement, cpu, ane, selected):
    return {'selected_threads_valid': selected, 'cpu_trace_cpu_only': placement['cpu_only'],
            'executed_coreml_events_present': placement['provider_events'].get('CoreMLExecutionProvider', 0) > 0,
            'all_executed_partitions_joined': bool(placement['strict_executed_partitions']) and not any(placement[key] for key in
                ('unmatched_executed_partitions', 'strict_unmatched_executed_partitions', 'ambiguous_executed_partitions', 'malformed_coreml_events', 'malformed_model_paths')),
            'ane_preferred_operations_present': placement['executed_preferred_device_counts'].get('ane', 0) > 0,
            'no_gpu_or_unexpected_provider': not placement['gpu_ops'] and not placement['unexpected_providers'] and not placement['unknown_preferred_devices'],
            'compute_units_cpu_and_ane': placement['compute_units'] == 'CPUAndNeuralEngine',
            'cpu_hardware_predictions_zero': cpu['prediction_intervals'] == 0,
            'ane_hardware_predictions_positive': ane['prediction_intervals'] > 0}


def joiner(raw, root, cpu_counts):
    """Synthetic strict join; production always injects the unchanged frozen join."""
    counts, executed_counts, joined = Counter(), Counter(), []
    keys = []
    for model in raw['models']:
        parts = Path(model['model']).parts
        key = (parts[0], parts[1], parts[2].split('_')[0])
        keys.append(key)
        devices = Counter(op['preferred_device'] for op in model['operations'])
        counts.update(devices)
        if key == ('graph', 'MID', '0'):
            joined.append({'compiled_model': model['model']})
            executed_counts.update(devices)
    matched = ('graph', 'MID', '0') in keys
    return {'compute_units': raw['compute_units'], 'provider_events': {'CoreMLExecutionProvider': 1},
            'cpu_only': set(cpu_counts) == {'CPUExecutionProvider'}, 'gpu_ops': counts['gpu'],
            'unexpected_providers': sorted(set(cpu_counts) - {'CPUExecutionProvider'}),
            'unknown_preferred_devices': sorted(device for device in counts if device not in ('cpu', 'ane', 'gpu')),
            'strict_executed_partitions': [('graph', 'MID', '0')],
            'unmatched_executed_partitions': [] if matched else [('graph', '0')],
            'strict_unmatched_executed_partitions': [] if matched else [('graph', 'MID', '0')],
            'ambiguous_executed_partitions': [('graph', 'MID', '0')] if keys.count(('graph', 'MID', '0')) > 1 else [],
            'malformed_coreml_events': [], 'malformed_model_paths': [],
            'executed_preferred_device_counts': dict(executed_counts), 'joined_models': joined}


class ForbiddenNativeTest(unittest.TestCase):
    def setUp(self):
        self.native = patch.object(subprocess, 'Popen', side_effect=AssertionError('native Popen forbidden'))
        self.native.start(); self.addCleanup(self.native.stop)


class AssessmentTests(ForbiddenNativeTest):
    def setUp(self):
        super().setUp()
        self.old = {'compute_units': 'CPUAndNeuralEngine', 'models': [{'model': MODEL, 'operations': [
            {'operation': 'const', 'preferred_device': 'unknown'},
            {'operation': 'const', 'preferred_device': 'unknown'},
            {'operation': 'matmul', 'preferred_device': 'ane'},
            {'operation': 'transpose', 'preferred_device': 'cpu'}]}]}
        self.new = {'schema': 'mesh-onnx.compute-plan-usage.v1', 'compute_units': 'CPUAndNeuralEngine', 'models': [
            {'model': MODEL, 'operations': [
                {'operation': 'const', 'structure_path': 'function/main/op/0', 'usage_available': False, 'preferred_device': 'unavailable', 'supported_devices': []},
                {'operation': 'matmul', 'structure_path': 'function/main/op/1', 'usage_available': True, 'preferred_device': 'ane', 'supported_devices': ['cpu', 'ane', 'gpu']},
                {'operation': 'const', 'structure_path': 'function/other/op/0', 'usage_available': False, 'preferred_device': 'unavailable', 'supported_devices': []},
                {'operation': 'transpose', 'structure_path': 'function/main/op/2', 'usage_available': True, 'preferred_device': 'cpu', 'supported_devices': ['cpu']}]}]}

    def assess(self, new=None, old=None, **kwargs):
        return placement_assessment(new or self.new, old or self.old, Path('/synthetic/profiles'), {'CPUExecutionProvider': 1},
                                    joiner=joiner, qualified_checks=qualified, **kwargs)

    def test_nil_usage_preserves_old_failure_and_stays_unassigned(self):
        result = self.assess()
        self.assertEqual(result['verdict'], 'BOUND_PARTIAL_PLACEMENT')
        self.assertFalse(result['old_strict_static_checks']['no_gpu_or_unexpected_provider'])
        self.assertIn('unavailable', result['joined_placement']['unknown_preferred_devices'])
        self.assertEqual(result['unassigned_operations']['executed_total'], 2)
        self.assertEqual(result['unassigned_operations']['by_type'], {'const': 2})
        self.assertEqual(result['executed_available_preferred_counts'], {'ane': 1, 'cpu': 1})
        self.assertEqual(result['supported_device_capabilities']['gpu'], 1)
        self.assertEqual(result['hardware_evidence'], 'UNPROVEN')

    def test_multiset_handles_traversal_order_but_never_drops_duplicates(self):
        new = copy.deepcopy(self.new); new['models'][0]['operations'].reverse()
        self.assertEqual(self.assess(new)['verdict'], 'BOUND_PARTIAL_PLACEMENT')
        new['models'][0]['operations'].pop()
        self.assertEqual(self.assess(new)['verdict'], 'UNPROVEN')

    def test_legacy_names_are_compared_when_available(self):
        old, new = copy.deepcopy(self.old), copy.deepcopy(self.new)
        for op in old['models'][0]['operations']:
            op['name'] = 'layer-' + op['operation']
        for op in new['models'][0]['operations']:
            op['name'] = 'layer-' + op['operation']
        self.assertEqual(self.assess(new, old)['verdict'], 'BOUND_PARTIAL_PLACEMENT')
        new['models'][0]['operations'][0]['name'] = 'wrong-layer'
        self.assertEqual(self.assess(new, old)['verdict'], 'UNPROVEN')

    def test_preferred_gpu_and_future_enum_fail_supported_gpu_is_only_capability(self):
        for device in ('gpu', 'unknown_enum'):
            old, new = copy.deepcopy(self.old), copy.deepcopy(self.new)
            old['models'][0]['operations'][2]['preferred_device'] = 'unknown' if device == 'unknown_enum' else device
            op = new['models'][0]['operations'][1]
            op['preferred_device'] = device; op['supported_devices'] = [device]
            self.assertEqual(self.assess(new, old)['verdict'], 'UNPROVEN')
        new = copy.deepcopy(self.new)
        new['models'][0]['operations'][1]['supported_devices'].append('unknown_enum')
        result = self.assess(new)
        self.assertFalse(result['assessment_integrity_checks']['no_unrecognized_compute_device_enum'])
        self.assertEqual(result['verdict'], 'UNPROVEN')

    def test_bad_nil_schema_or_duplicate_structure_paths_fail(self):
        for field, value in (('preferred_device', 'cpu'), ('supported_devices', ['cpu']), ('usage_available', 0)):
            new = copy.deepcopy(self.new); new['models'][0]['operations'][0][field] = value
            self.assertEqual(self.assess(new)['verdict'], 'UNPROVEN')
        new = copy.deepcopy(self.new)
        new['models'][0]['operations'][2]['structure_path'] = new['models'][0]['operations'][0]['structure_path']
        self.assertEqual(self.assess(new)['verdict'], 'UNPROVEN')

    def test_model_set_identity_cpu_control_config_and_other_static_gates_survive(self):
        new, old = copy.deepcopy(self.new), copy.deepcopy(self.old)
        for raw in (new, old): raw['models'][0]['model'] = MODEL.replace('/MID/', '/OTHER/')
        self.assertFalse(self.assess(new, old)['revised_static_checks']['all_executed_partitions_joined'])
        new = copy.deepcopy(self.new); new['models'][0]['model'] = MODEL.replace('/MID/', '/OTHER/')
        self.assertEqual(self.assess(new)['verdict'], 'UNPROVEN')
        new = copy.deepcopy(self.new); new['compute_units'] = 'all'
        self.assertFalse(self.assess(new)['revised_static_checks']['compute_units_cpu_and_ane'])
        self.assertEqual(self.assess(selected_valid=False)['verdict'], 'UNPROVEN')

    def test_frozen_check_contract_rejects_missing_extra_or_truthy_values(self):
        def missing(*args):
            result = qualified(*args); result.pop('cpu_trace_cpu_only'); return result
        def extra(*args): return dict(qualified(*args), extra_frozen_gate=False)
        def truthy(*args): return dict(qualified(*args), cpu_trace_cpu_only=1)
        for factory in (missing, extra, truthy):
            result = placement_assessment(self.new, self.old, Path('/profiles'), {'CPUExecutionProvider': 1},
                                         joiner=joiner, qualified_checks=factory)
            self.assertEqual(set(result['revised_static_checks']), STATIC_CHECKS)
            self.assertTrue(all(type(value) is bool for value in result['revised_static_checks'].values()))
            self.assertFalse(result['assessment_integrity_checks']['strict_frozen_static_check_contract_available'])
            self.assertEqual(result['verdict'], 'UNPROVEN')


class LifecycleTests(ForbiddenNativeTest):
    def setUp(self):
        super().setUp()
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.collection = collector.Collection.__new__(collector.Collection)
        self.collection.out = self.root
        self.collection.args = SimpleNamespace(resume=True)
        self.collection.registration = {'synthetic': True}
        self.case = {'task': 'clip', 'case': {'case': 'scan'}}

    def test_completed_failures_are_not_retried_and_partials_are_untouched(self):
        directory = self.root / 'inspections/clip/scan'; directory.mkdir(parents=True)
        (directory / 'inspector.log').write_text('exact inspector crash')
        record = {'status': 'FAILED', 'registration_sha256': collector.value_sha(self.collection.registration),
                  'case_binding': self.case, 'errors': ['exact inspector crash'],
                  'files': collector.inventory(directory)}
        collector.write_bound(directory / 'checkpoint.json', record)
        self.assertEqual(self.collection.collect_case(self.case), record)
        (directory / 'extra').write_text('changed')
        with self.assertRaises(collector.ProvenanceError): self.collection.collect_case(self.case)
        partial = self.root / 'inspections/clip/partial'; partial.mkdir()
        with self.assertRaises(collector.PartialAttempt):
            self.collection.collect_case({'task': 'clip', 'case': {'case': 'partial'}})
        self.assertEqual(list(partial.iterdir()), [])

    def test_inspector_failure_keeps_exact_error_and_next_case_still_runs(self):
        self.collection.registration = {'tools': {'inspector': {'path': '/synthetic/inspector'}},
            'environment': {}, 'repository': str(self.root), 'timeout_seconds': 1}
        self.collection.case_guard = lambda case: {'valid': True}
        self.collection.owner = SimpleNamespace()
        self.collection.assessment = lambda raw, case: {'model_paths': [MODEL], 'verdict': 'BOUND_PARTIAL_PLACEMENT'}
        def run(command, directory, name, env, cwd, timeout, commands, stdout=None):
            commands.append({'command': command})
            (directory / 'inspector.log').write_text('retained')
            if directory.name == 'bad':
                stdout.write_text('{')
                raise RuntimeError('inspector exited 7: exact failure')
            collector.write_new(stdout, {'models': []})
        self.collection.core = SimpleNamespace(run_owned=run)
        with patch.object(collector, 'refuse_active_work'):
            results = [self.collection.collect_case({'task': 'clip', 'case': {'case': name},
                        'compiled_root': '/synthetic/models', 'compiled_model_paths': [MODEL],
                        'original_cache_directory': '/synthetic/cache'}) for name in ('bad', 'good')]
        self.assertEqual([row['status'] for row in results], ['FAILED', 'COMPLETE'])
        self.assertIn('exited 7', results[0]['errors'][0])
        self.assertIn('placement-usage.json', results[0]['files'])

    def test_inventory_detects_content_and_exact_model_set_changes(self):
        root = self.root / 'models'; model = root / MODEL; model.mkdir(parents=True)
        data = model / 'data'; data.write_bytes(b'original')
        before = collector.inventory(root)
        self.assertEqual(collector.compiled_models(root), [MODEL])
        data.write_bytes(b'changed')
        self.assertNotEqual(collector.inventory(root), before)


if __name__ == '__main__':
    unittest.main()
