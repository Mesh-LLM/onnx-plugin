"""Synthetic quality-combination tests. No inference, native tools or files."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from audit_v14_instrumented_quality import aggregate, check_output, depth_agreement, expected_slots


class InstrumentedQualityTests(unittest.TestCase):
    def setUp(self):
        self.screen = {'verdict': 'UNPROVEN', 'cpu_aa': [{'task_decisions_pass': True}],
                       'candidate_checks': [{'task_decisions_pass': True}]}
        self.known = {'original', 'reviewed'}

    def test_exact_reference_and_reviewed_candidate_maps_can_reuse_review(self):
        result = depth_agreement(self.screen, ['original', 'reviewed'], self.known, str)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(self.screen['verdict'], 'UNPROVEN')

    def test_one_unreviewed_changed_map_keeps_entire_record_unproven(self):
        result = depth_agreement(self.screen, ['reviewed', 'new-map'], self.known, str)
        self.assertEqual(result['verdict'], 'UNPROVEN')
        self.assertFalse(result['exact_reviewed_maps'])

    def test_review_identity_never_overrides_failed_task_decisions(self):
        for group in ('cpu_aa', 'candidate_checks'):
            broken = copy.deepcopy(self.screen)
            broken[group][0]['task_decisions_pass'] = False
            self.assertEqual(depth_agreement(broken, ['reviewed'], self.known, str)['verdict'], 'UNPROVEN')
        broken = dict(self.screen, verdict='FAIL')
        self.assertEqual(depth_agreement(broken, ['reviewed'], self.known, str)['verdict'], 'FAIL')

    def test_missing_screens_or_outputs_cannot_pass(self):
        for group in ('cpu_aa', 'candidate_checks'):
            broken = copy.deepcopy(self.screen)
            broken[group] = []
            self.assertEqual(depth_agreement(broken, ['reviewed'], self.known, str)['verdict'], 'UNPROVEN')
        self.assertEqual(depth_agreement(self.screen, [], self.known, str)['verdict'], 'UNPROVEN')

    def test_any_failure_is_retained_and_empty_coverage_is_unproven(self):
        self.assertEqual(aggregate(['PASS', 'FAIL', 'UNPROVEN']), 'FAIL')
        self.assertEqual(aggregate(['PASS', 'UNPROVEN']), 'UNPROVEN')
        self.assertEqual(aggregate([]), 'UNPROVEN')
        self.assertEqual(aggregate(['PASS', 'PASS']), 'PASS')

    def test_truncated_output_failure_does_not_suppress_next_output(self):
        def require(condition, message):
            if not condition: raise RuntimeError(message)
        def read(path):
            if path.name == 'truncated.json': return json.loads('{')
            return {'task': 'clip', 'device': 'ane'}
        core = SimpleNamespace(read=read, require=require)
        runner = SimpleNamespace(quality=lambda *args: {'verdict': 'PASS'})
        results = [check_output(Path(name), core, runner, {}, 'clip', {'case': 'scan'}, 'ane', {}, {})
                   for name in ('truncated.json', 'complete.json')]
        self.assertEqual([row[0]['verdict'] for row in results], ['FAIL', 'PASS'])
        self.assertIn('JSONDecodeError', results[0][1][0])

    def test_invalid_depth_history_is_retained_as_failure(self):
        core = SimpleNamespace(read=lambda p: {'task': 'depth', 'device': 'ane'},
                               require=lambda condition, message: self.assertTrue(condition), value_sha=str)
        def invalid(native): raise ValueError('invalid duplicate iteration')
        helper = SimpleNamespace(snapshots=invalid)
        runner = SimpleNamespace(quality=lambda *args: {'verdict': 'FAIL', 'reason': 'history invalid'})
        result, errors = check_output(Path('engine.json'), core, runner, {}, 'depth', {'case': 'scan'}, 'ane', {'tasks': helper}, {})
        self.assertEqual(result['verdict'], 'FAIL')
        self.assertIn('invalid duplicate iteration', errors[0])

    def test_missing_selected_confirmation_output_stays_in_expected_coverage(self):
        def require(condition, message):
            if not condition: raise RuntimeError(message)
        cases = {('clip', 'scan'): {}, ('depth', 'math'): {}}
        selection = {'selected': [{'task': 'clip', 'case': {'case': 'scan'}}]}
        expected = expected_slots('primary', 'confirmation', cases, selection, require)
        primary_only = {row for row in expected if row[0] == 'primary'}
        self.assertEqual(expected - primary_only,
                         {('confirmation', 'hardware', 'clip', 'scan', device) for device in ('cpu', 'ane')})
        for invalid in ({'selected': selection['selected'] * 2},
                        {'selected': [{'task': 'unknown', 'case': {'case': 'scan'}}]}):
            with self.assertRaises(RuntimeError): expected_slots('primary', 'confirmation', cases, invalid, require)


if __name__ == '__main__':
    unittest.main()
