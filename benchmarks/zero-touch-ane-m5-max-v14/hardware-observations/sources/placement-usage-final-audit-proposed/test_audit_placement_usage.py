"""Pure synthetic tests; no registered helper import or device call in fixtures."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import audit_placement_usage as audit


def assessment(paths):
    return {'schema': 'mesh-onnx.placement-usage-assessment.v1', 'verdict': 'BOUND_PARTIAL_PLACEMENT',
            'revised_static_checks': {key: True for key in audit.STATIC},
            'assessment_integrity_checks': {key: True for key in audit.INTEGRITY},
            'old_strict_static_checks': {key: key != 'no_gpu_or_unexpected_provider' for key in audit.STATIC},
            'model_paths': paths, 'per_model': {path: {} for path in paths},
            'hardware_evidence': 'UNPROVEN', 'speed_claim': 'UNPROVEN', 'complete_internal_cpu_fallback_quantification': 'UNPROVEN'}


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.native = patch('subprocess.Popen', side_effect=AssertionError('native Popen forbidden'))
        self.native.start(); self.addCleanup(self.native.stop)
        self.cases, self.rows = [], []
        for index in range(22):
            name = 'case-' + str(index); task = 'synthetic'
            originals = {}
            for role in ('cpu', 'ane', 'placement'):
                directory = self.root / 'originals' / name / role; directory.mkdir(parents=True)
                (directory / 'original.bin').write_text(role)
                originals[role] = {'directory': str(directory)}
            compiled = Path(originals['ane']['directory']) / 'ort/models'
            model = compiled / 'graph/MID/0_node/model.mlmodelc'; model.mkdir(parents=True)
            (model / 'data.bin').write_text('original compiled bytes')
            paths = ['graph/MID/0_node/model.mlmodelc']
            case = {'task': task, 'case': {'case': name}, 'originals': originals, 'compiled_root': str(compiled), 'compiled_model_paths': paths}
            self.cases.append(case)
        self.registration = {'cases': self.cases, 'tools': {'python': audit.fingerprint(audit.sys.executable)}}
        audit.write_bound(self.root / 'collection-plan.json', self.registration)
        for case in self.cases:
            directory = self.root / 'inspections' / case['task'] / case['case']['case']; directory.mkdir(parents=True)
            actual = assessment(case['compiled_model_paths'])
            (directory / 'placement-usage.json').write_text(json.dumps(actual))
            state = {'valid': True}
            record = {'schema': 'mesh-onnx.placement-usage-checkpoint.v1', 'status': 'COMPLETE', 'errors': [],
                      'registration_sha256': audit.value_sha(self.registration), 'case_binding': case,
                      'integrity': {'before': state, 'after': state}, 'assessment': actual}
            audit.write_bound(directory / 'checkpoint.json', record)
            self.rows.append({'task': case['task'], 'case': case['case']['case'], 'status': 'COMPLETE',
                              'checkpoint_sha256': audit.sha(directory / 'checkpoint.json'), 'assessment': actual})
        self.collection = SimpleNamespace(out=self.root, registration=self.registration,
            plan={'cases': {'synthetic': [case['case'] for case in self.cases]}},
            global_guard=lambda **kw: {'valid': True}, case_guard=lambda case: {'valid': True},
            checkpoint=lambda case: audit.read_bound(self.root / 'inspections' / case['task'] / case['case']['case'] / 'checkpoint.json'),
            assessment=lambda raw, case: raw)
        self.summary = {'schema': 'mesh-onnx.placement-usage-summary.v1', 'placement_evidence': 'BOUND_PARTIAL_PLACEMENT',
                        'registration_sha256': audit.sha(self.root / 'collection-plan.json'), 'rows': self.rows}
        self.bound = self.root / 'bound-source-or-tool'; self.bound.write_text('registered')
        self.bindings = [audit.fingerprint(self.bound)]

    def test_complete_exact_suite_passes_and_seals_all_inventories(self):
        result = audit.audit_collection(self.collection, self.summary, self.bindings)
        self.assertEqual(result['suite_before'], result['suite_after'])
        self.assertEqual(len(result['case_keys']), 22)
        self.assertEqual(len(result['suite_before']['synthetic/case-0']['inventory_roots']), 5)

    def test_late_mutation_after_an_earlier_case_is_rejected(self):
        changed = Path(self.cases[0]['compiled_root']) / self.cases[0]['compiled_model_paths'][0] / 'data.bin'
        def recompute(raw, case):
            if case['case']['case'] == 'case-20': changed.write_text('late mutation of earlier inspected case')
            return raw
        self.collection.assessment = recompute
        with self.assertRaisesRegex(audit.AuditError, 'late mutation'): audit.audit_collection(self.collection, self.summary, self.bindings)

    def test_missing_extra_duplicate_summary_keys_rejected(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]], self.rows[:-1] + [dict(self.rows[-1], case='extra')]):
            with self.subTest(rows=len(rows)), self.assertRaises(audit.AuditError):
                audit.audit_collection(self.collection, dict(self.summary, rows=rows), self.bindings)

    def test_truthy_missing_extra_and_changed_static_checks_rejected(self):
        case = self.cases[0]
        for field in ('revised_static_checks', 'assessment_integrity_checks'):
            for value in (1, 'True', False, None):
                broken = assessment(case['compiled_model_paths']); key = next(iter(broken[field])); broken[field][key] = value
                with self.subTest(field=field, value=value), self.assertRaises(audit.AuditError): audit.validate_assessment(broken, case)
            for checks in ({}, dict(assessment(case['compiled_model_paths'])[field], cpu_hardware_predictions_zero=True)):
                broken = assessment(case['compiled_model_paths']); broken[field] = checks
                with self.assertRaises(audit.AuditError): audit.validate_assessment(broken, case)
        broken = assessment(case['compiled_model_paths']); broken['old_strict_static_checks']['cpu_trace_cpu_only'] = False
        with self.assertRaises(audit.AuditError): audit.validate_assessment(broken, case)

    def test_negative_static_gate_is_integrity_pass_and_never_qualified(self):
        case = self.cases[0]; actual = assessment(case['compiled_model_paths'])
        actual['revised_static_checks']['ane_preferred_operations_present'] = False
        actual['old_strict_static_checks']['ane_preferred_operations_present'] = False
        actual['verdict'] = 'UNPROVEN'
        directory = self.root / 'inspections/synthetic/case-0'
        record = audit.read_bound(directory / 'checkpoint.json'); record['assessment'] = actual
        (directory / 'placement-usage.json').write_text(json.dumps(actual))
        (directory / 'checkpoint.json').write_bytes(audit.encoded(record))
        (directory / 'checkpoint-integrity.json').write_bytes(audit.encoded({'sha256': audit.sha(directory / 'checkpoint.json')}))
        self.rows[0].update(assessment=actual, checkpoint_sha256=audit.sha(directory / 'checkpoint.json'))
        self.summary['placement_evidence'] = 'UNPROVEN'
        result = audit.audit_collection(self.collection, self.summary, self.bindings)
        self.assertEqual(result['audit_integrity'], 'PASS')
        self.assertEqual(result['placement_qualification'], 'UNPROVEN')
        self.assertIn('ane_preferred_operations_present', result['assessments'][0]['failed_static_checks'])

    def test_canonical_tuple_list_identity_only_and_reconstructed_summary(self):
        case = self.cases[0]; actual = assessment(case['compiled_model_paths'])
        actual['joined_placement'] = {'partitions': [['graph', 'MID', '0']]}
        directory = self.root / 'inspections/synthetic/case-0'
        record = audit.read_bound(directory / 'checkpoint.json'); record['assessment'] = actual
        (directory / 'placement-usage.json').write_text(json.dumps(actual))
        (directory / 'checkpoint.json').write_bytes(audit.encoded(record))
        (directory / 'checkpoint-integrity.json').write_bytes(audit.encoded({'sha256': audit.sha(directory / 'checkpoint.json')}))
        self.rows[0].update(assessment=actual, checkpoint_sha256=audit.sha(directory / 'checkpoint.json'))
        def recompute(raw, case):
            if 'joined_placement' in raw: raw['joined_placement']['partitions'] = [tuple(row) for row in raw['joined_placement']['partitions']]
            return raw
        self.collection.assessment = recompute
        self.assertEqual(audit.audit_collection(self.collection, self.summary, self.bindings)['audit_integrity'], 'PASS')
        self.assertFalse(audit.same_json({'gate': True}, {'gate': 1}))
        registration = dict(self.registration, original_registration_sha256='original-registration', original_summary={'sha256': 'original-summary'}, source_sha256='source', plan_sha256='plan')
        reconstructed = audit.checkpoint_summary(self.collection, registration, {'path': '/original/failed.log', 'sha256': 'failure'})
        self.assertTrue(reconstructed['read_only_reconstruction'])
        self.assertEqual(len(reconstructed['rows']), 22)
        self.assertEqual(reconstructed['original_report_failure']['sha256'], 'failure')

    def test_failed_partial_or_extra_checkpoint_cannot_pass(self):
        directory = self.root / 'inspections/synthetic/case-0'
        record = audit.read_bound(directory / 'checkpoint.json'); record['status'] = 'FAILED'
        # Preserve a failed record with valid hashes: status itself must reject it.
        (directory / 'checkpoint.json').write_bytes(audit.encoded(record))
        (directory / 'checkpoint-integrity.json').write_bytes(audit.encoded({'sha256': audit.sha(directory / 'checkpoint.json')}))
        with self.assertRaises(audit.AuditError): audit.audit_collection(self.collection, self.summary, self.bindings)
        (directory / 'checkpoint.json').unlink()
        with self.assertRaises(audit.AuditError): audit.audit_collection(self.collection, self.summary, self.bindings)
        extra = self.root / 'inspections/extra/unknown'; extra.mkdir(parents=True)
        with self.assertRaises(audit.AuditError): audit.inspection_layout(self.collection, {('synthetic', case['case']['case']) for case in self.cases})

    def test_bound_summary_source_tool_change_during_recompute_rejected(self):
        def recompute(raw, case):
            if case['case']['case'] == 'case-20': self.bound.write_text('changed registered source/tool/summary')
            return raw
        self.collection.assessment = recompute
        with self.assertRaisesRegex(audit.AuditError, 'bound source/tool'): audit.audit_collection(self.collection, self.summary, self.bindings)

    def test_reusable_verifier_rejects_later_inventory_and_binding_changes(self):
        result = audit.audit_collection(self.collection, self.summary, self.bindings)
        # A minimal synthetic live-source inventory follows the frozen rule.
        repo = self.root / 'repo'
        for relative in ('Cargo.toml', 'Cargo.lock', 'docs/ane-zero-touch-protocol.md', 'docs/ANE.md'):
            path = repo / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('source')
        artifact = dict(result, schema='mesh-onnx.placement-usage-final-audit.v1', verdict='PASS',
            bindings=self.bindings + [audit.fingerprint(self.root / 'collection-plan.json'), audit.fingerprint(self.root / 'collection-plan-integrity.json')],
            environment=audit.environment(), python_version=audit.sys.version, registration=audit.fingerprint(self.root / 'collection-plan.json'),
            inspection_layout=audit.inventory_seal(self.root / 'inspections'),
            live_source_inventory={'repository': str(repo), 'files_sha256': audit.live_sources(repo)})
        path = self.root / 'audit.json'; audit.write_bound(path, artifact)
        self.assertEqual(audit.verify_audit_artifact(path)['verdict'], 'PASS')
        self.bound.write_text('changed tool')
        with self.assertRaises(audit.AuditError): audit.verify_audit_artifact(path)
        self.bound.write_text('registered')
        earlier = Path(self.cases[0]['compiled_root']) / self.cases[0]['compiled_model_paths'][0] / 'data.bin'
        earlier.write_text('changed compiled contents')
        with self.assertRaises(audit.AuditError): audit.verify_audit_artifact(path)


if __name__ == '__main__': unittest.main()
