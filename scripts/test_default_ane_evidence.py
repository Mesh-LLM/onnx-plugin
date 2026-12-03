"""Synthetic evidence gates. Never launch native processes."""
from collections import Counter
import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ane_fallback_evidence as fallback
import collect_default_ane_evidence as evidence
import trace_default_ane as wrapper


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def raw(path, content=b'synthetic'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return evidence.fingerprint(path)


def cases():
    return {task: [{'case': f'case-{index}'} for index in range(count)] for task, count in
            zip(evidence.MODELS, (6, 3, 3, 3, 3, 4))}


class FrozenFixture:
    """Small on-disk lifecycle fixture; real file hashes, no native programs."""
    def __init__(self, root):
        # Match Collection's canonical path contract (macOS /var is a symlink).
        root = root.resolve()
        self.run, self.repo = root / 'run', root / 'repo'
        self.run.mkdir()
        driver = raw(self.repo / 'scripts/benchmark_default_ane.py', b'# synthetic frozen driver')
        raw(self.run / 'source/scripts/benchmark_default_ane.py', b'# synthetic frozen driver')
        raw(self.run / 'default-proof-collector.py', b'# synthetic frozen driver')
        put(self.run / 'default-proof-collector-integrity.json', {'sha256': driver['sha256']})
        asset = raw(self.repo / 'assets/depth/model.onnx')
        image = raw(self.repo / 'inputs/image.bin')
        binaries = {name: raw(self.run / 'bin' / name) for name in ('models_bench', 'heldout_bench')}
        self.plan = {'repository': str(self.repo), 'source_sha256': 'generic-new-source', 'source_freeze': {'kind': 'explicit_source_hash', 'sha256': 'generic-new-source'},
            'source_files_sha256': {'scripts/benchmark_default_ane.py': driver['sha256']},
            'cases': cases(), 'round_order': [['cpu', 'ane'] if i % 2 == 0 else ['ane', 'cpu'] for i in range(6)],
            'input_files': [image], 'asset_files': [asset], 'thread_search': [1, 2, 4],
            'assets': {task: {'directory': str(self.repo / 'assets' / task)} for task in evidence.MODELS},
            'binaries': {name: {'artifact': 'bin/' + name, 'bytes': item['bytes'], 'sha256': item['sha256']} for name, item in binaries.items()}}
        put(self.run / 'plan.json', self.plan)
        self.plan_sha = evidence.sha(self.run / 'plan.json')
        selected = {'plan_sha256': self.plan_sha, 'mode': 'cpu-only', 'models': {task: {'cpu': {'cpu_threads': 2, 'selection_valid': True}} for task in evidence.MODELS}}
        put(self.run / 'thread-selection.json', selected)
        put(self.run / 'thread-selection-integrity.json', {'sha256': evidence.sha(self.run / 'thread-selection.json')})
        self.selection = selected
        put(self.run / 'aa-registration.json', {'synthetic': True})
        put(self.run / 'aa-registration-integrity.json', {'sha256': evidence.sha(self.run / 'aa-registration.json')})
        put(self.run / 'stage-events/aa.json', {'completed': True})
        self.bench = SimpleNamespace(HELDOUT={'mobilenet', 'minilm'}, verify_file=self.verify_file,
            verify_record=self.verify_record, usable=lambda row: row['status'] == 'measured' and row['configuration_valid'],
            read=self.read, native_command=self.command, validate_native=self.validate_native)
        for task in evidence.MODELS:
            for case in self.plan['cases'][task]:
                for repeat in (1, 2):
                    self.cell('aa', task, case, 'cpu', f'cpu-{repeat}')
                for index in range(1, 7):
                    for device in evidence.DEVICES:
                        self.cell('default-proof', task, case, device, f'r{index}-{device}')
        self.registered = {'schema': 'mesh-onnx.default-proof-plan.v1', 'plan_sha256': self.plan_sha,
            'thread_selection_sha256': evidence.sha(self.run / 'thread-selection.json'), 'source_sha256': self.plan['source_sha256'],
            'default_cpu_threads': 4, 'rounds': 6, 'warmups': 2, 'iterations': 5, 'cases': self.plan['cases'],
            'round_order': self.plan['round_order'], 'models': list(evidence.MODELS),
            'candidate_mode': 'native default ANE; --cpu-threads omitted, resolved cpu_threads must equal 4',
            'cpu_workers': {task: 2 for task in evidence.MODELS}, 'inputs': self.plan['input_files'], 'assets': self.plan['asset_files'],
            'binaries': binaries, 'source_files': [{'path': str(self.run / 'source' / name), 'sha256': digest} for name, digest in self.plan['source_files_sha256'].items()],
            'collector': driver, 'quality_reference_manifest': self.controls()}
        put(self.run / 'default-proof-registration.json', self.registered)
        put(self.run / 'default-proof-registration-integrity.json', {'sha256': evidence.sha(self.run / 'default-proof-registration.json')})
        completion = {'schema': 'mesh-onnx.default-proof-collection.v1', 'registration_sha256': evidence.sha(self.run / 'default-proof-registration.json'),
            'completed': True, 'stage_complete': True, 'error': None, 'bindings_before': {'valid': True}, 'bindings_after': {'valid': True}}
        put(self.run / 'default-proof-collection.json', completion)
        put(self.run / 'default-proof-collection-integrity.json', {'sha256': evidence.sha(self.run / 'default-proof-collection.json')})
        summary = dict(completion, schema='mesh-onnx.default-proof-summary.v1', plan_sha256=self.plan_sha,
            source_sha256=self.plan['source_sha256'], thread_selection_sha256=evidence.sha(self.run / 'thread-selection.json'),
            default_cpu_threads=4, all_six_models_complete=True, comparison_protocol_integrity=True, current_integrity={'valid': True},
            quality='FAIL', record_manifest=self.manifest())
        put(self.run / 'default-proof-summary.json', summary)
        raw(self.run / 'default-proof-summary.md', b'| Quality | FAIL retained |\n')
        put(self.run / 'default-proof-summary-integrity.json', {'sha256': evidence.sha(self.run / 'default-proof-summary.json'), 'markdown_sha256': evidence.sha(self.run / 'default-proof-summary.md')})

    def read(self, path):
        return json.loads(gzip.decompress(path.read_bytes()) if Path(path).suffix == '.gz' else Path(path).read_bytes())

    def verify_file(self, item):
        path = Path(item['path'])
        return path.is_file() and evidence.sha(path) == item['sha256'] and ('bytes' not in item or path.stat().st_size == item['bytes'])

    def command(self, plan, run, task, case, device, threads, warmups, iterations, output, default=False):
        command = [str(run / 'bin' / ('heldout_bench' if task in {'minilm', 'mobilenet'} else 'models_bench')), '--task', task,
                   '--model-dir', plan['assets'][task]['directory'], '--device', device, '--warmups', str(warmups), '--iterations', str(iterations), '--output', str(output)]
        return command if default else command + ['--cpu-threads', str(threads)]

    def cell(self, stage, task, case, device, label):
        directory = self.run / stage / task / case['case'] / label
        directory.mkdir(parents=True)
        threads = 2 if device == 'cpu' else 4
        native = {'diagnostic': False, 'device': device, 'cpu_threads': threads, 'inputs': {'model_dir': self.plan['assets'][task]['directory']}}
        (directory / 'native.json.gz').write_bytes(gzip.compress(json.dumps(native).encode()))
        record = {'requested': {'stage': stage, 'task': task, 'case': case['case'], 'device': device, 'cpu_threads': threads, 'warmups': 2, 'iterations': 5, 'thread_mode': 'native_default' if device == 'ane' else 'registered'},
            'plan_sha256': self.plan_sha, 'status': 'measured', 'configuration_valid': True,
            'files': {'native': {'name': 'native.json.gz', 'sha256': evidence.sha(directory / 'native.json.gz')}},
            'command': self.command(self.plan, self.run, task, case, device, threads, 2, 5, directory / 'native.json', default=device == 'ane'),
            'cache_directory': str(self.run / 'cache/default-proof' / task / case['case'])}
        put(directory / 'record.json', record)
        put(directory / 'record-integrity.json', {'sha256': evidence.sha(directory / 'record.json')})

    def verify_record(self, directory, expected, plan_sha):
        evidence.require(evidence.sha(directory / 'record.json') == evidence.read(directory / 'record-integrity.json')['sha256'], 'checkpoint changed')
        row = evidence.read(directory / 'record.json')
        evidence.require(row['requested'] == expected and row['plan_sha256'] == plan_sha, 'checkpoint binding changed')
        for item in row['files'].values():
            evidence.require(evidence.sha(directory / item['name']) == item['sha256'], 'native artifact changed')
        return row

    def validate_native(self, native, task, case, device, threads, warmups, iterations):
        return [] if native['device'] == device and native['cpu_threads'] == threads else ['native workers/device mismatch']

    def controls(self):
        return {'aa_stage': {'completed_events': [{'path': 'stage-events/aa.json', 'sha256': evidence.sha(self.run / 'stage-events/aa.json')}]}, 'registration_sha256': evidence.sha(self.run / 'aa-registration.json')}

    def manifest(self):
        return {str(directory.relative_to(self.run)): {'record_sha256': evidence.sha(directory / 'record.json'),
            'record_integrity_sha256': evidence.sha(directory / 'record-integrity.json'), 'native_sha256': evidence.sha(directory / 'native.json.gz')}
            for directory in sorted((self.run / 'default-proof').glob('*/*/*'))}

    def collection(self):
        c = evidence.Collection.__new__(evidence.Collection)
        c.track, c.run, c.repo, c.plan, c.plan_sha = 'default', self.run, self.repo, self.plan, self.plan_sha
        c.selection, c.selection_sha, c.bench = self.selection, evidence.sha(self.run / 'thread-selection.json'), self.bench
        c.proof_records, c.proof_artifacts, c.proof_support_files = {}, {}, []
        c.helper_paths = {'benchmark_default_ane.py': self.run / 'source/scripts/benchmark_default_ane.py'}
        return c

    def driver(self):
        def verify(*args):
            evidence.require(self.registered['quality_reference_manifest'] == self.controls(), 'A/A references changed')
            return self.registered
        return SimpleNamespace(verify_registration=verify, verify_controls=lambda *args: self.controls(),
            request=lambda task, case, device, repeat, selected: {'stage': 'default-proof', 'task': task, 'case': case['case'], 'device': device,
                'cpu_threads': 2, 'warmups': 2, 'iterations': 5, 'thread_mode': 'registered'})


class DefaultProofGates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = FrozenFixture(Path(self.tmp.name))
        self.forbid = patch.object(evidence.subprocess, 'Popen', side_effect=AssertionError('native prohibited in synthetic tests'))
        self.forbid.start()
        self.addCleanup(self.forbid.stop)

    def load(self):
        collection = self.fixture.collection()
        with patch.object(evidence, 'load_module', return_value=self.fixture.driver()):
            collection.load_default_proof()
        return collection

    def test_complete_fixed_suite_cpu_only_selection_and_failed_quality_retained(self):
        collection = self.load()
        self.assertEqual(sum(len(v) for v in collection.plan['cases'].values()), 22)
        self.assertEqual(sum(len(v) for v in collection.proof_records.values()), 264)
        self.assertTrue(all(set(row) == {'cpu'} for row in collection.selection['models'].values()))
        self.assertEqual(collection.threads('clip', 'ane'), 4)
        self.assertEqual(collection.threads('clip', 'cpu'), 2)

    def test_missing_or_partial_checkpoint_stops_without_deleting(self):
        directory = self.fixture.run / 'default-proof/clip/case-0/r1-ane'
        (directory / 'record-integrity.json').unlink()
        with self.assertRaises((RuntimeError, FileNotFoundError)):
            self.load()
        self.assertTrue((directory / 'record.json').exists())

    def test_tampered_native_or_asset_or_source_is_rejected(self):
        directory = self.fixture.run / 'default-proof/clip/case-0/r1-ane'
        (directory / 'native.json.gz').write_bytes(b'tampered')
        with self.assertRaisesRegex(RuntimeError, 'artifact'):
            self.load()
        Path(self.fixture.plan['asset_files'][0]['path']).write_bytes(b'tampered')
        with self.assertRaisesRegex(RuntimeError, 'asset'):
            self.load()

    def test_tampered_frozen_source_and_binary_fingerprints_rejected(self):
        source = self.fixture.run / 'source/scripts/benchmark_default_ane.py'
        source.write_bytes(b'tampered')
        with self.assertRaisesRegex(RuntimeError, 'source'):
            self.load()
        source.write_bytes(b'# synthetic frozen driver')
        (self.fixture.run / 'bin/models_bench').write_bytes(b'tampered binary')
        with self.assertRaisesRegex(RuntimeError, 'binaries'):
            self.load()

    def test_incomplete_or_tampered_summary_rejected_even_if_hash_updated(self):
        path = self.fixture.run / 'default-proof-summary.json'
        value = evidence.read(path)
        value['completed'] = False
        put(path, value)
        integrity = evidence.read(self.fixture.run / 'default-proof-summary-integrity.json')
        integrity['sha256'] = evidence.sha(path)
        put(self.fixture.run / 'default-proof-summary-integrity.json', integrity)
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            self.load()

    def test_explicit_worker_flag_on_default_ane_rejected(self):
        directory = self.fixture.run / 'default-proof/clip/case-0/r1-ane'
        path = directory / 'record.json'
        value = evidence.read(path)
        value['command'] += ['--cpu-threads', '4']
        put(path, value)
        put(directory / 'record-integrity.json', {'sha256': evidence.sha(path)})
        with self.assertRaisesRegex(RuntimeError, 'native command'):
            self.load()

    def test_aa_tamper_and_missing_driver_are_rejected(self):
        (self.fixture.run / 'aa/clip/case-0/cpu-1/native.json.gz').write_bytes(b'tampered')
        with self.assertRaisesRegex(RuntimeError, 'artifact'):
            self.load()
        (self.fixture.run / 'source/scripts/benchmark_default_ane.py').unlink()
        with self.assertRaises((RuntimeError, FileNotFoundError)):
            self.load()


class ReceiptAndSpanEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.profile = self.root / 'diagnostic/ort'
        self.profile.mkdir(parents=True)
        raw(self.profile.parent / 'native.log', b'')
        self.asset = raw(self.root / 'assets/model.onnx')
        self.binding = {'device': 'cpu', 'assets': [self.asset], 'cache_directory': str(self.root / 'cache')}

    def receipt(self, attempted=2, requested='cpu', routed=0, retries=0, recovered=0):
        prep = {'normalized_nodes': 0, 'transformed_nodes': 0, 'inserted_casts': 0, 'shape_specialization': False,
                'coreml_candidate': requested == 'ane', 'retry_safe': requested == 'ane', 'outputs_checkable': requested == 'ane', 'precision': 'original', 'reasons': []}
        return {'schema': 'mesh-onnx.graph-execution.v1', 'source_graph': self.asset['path'], 'prepared_graph': self.asset['path'], 'preparation_identity': None,
            'execution': {'attempted_calls': attempted, 'requested_device': requested, 'resolved_device': requested,
                'graph_options': {'format': 'ml_program', 'specialize_shapes': False, 'memory_pattern': True},
                'resident_specializations': 0, 'cpu_fallback_resident': False, 'cpu_shape_routes': [], 'preparation': prep,
                'finite_guard': {'cpu_routed_calls': routed, 'nonfinite_retries': retries, 'finite_recoveries': recovered,
                    'nonfinite_cpu_retry_results': 0, 'last_device': None if attempted == 0 else requested, 'last_fallback_reason': None}}}

    def trace(self, runs=2, suffix='2026-11-29_10-00-00'):
        events = [{'name': 'model_run', 'cat': 'Session', 'ph': 'X', 'ts': i * 100, 'dur': 90, 'args': {}} for i in range(runs)]
        events += [{'name': 'node', 'ph': 'X', 'ts': 10, 'dur': 30, 'args': {'provider': 'CPUExecutionProvider'}},
                   {'name': 'nested', 'ph': 'X', 'ts': 15, 'dur': 5, 'args': {'provider': 'CPUExecutionProvider'}}]
        put(self.profile / f'model__0123456789abcdef_{suffix}.json', events)

    def assess(self, succeeded=True):
        return fallback.assess(self.profile, self.binding, self.root / 'frozen-source', process_succeeded=succeeded)

    def test_unambiguous_bound_cpu_receipt_and_per_trace_nested_interval_union(self):
        put(self.profile / 'graph-1.execution-info', self.receipt())
        self.trace()
        result = self.assess()
        self.assertEqual(result['status'], 'BOUND_COUNTS')
        self.assertEqual(result['observed_bound_counts']['whole_graph_cpu_route_attempts'], 2)
        self.assertEqual(result['cpu_host_spans']['sum_of_independent_trace_unions_us'], 30)
        self.trace(runs=0, suffix='2026-11-29_10-00-01')
        self.assertEqual(self.assess()['cpu_host_spans']['sum_of_independent_trace_unions_us'], 60)

    def test_explicit_diagnostic_log_controls_receipt_coverage(self):
        (self.profile.parent / 'native.log').unlink()
        log = self.profile.parent / 'profile.log'
        entry = raw(log, b'completed diagnostic')
        put(self.profile / 'graph-1.execution-info', self.receipt())
        self.trace()
        self.assertEqual(self.assess()['status'], 'UNPROVEN')
        result = fallback.assess(self.profile, self.binding, self.root / 'frozen-source',
                                 process_succeeded=True, process_log=log)
        self.assertEqual(result['status'], 'BOUND_COUNTS')
        self.assertEqual(result['diagnostic_log']['sha256'], entry['sha256'])
        raw(log, b'could not save final ONNX execution counters')
        result = fallback.assess(self.profile, self.binding, self.root / 'frozen-source',
                                 process_succeeded=True, process_log=log)
        self.assertEqual(result['status'], 'UNPROVEN')

    def test_missing_tampered_error_and_duplicate_receipts_never_become_zero(self):
        self.trace()
        self.assertIsNone(self.assess()['observed_bound_counts'])
        put(self.profile / 'bad.execution-info', {'schema': 'unknown'})
        self.assertIsNone(self.assess()['complete_counts'])
        (self.profile / 'bad.execution-info').unlink()
        put(self.profile / 'graph-1.execution-info', self.receipt())
        self.assertEqual(self.assess(False)['status'], 'UNPROVEN')
        put(self.profile / 'graph-2.execution-info', self.receipt(attempted=0))
        self.assertEqual(self.assess()['status'], 'UNPROVEN')

    def test_unused_graph_and_run_mismatch_and_unknown_trace_format(self):
        put(self.profile / 'unused.execution-info', self.receipt(attempted=0))
        self.assertEqual(self.assess()['status'], 'BOUND_COUNTS')
        put(self.profile / 'unused.execution-info', self.receipt(attempted=2))
        self.trace(runs=1)
        self.assertEqual(self.assess()['status'], 'UNPROVEN')
        put(self.profile / 'unsupported.json', {'traceEvents': []})
        self.assertEqual(self.assess()['status'], 'UNPROVEN')

    def test_retry_plus_later_cpu_route_counts_and_preparation_identity(self):
        payload = self.receipt(attempted=4, requested='ane', routed=3, retries=1, recovered=1)
        compiler, source_id = 'a' * 64, 'b' * 64
        identity = hashlib.sha256(f'generic-fp16-v1:{compiler}:MlProgram:{source_id}'.encode()).hexdigest()
        directory = self.root / 'cache/prepared' / identity
        source = raw(directory / 'source/model.onnx', b'embedded source')
        prepared = raw(directory / 'model.onnx', b'prepared')
        manifest = [prepared['sha256'], source['sha256'], payload['execution']['preparation']]
        put(directory / 'preparation.json', manifest)
        payload.update(source_graph=source['path'], prepared_graph=prepared['path'], preparation_identity=identity)
        binding = dict(self.binding, device='ane')
        catalog = [{'path': self.asset['path'], 'sha256': self.asset['sha256'], 'source_identity': source_id}]
        row = fallback.validate_receipt(payload, binding, catalog, compiler)
        self.assertEqual(row['counts']['nonfinite_retries'], 1)
        self.assertEqual(row['whole_graph_cpu_route_attempts'], 3)
        self.assertEqual(row['counts']['attempted_calls'] + row['counts']['nonfinite_retries'], 5)
        for candidate in (True, False):
            path = directory / 'preparation.json'
            put(path, [*manifest, candidate])
            current = fallback.validate_receipt(payload, binding, catalog, compiler)
            self.assertEqual(current['counts'], row['counts'])
            self.assertEqual(current['identity']['source_model'], row['identity']['source_model'])
            self.assertEqual(current['identity']['files'][-1], fallback.record(path))
        for invalid in (0, None, 'true'):
            put(directory / 'preparation.json', [*manifest, invalid])
            with self.assertRaisesRegex(ValueError, 'unsupported preparation manifest'):
                fallback.validate_receipt(payload, binding, catalog, compiler)
        put(directory / 'preparation.json', [*manifest, True])
        put(self.profile / 'graph-ane.execution-info', payload)
        self.trace(runs=5)
        with patch.object(fallback, 'source_catalog', return_value=catalog), patch.object(fallback, 'compiler_identity', return_value=compiler):
            result = fallback.assess(self.profile, binding, self.root / 'frozen-source', process_succeeded=True)
            self.assertEqual(result['status'], 'BOUND_COUNTS')
            self.assertEqual(result['complete_counts']['cpu_routed_calls'], 3)
            errored = copy.deepcopy(payload)
            errored['execution']['finite_guard']['finite_recoveries'] = 0
            put(self.profile / 'graph-ane.execution-info', errored)
            self.assertEqual(fallback.assess(self.profile, binding, self.root / 'frozen-source', process_succeeded=True)['status'], 'UNPROVEN')
        for bad in (-1, True, 1.5, None):
            altered = copy.deepcopy(payload)
            altered['execution']['finite_guard']['cpu_routed_calls'] = bad
            with self.assertRaises(ValueError):
                fallback.validate_receipt(altered, binding, catalog, compiler)
        altered = copy.deepcopy(payload)
        altered['execution']['finite_guard']['finite_recoveries'] = 2
        with self.assertRaises(ValueError):
            fallback.validate_receipt(altered, binding, catalog, compiler)
        altered = copy.deepcopy(payload)
        altered['preparation_identity'] = '0' * 64
        with self.assertRaises(ValueError):
            fallback.validate_receipt(altered, binding, catalog, compiler)


class PlacementAndDefaultCommands(unittest.TestCase):
    def helper(self, directory):
        counts, executed = Counter(), set()
        for path in directory.glob('*.json'):
            graph = path.stem.rsplit('_', 2)[0]
            for event in evidence.read(path):
                args = event.get('args', {})
                if args.get('provider'):
                    counts[args['provider']] += 1
                    if args['provider'] == 'CoreMLExecutionProvider':
                        executed.add((graph, args['op_name'].rsplit('_', 1)[-1]))
        return counts, executed, {}

    def test_exact_model_id_gpu_and_unmatched_partition_rejections(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            put(root / 'graph_2026_time.json', [{'args': {'provider': 'CoreMLExecutionProvider', 'op_name': 'CoreML_123_0'}}])
            helper = SimpleNamespace(providers=self.helper)
            plans = {'compute_units': 'CPUAndNeuralEngine', 'models': [{'model': 'graph/123/0_dynamic_mlprogram/model', 'operations': [{'preferred_device': 'ane'}]}]}
            joined = evidence.join_placement(helper, root, plans, {'CPUExecutionProvider': 1})
            self.assertFalse(joined['strict_unmatched_executed_partitions'])
            duplicate = copy.deepcopy(plans)
            duplicate['models'].append(copy.deepcopy(duplicate['models'][0]))
            self.assertTrue(evidence.join_placement(helper, root, duplicate, {'CPUExecutionProvider': 1})['ambiguous_executed_partitions'])
            plans['models'][0]['model'] = 'graph/999/0_dynamic_mlprogram/model'
            bad = evidence.join_placement(helper, root, plans, {'CPUExecutionProvider': 1})
            self.assertTrue(bad['strict_unmatched_executed_partitions'])
            plans['models'][0]['operations'][0]['preferred_device'] = 'gpu'
            bad = evidence.join_placement(helper, root, plans, {'CPUExecutionProvider': 1})
            self.assertGreater(bad['gpu_ops'], 0)
            self.assertFalse(evidence.qualified_checks(bad, {'prediction_intervals': 0}, {'prediction_intervals': 2}, True)['no_gpu_or_unexpected_provider'])

    def test_partial_and_failed_evidence_stage_are_preserved_without_retry(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            c = evidence.Collection.__new__(evidence.Collection)
            c.out, c.registration, c.args = root, {}, SimpleNamespace(resume=True, stage='diagnostics')
            c.binding = lambda *args: {'synthetic': True}
            directory = root / 'diagnostics/clip/case/cpu'
            raw(directory / 'native.log', b'preserve partial error')
            wanted = {'kind': 'diagnostics', 'binding': {'synthetic': True}, 'dependencies': {}}
            with self.assertRaisesRegex(RuntimeError, 'partial'):
                c.checkpoint(directory, wanted)
            failed = {'requested': wanted, 'registration_sha256': evidence.value_sha(c.registration), 'status': 'FAILED',
                      'error': 'synthetic failure', 'files': evidence.inventory(directory)}
            put(directory / 'checkpoint.json', failed)
            put(directory / 'checkpoint-integrity.json', {'sha256': evidence.sha(directory / 'checkpoint.json')})
            before = (directory / 'checkpoint.json').read_bytes()
            result = c.stage('diagnostics', 'clip', {'case': 'case'}, 'cpu', lambda *_: self.fail('failed stage must not retry'))
            self.assertEqual(result['status'], 'FAILED')
            self.assertEqual((directory / 'checkpoint.json').read_bytes(), before)
            self.assertEqual((directory / 'native.log').read_bytes(), b'preserve partial error')

    def test_default_wrapper_omits_only_native_ane_workers_and_keeps_cpu_explicit(self):
        command = ['binary', '--device', 'ane', '--cpu-threads', '4', '--iterations', '3']
        self.assertNotIn('--cpu-threads', wrapper.remove_default_worker_flag(command, 'ane', 4))
        self.assertIn('--cpu-threads', command)
        with self.assertRaises(ValueError):
            wrapper.remove_default_worker_flag(command, 'cpu', 4)
        with self.assertRaises(ValueError):
            wrapper.remove_default_worker_flag(command, 'ane', 2)


if __name__ == '__main__':
    unittest.main()
