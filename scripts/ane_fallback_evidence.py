"""Bound Graph receipts and per-trace host spans; no hardware/speed verdicts.

Receipt counts include attempted/error calls, and retries may execute both paths.
A missing or invalid receipt is retained as UNPROVEN, never replaced with zero.
"""
from collections import Counter
import hashlib
import json
from benchmark_zero_touch import ane_policy_errors
import math
from pathlib import Path
import re
import struct

COUNTERS = ('attempted_calls', 'cpu_routed_calls', 'nonfinite_retries',
            'finite_recoveries', 'nonfinite_cpu_retry_results')
LIMITS = [
    'Graph receipts expose final call/routing counters including errors, not device time. Retries can execute both candidate and original CPU.',
    'Observed bound receipt totals are not complete routing coverage when receipts, identities or supported trace joins are missing or invalid.',
    'CPU operator intervals are instrumented ORT host wall spans, not ANE kernel time, processor occupancy, or a fraction of complete-request latency.',
    'Intervals are unioned only inside each trace. Independent trace origins are never unioned on a common timestamp axis.',
    'Provider events, whole-graph CPU routing/retries, and Core ML preferred-CPU operations are distinct observations.',
    'Counter coverage is conditional on one bound receipt per possible source stem, supported complete outer model_run events, exact attempted-plus-retry counts and successful diagnostic completion. Duplicate instances or mismatches remain UNPROVEN.',
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def safe_record(path):
    try:
        return record(path)
    except Exception as error:
        return {'path': str(Path(path).resolve()), 'sha256': None, 'error': f'{type(error).__name__}: {error}'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    return type(value) is int and value >= 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read(path):
    return json.loads(Path(path).read_text())


def union_length(intervals):
    total, end = 0.0, None
    for start, stop in sorted(intervals):
        if end is None or start >= end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def trace_spans(directory):
    rows = []
    for path in sorted(Path(directory).glob('*.json')):
        if path.name.endswith('.execution-info.json'):
            continue
        row = {'file': safe_record(path), 'status': 'UNPROVEN', 'errors': [],
               'cpu_host_union_us': None, 'model_run_count': None}
        try:
            events = read(path)
            require(isinstance(events, list) and all(isinstance(event, dict) for event in events), 'unsupported trace container')
            intervals, cpu_events, provider_events, runs = [], 0, 0, []
            for event in events:
                args = event.get('args', {})
                require(isinstance(args, dict), 'unsupported trace args')
                if args.get('provider'):
                    provider_events += 1
                is_cpu = args.get('provider') == 'CPUExecutionProvider'
                is_run = event.get('name') == 'model_run'
                if not is_cpu and not is_run:
                    continue
                require(event.get('ph') == 'X' and number(event.get('ts')) and
                        number(event.get('dur')) and event['dur'] >= 0,
                        'unsupported CPU/model_run span representation')
                if is_cpu:
                    cpu_events += 1
                    intervals.append((event['ts'], event['ts'] + event['dur']))
                if is_run:
                    require(event.get('cat') == 'Session', 'unsupported model_run category')
                    runs.append((event['ts'], event['ts'] + event['dur']))
            # Count outer session invocations, not contained duplicate/nested
            # events. Profiles remain independent clock origins.
            outer, end = 0, None
            for start, stop in sorted(runs, key=lambda pair: (pair[0], -pair[1])):
                if end is None or stop > end:
                    outer += 1
                    end = stop
            row.update(status='OBSERVED_HOST_SPANS', cpu_provider_span_count=cpu_events,
                       cpu_host_union_us=union_length(intervals), model_run_count=outer,
                       raw_model_run_events=len(runs), nested_model_run_events=len(runs) - outer,
                       provider_event_count=provider_events)
            if provider_events and outer == 0:
                row['errors'].append('executed provider events without outer model_run; run coverage UNPROVEN')
            # The format is explicitly recognized; this is not a unique source
            # graph or Graph-instance proof. Never guess for other file names.
            match = re.fullmatch(r'(.+)__[0-9a-f]{16}_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}', path.stem)
            row['candidate_source_stem'] = match.group(1) if match else None
            if match is None:
                row['status'] = 'UNPROVEN'
                row['cpu_host_union_us'] = row['model_run_count'] = None
                row['errors'].append('unsupported profile-stem format; source join and timestamp-unit interpretation UNPROVEN')
        except Exception as error:
            row['errors'].append(f'{type(error).__name__}: {error}')
        rows.append(row)
    known = [row for row in rows if row['cpu_host_union_us'] is not None]
    return {'status': 'OBSERVED_HOST_SPANS' if rows and len(known) == len(rows) else 'UNPROVEN',
            'traces': rows,
            'sum_of_independent_trace_unions_us': sum(row['cpu_host_union_us'] for row in known) if known else None,
            'complete_span_coverage': bool(rows) and len(known) == len(rows),
            'limits': LIMITS[2:4]}


def source_identity(path, assets, onnx_reader=None):
    """Exact frozen cache-v1 source identity, including ONNX external tensors.

    A missing optional protobuf reader returns an unproven identity, not a guess.
    Only the known source-identity protocol is supported by this helper.
    """
    require(onnx_reader is not None, 'ONNX metadata reader unavailable; original source identity UNPROVEN')
    path = Path(path).resolve()
    expected = {str(Path(item['path']).resolve()): item for item in assets}
    require(str(path) in expected and sha(path) == expected[str(path)]['sha256'], 'original graph is not a bound registered asset')
    data = path.read_bytes()
    model = onnx_reader.ModelProto()
    model.ParseFromString(data)
    locations = set()
    def visit(message):
        if message.DESCRIPTOR.name == 'TensorProto' and message.data_location == 1:
            entries = {item.key: item.value for item in message.external_data}
            require(bool(entries.get('location')), 'external tensor location missing')
            locations.add(entries['location'])
        for field, value in message.ListFields():
            if field.message_type is None:
                continue
            if field.label == field.LABEL_REPEATED:
                for child in value:
                    visit(child)
            else:
                visit(value)
    visit(model)
    h = hashlib.sha256()
    h.update(b'mesh-onnx-coreml-cache-v1')
    h.update(struct.pack('<Q', len(data)))
    h.update(data)
    for name in sorted(locations):
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts and name, 'external location escapes model directory')
        external = (path.parent / relative).resolve()
        require(external.is_relative_to(path.parent) and str(external) in expected, 'external tensor is not a bound model asset')
        require(sha(external) == expected[str(external)]['sha256'], 'registered external tensor changed')
        content = external.read_bytes()
        encoded = name.encode()
        h.update(struct.pack('<Q', len(encoded)))
        h.update(encoded)
        h.update(struct.pack('<Q', len(content)))
        h.update(content)
    return h.hexdigest()


def source_catalog(binding, onnx_reader=None):
    result = []
    for asset in binding['assets']:
        path = Path(asset['path']).resolve()
        if path.suffix != '.onnx':
            continue
        row = {'path': str(path), 'sha256': asset['sha256'], 'stem': path.stem,
               'source_identity': None, 'error': None}
        try:
            row['source_identity'] = source_identity(path, binding['assets'], onnx_reader)
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        result.append(row)
    return result


def compiler_identity(source_directory):
    """Recognize the exact frozen cache-v1 expression; unknown protocols fail closed."""
    source_directory = Path(source_directory)
    cache = source_directory / 'src/execution/cache.rs'
    text = cache.read_text()
    require('const VERSION: &str = "generic-fp16-v1";' in text and
            '"{VERSION}:{compiler}:{format:?}:{source_identity}"' in text,
            'unsupported frozen preparation-identity expression')
    block = text.split('let compiler = digest(', 1)[1].split('let identity = digest(', 1)[0]
    includes = re.findall(r'include_bytes!\("([^"]+)"\)\.as_slice\(\)', block)
    require(includes and block.count('include_bytes!') == len(includes), 'unsupported compiler source inventory expression')
    return hashlib.sha256(b''.join((cache.parent / name).resolve().read_bytes() for name in includes)).hexdigest()


def bind_identity(payload, binding, catalog, compiler):
    source = Path(payload.get('source_graph', '')).resolve()
    prepared = Path(payload.get('prepared_graph', '')).resolve()
    identity = payload.get('preparation_identity')
    execution = payload['execution']
    if binding['device'] == 'cpu':
        require(identity is None and source == prepared, 'CPU receipt unexpectedly has preparation identity or a different prepared graph')
        candidates = [row for row in catalog if row['path'] == str(source)]
        require(len(candidates) == 1 and sha(source) == candidates[0]['sha256'], 'CPU source graph does not match a registered original')
        return {'source_model': candidates[0]['path'], 'source_sha256': candidates[0]['sha256'],
                'source_identity': candidates[0]['source_identity'], 'preparation_identity': None,
                'files': [record(source)]}
    require(isinstance(identity, str) and re.fullmatch('[0-9a-f]{64}', identity), 'invalid preparation identity')
    cache = Path(binding['cache_directory']).resolve()
    directory = cache / 'prepared' / identity
    require(source.parent == directory / 'source' and prepared.parent == directory and
            source.name == prepared.name and source.is_file() and prepared.is_file(),
            'receipt source/prepared graph paths are outside the bound preparation')
    manifest_path = directory / 'preparation.json'
    manifest = read(manifest_path)
    require(isinstance(manifest, list) and
            (len(manifest) == 3 or (len(manifest) == 4 and type(manifest[3]) is bool)),
            'unsupported preparation manifest')
    require(manifest[0] == sha(prepared) and manifest[1] == sha(source) and manifest[2] == execution.get('preparation'),
            'receipt preparation/source hashes or preparation metadata do not match manifest')
    require(compiler is not None, 'frozen preparation compiler identity UNPROVEN')
    format_name = {'ml_program': 'MlProgram', 'neural_network': 'NeuralNetwork'}.get(execution.get('graph_options', {}).get('format'))
    require(format_name is not None, 'unsupported graph format identity')
    candidates = []
    for row in catalog:
        original_id = row['source_identity']
        if original_id is None or Path(row['path']).name != source.name:
            continue
        wanted = hashlib.sha256(f'generic-fp16-v1:{compiler}:{format_name}:{original_id}'.encode()).hexdigest()
        if wanted == identity:
            candidates.append(row)
    require(len(candidates) == 1, 'prepared graph cannot be uniquely bound to an original source/compiler identity')
    item = candidates[0]
    return {'source_model': item['path'], 'source_sha256': item['sha256'], 'source_identity': item['source_identity'],
            'preparation_identity': identity, 'files': [record(source), record(prepared), record(manifest_path)]}


def validate_receipt(payload, binding, catalog, compiler):
    require(isinstance(payload, dict) and payload.get('schema') == 'mesh-onnx.graph-execution.v1', 'unsupported graph receipt schema')
    execution = payload.get('execution')
    require(isinstance(execution, dict), 'execution object missing')
    require(not ane_policy_errors(execution, binding['device']), 'CPUOnly control cannot qualify as ANE fallback/placement evidence; raw receipts retained')
    requested, resolved = execution.get('requested_device'), execution.get('resolved_device')
    require(requested == binding['device'] and resolved in ('cpu', 'ane'), 'requested/resolved device differs or is unsupported')
    require(requested != 'cpu' or resolved == 'cpu', 'CPU control resolved to another device')
    guard = execution.get('finite_guard')
    require(isinstance(guard, dict), 'finite_guard counters missing')
    counts = {'attempted_calls': execution.get('attempted_calls')}
    counts.update({name: guard.get(name) for name in COUNTERS if name != 'attempted_calls'})
    require(all(integer(value) for value in counts.values()), 'negative, boolean, missing or non-integer routing counter')
    attempted, routed, retries, recovered, nonfinite = (counts[key] for key in COUNTERS)
    require(retries <= routed <= attempted and recovered + nonfinite <= retries, 'routing/retry/recovery counters inconsistent')
    if requested == 'cpu':
        require(routed == retries == recovered == nonfinite == 0, 'CPU-only Graph has ANE fallback counters')
    if requested == 'ane' and resolved == 'cpu':
        require(routed == attempted and retries == 0, 'resolved-CPU Graph has inconsistent direct-route counts')
    require(guard.get('last_device') in (None, 'cpu', 'ane'), 'unsupported last device')
    if attempted == 0:
        require(guard.get('last_device') is None, 'unused Graph reports a last device')
    require(integer(execution.get('resident_specializations')) and type(execution.get('cpu_fallback_resident')) is bool,
            'invalid residency metadata')
    require(isinstance(execution.get('cpu_shape_routes'), list), 'CPU shape-route records missing')
    for route in execution['cpu_shape_routes']:
        require(isinstance(route, dict) and isinstance(route.get('reason'), str) and route['reason'] and
                isinstance(route.get('dimensions'), list), 'invalid CPU shape route')
        for dimension in route['dimensions']:
            require(isinstance(dimension, list) and len(dimension) == 2 and isinstance(dimension[0], str) and dimension[0] and
                    type(dimension[1]) is int and dimension[1] > 0, 'invalid routed dimension')
    options = execution.get('graph_options')
    require(isinstance(options, dict) and options.get('format') in ('ml_program', 'neural_network') and
            all(type(options.get(key)) is bool for key in ('specialize_shapes', 'memory_pattern')), 'invalid graph options schema')
    require(guard.get('last_fallback_reason') is None or isinstance(guard['last_fallback_reason'], str), 'invalid last fallback reason')
    preparation = execution.get('preparation')
    require(isinstance(preparation, dict) and all(integer(preparation.get(key)) for key in
            ('normalized_nodes', 'transformed_nodes', 'inserted_casts')), 'invalid preparation counters')
    require(all(type(preparation.get(key)) is bool for key in
            ('shape_specialization', 'coreml_candidate', 'retry_safe', 'outputs_checkable')) and
            isinstance(preparation.get('precision'), str) and isinstance(preparation.get('reasons'), list) and
            all(isinstance(reason, str) for reason in preparation['reasons']), 'invalid preparation schema')
    if requested == 'ane' and resolved == 'ane':
        require(all(preparation[key] for key in ('coreml_candidate', 'retry_safe', 'outputs_checkable')), 'ANE resolution contradicts preparation policy')
    identity = bind_identity(payload, binding, catalog, compiler)
    return {'counts': counts, 'identity': identity, 'requested_device': requested, 'resolved_device': resolved,
            'whole_graph_cpu_route_attempts': attempted if requested == 'cpu' else routed,
            'unaccounted_retry_outcomes': retries - recovered - nonfinite,
            'unused_graph': attempted == 0,
            'counter_limit': LIMITS[0]}


def assess(directory, binding, frozen_source, onnx_reader=None, process_succeeded=False, *, process_log=None):
    directory = Path(directory)
    catalog = source_catalog(binding, onnx_reader)
    try:
        compiler = compiler_identity(frozen_source)
        compiler_error = None
    except Exception as error:
        compiler, compiler_error = None, f'{type(error).__name__}: {error}'
    paths = sorted(set(directory.rglob('*.execution-info')) | set(directory.rglob('*.execution-info.json')))
    rows = []
    for path in paths:
        row = {'file': safe_record(path), 'status': 'UNPROVEN', 'errors': []}
        try:
            row.update(validate_receipt(read(path), binding, catalog, compiler))
            row['status'] = 'BOUND_RECEIPT'
        except Exception as error:
            row['errors'].append(f'{type(error).__name__}: {error}')
        rows.append(row)
    if not rows:
        rows.append({'file': None, 'status': 'UNPROVEN', 'errors': ['execution receipts missing'], 'counts': None})
    valid = [row for row in rows if row['status'] == 'BOUND_RECEIPT']
    observed = {key: sum(row['counts'][key] for row in valid) for key in COUNTERS} if valid else None
    if observed is not None:
        observed['whole_graph_cpu_route_attempts'] = sum(row['whole_graph_cpu_route_attempts'] for row in valid)
        observed['unaccounted_retry_outcomes'] = sum(row['unaccounted_retry_outcomes'] for row in valid)
    traces = trace_spans(directory)
    stems = {}
    for row in valid:
        source = row['identity']['source_model']
        stems.setdefault(Path(source).stem, []).append(row)
    coverage, groups, reasons = [], [], []
    if len(valid) != len(rows):
        reasons.append('invalid or missing receipts retained')
    if not process_succeeded:
        reasons.append('successful diagnostic process/checkpoint not bound')
    log = Path(process_log) if process_log is not None else directory.parent / 'native.log'
    if process_succeeded and not log.is_file():
        reasons.append('diagnostic process log missing')
    if log.is_file() and 'could not save final ONNX execution counters' in log.read_text(errors='replace'):
        reasons.append('runtime reported a missing execution receipt')
    for trace in traces['traces']:
        stem = trace.get('candidate_source_stem')
        candidates = stems.get(stem, [])
        okay = len(candidates) == 1 and trace.get('model_run_count') is not None and not trace['errors']
        coverage.append({'trace': trace['file'],
                         'source_models': [row['identity']['source_model'] for row in candidates],
                         'bound_receipt_files': [row['file'] for row in candidates],
                         'model_run_count': trace.get('model_run_count'),
                         'status': 'UNAMBIGUOUS_STEM_JOIN' if okay else 'UNPROVEN'})
        if not okay:
            reasons.append('unmatched, ambiguous or unsupported trace retained: ' + trace['file']['path'])
    for stem, receipts in stems.items():
        matched = [trace for trace in traces['traces'] if trace.get('candidate_source_stem') == stem]
        wanted = sum(row['counts']['attempted_calls'] + row['counts']['nonfinite_retries'] for row in receipts)
        actual = sum(trace['model_run_count'] for trace in matched) if matched and all(trace.get('model_run_count') is not None for trace in matched) else None
        if wanted == 0 and not matched:
            actual = 0  # Explicit bound unused-Graph counters need no execution trace.
        okay = len(receipts) == 1 and actual == wanted and all(not trace['errors'] for trace in matched)
        okay = okay and all(row['unaccounted_retry_outcomes'] == 0 for row in receipts)
        groups.append({'source_stem': stem,
                       'receipt_files': [row['file'] for row in receipts],
                       'source_models': [row['identity']['source_model'] for row in receipts],
                       'attempted_plus_retries': wanted, 'observed_outer_model_runs': actual,
                       'counts_agree': actual == wanted if actual is not None else None,
                       'status': 'BOUND_COUNTS' if okay else 'UNPROVEN'})
        if not okay:
            reasons.append('receipt/profile count, duplicate-instance, error or coverage mismatch: ' + stem)
    complete = bool(valid) and not reasons
    return {'schema': 'mesh-onnx.graph-routing-evidence.v1',
            'status': 'BOUND_COUNTS' if complete else 'UNPROVEN',
            'receipts': rows, 'bound_receipt_count': len(valid), 'all_observed_receipts_valid': len(valid) == len(rows),
            'observed_bound_counts': observed,
            'complete_counts': observed if complete else None,
            'complete_runtime_route_counts': complete,
            'receipt_set_coverage': 'UNAMBIGUOUS_FIXED_CASE_GRAPH_COUNTS' if complete else 'UNPROVEN',
            'coverage_errors': reasons,
            'profile_joins': coverage, 'profile_run_count_checks': groups,
            'source_catalog': catalog, 'compiler_identity': compiler, 'compiler_identity_error': compiler_error,
            'diagnostic_log': safe_record(log), 'cpu_host_spans': traces, 'limits': LIMITS}
