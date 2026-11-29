"""Package retained coalescing failure evidence; never launch a native process.

Run only after root review and serialized device work has finished. Existing
artifacts are copied byte-for-byte; raw timing tensors and large dependencies
remain local with explicit fingerprints. A partial destination is never erased.
"""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import statistics

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
DEST = REPO / 'benchmarks/zero-touch-ane-m5-max-v14/experiments/generic-projection-coalescing'
REPORT = ROOT / 'pilot/reports/20261129T082715.316567Z/summary.json'
VARIANTS = ['parent_cpu4', 'parent_ane_default4', 'conv_ane_default4',
            'corridor_ane_default4', 'candidate_ane_default4']
CASES = ['b1-s32', 'b1-s128', 'b4-s32', 'b4-s128']
AUDITED_MS = [
    [1.530125, .5769375, .6288750000000001, .5566875, .5582499999999999],
    [4.1313335, 2.0902709999999995, 3.2621045, 3.2761875, 3.365062],
    [3.9933125, 2.0452915000000003, 3.5174165, 1.9733755, 3.2059795],
    [12.995228999999998, 6.2235625, 6.349188, 6.267208, 6.176978999999999],
]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def fingerprint(path):
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def registration_bindings():
    """Expose every registered dependency, including helpers kept outside Git."""
    references = {}
    for stage in ['pilot', 'hardware-b1-s32', 'placement-b1-s32']:
        registration = ROOT / stage / 'registration.json'
        bindings = read(registration)['bindings']
        items = bindings if isinstance(bindings, list) else [dict(v, path=k) for k, v in bindings.items()]
        for item in items:
            path = Path(item['path'])
            actual = fingerprint(path)
            require(actual['sha256'] == item['sha256'] and actual['bytes'] == item['bytes'],
                    'registered dependency changed: ' + str(path))
            previous = references.setdefault(str(path), dict(actual, registrations=[]))
            require(previous['sha256'] == actual['sha256'] and previous['bytes'] == actual['bytes'],
                    'conflicting registered dependency: ' + str(path))
            previous['registrations'].append(str(registration.relative_to(ROOT)))
    return references


def assess_retained_records():
    """Recompute timing arithmetic; retain the frozen quality decisions verbatim.

    This packaging check does not replace the independent offline quality audit.
    Initial and changed-snapshot decisions are included in the original report.
    """
    report = read(REPORT)
    records = {}
    for path in sorted((ROOT / 'pilot').glob('*/*/*/record.json')):
        record = read(path)
        key = record['stage'], record['case'], record['variant'], record['repeat']
        require(key not in records, 'duplicate cell: ' + str(key))
        for item in record['files'].values():
            require(fingerprint(Path(item['path'])) == item, 'cell payload changed: ' + item['path'])
        payload = Path(record['files']['native.json.gz']['path'])
        native = json.loads(gzip.decompress(payload.read_bytes()))
        require(record['samples_ms'] == native['samples_ms'] and
                record['median_ms'] == statistics.median(native['samples_ms']), 'cell timing differs')
        require(record['status'] == 'measured' and record['configuration_valid'] is True and record['error'] is None,
                'retained screen status changed; review rather than filter failures')
        records[key] = record
    expected = {('aa', case, 'parent_cpu4', repeat) for case in CASES for repeat in [1, 2]}
    expected |= {('comparison', case, variant, repeat) for case in CASES for variant in VARIANTS for repeat in [1, 2]}
    require(set(records) == expected, 'missing or extra scheduled timing cells')
    report_keys = set()
    for cell in report['cells']:
        key = cell['stage'], cell['case'], cell['variant'], cell['repeat']
        require(key not in report_keys, 'duplicate reported cell')
        report_keys.add(key)
        require({k: v for k, v in cell.items() if k != 'quality'} == records[key], 'report/raw cell mismatch')
        require(cell['quality']['verdict'] == 'PASS', 'quality changed; retain and review before packaging')
    require(report_keys == expected, 'report case coverage differs')
    rows = []
    for case, audited in zip(CASES, AUDITED_MS):
        medians = [statistics.median([records['comparison', case, variant, r]['median_ms'] for r in [1, 2]])
                   for variant in VARIANTS]
        require(medians == audited, 'timing table changed: ' + case)
        rows.append({'case': case, 'median_ms': dict(zip(VARIANTS, medians)), 'fixture_quality': 'PASS'})
    return {'schema': 'mesh-onnx.coalescing-screen-timing-table.v1',
            'report': fingerprint(REPORT), 'aggregation': 'median of two process medians; each process has five timed samples',
            'rows': rows, 'cells': len(records), 'speed_claim': 'UNPROVEN',
            'quality_source': 'Retained frozen-checker decisions; separate read-only audit reproduced every decision.'}


def readme(table, hardware, placement, validation, first, second):
    lines = [
        '# Failed generic projection-coalescing screen', '',
        'The candidate remains isolated and unintegrated. The captured smallest-input ANE hypothesis failed: '
        'the matched ANE-requested workload had no observed NE predictions. The full generic actual-ANE goal remains incomplete.', '',
        '| Scope and evidence | Result |', '|---|---|',
        '| Runtime source | `' + validation['source_sha256'] + '` |',
        '| Candidate executable | `' + validation['binaries']['heldout_bench']['sha256'] + '` |',
        '| Validation | 160 library tests passed; 19 ignored; clippy and release build passed |',
        '| Timing screen | 8 CPU A/A controls + 40 comparison cells; 2 warmups and 5 timed samples per process |',
        '| Fixture quality | All 48 pilot records and both hardware records PASS; every initial/changed snapshot retained |',
        '| Cross-batch/padding fixture checks | PASS for all 5 variants |',
        '| Hardware | CPU 0 NE intervals; ANE 0 NE intervals; fully gated ANE predictions 0 |',
        '| Exact timing-cache plan | 1 model; 1,098 operations; CPU preferred 398; usage unavailable 700; ANE preferred 0 |',
        '| Plan operators | Conv 24; channel Slice 18 |',
        '| Qualified speed / physical screen / full goal | UNPROVEN / UNPROVEN / incomplete |', '',
        'The table uses milliseconds and the median of the two process medians. All scheduled variants and cases remain present. '
        '“ANE” identifies the request, not verified device execution. Instrumented timings are excluded.', '',
        '| Case | Parent CPU4 | Parent ANE default4 | Failed Conv | Corridor | Coalesced | Fixture quality |',
        '|---|---:|---:|---:|---:|---:|---|',
    ]
    for row in table['rows']:
        values = ' | '.join(format(row['median_ms'][variant], '.9f') for variant in VARIANTS)
        lines.append('| ' + row['case'] + ' | ' + values + ' | PASS |')
    lines += ['', '| Controller attempt | Retained outcome |', '|---|---|',
              '| Initial hardware controller | ' + json.dumps(first['error']) + ' |',
              '| Explicit second controller | ' + second['phase'] + '; return code ' + str(second['returncode']) + ' |', '',
              'The initial controller failed before native capture because its pilot-state file did not yet exist. '
              'Its launch, driver, log and terminal failure remain beside the separately launched successful attempt. '
              'No initial failure is replaced or presented as a quality-based timing omission.', '',
              'The CPU worker setting is inherited for a short pilot, without fresh tuning or a full-suite speed proof. '
              'Caches start empty per variant/case and are shared across rounds; CPU A/A shares its CPU comparison cache. '
              'OS caches are not flushed. Quality is fixed-fixture decision agreement, not corpus accuracy or general noninferiority.', '',
              'Raw XML, recorded clock metadata and seals remain exact. Historical ns filesystem mtimes are recorded in the seals; '
              'Git checkout does not preserve them. Wall-clock alignment assumes an unchanged host clock. System-wide intervals '
              'lack PID attribution, and recorder launch is not instrument-readiness confirmation. Full executed-provider/modelID '
              'joins are UNPROVEN. Compute-plan preferences describe anticipated placement; unavailable usage is unassigned, '
              'not CPU, ANE, zero cost or evidence of non-execution. Operation counts are not device time.', '',
              'The source proposal and its unformatted inventory are historical. The formatted validation registration is authoritative '
              'for the executed source; candidate-formatted.patch and the reviewed Rust files are included without byte or EOF normalization. '
              'Original models and inputs remain unchanged.', '',
              'All local driver and support scripts are included. external-references.json lists registered source, frozen helpers, '
              'binding checkers, interpreters, tools, models, inputs, binaries and cache files that were not copied; these are local '
              'dependencies, not a claim that the archive is standalone. Full raw timing tensor payloads are fingerprinted but remain local. '
              'Both complete instrumented engine outputs are archived as deterministic gzip with decompressed hashes. Binary traces, '
              'executables and compiler caches remain local. The parent evidence-index checksum update is separate.', '',
              'In every experiment (quantisation, precision, activation bit-width, kernel or graph change, approximation, any optimisation), '
              'measure the speed of every variant even when its quality fails or is broken. Never skip, defer or drop a timing because '
              'quality broke. Record quality and speed side by side, and label a broken-quality row as such, but still time it. '
              'If a timing truly cannot run (the build is refused, or it crashes), report it as NOT RUN with the exact error, never '
              '"skipped because of quality".', '']
    return '\n'.join(lines).encode()


def main():
    require(not DEST.exists(), 'fresh destination required; existing and partial packages are never overwritten')
    decision_paths = {REPORT, *(ROOT / name for name in [
        'validation-attempt1/summary.json', 'hardware-b1-s32/summary.json',
        'hardware-b1-s32/quality-audit.json', 'placement-b1-s32/summary.json',
        'hardware-controller-state.json', 'hardware-controller-state-attempt2.json'])}
    decision_paths.update((ROOT / 'pilot').glob('*/*/*/record.json'))
    decision_paths.update(p for p in (ROOT / 'pilot').glob('**/native.json.gz') if 'cache' not in p.parts)
    decision_before = {str(p): fingerprint(p) for p in decision_paths}
    references = registration_bindings()
    table = assess_retained_records()
    validation = read(ROOT / 'validation-attempt1/summary.json')
    hardware = read(ROOT / 'hardware-b1-s32/summary.json')
    quality = read(ROOT / 'hardware-b1-s32/quality-audit.json')
    placement = read(ROOT / 'placement-b1-s32/summary.json')
    first, second = (read(ROOT / name) for name in ['hardware-controller-state.json', 'hardware-controller-state-attempt2.json'])
    require(validation['all_pass'] and validation['source_unchanged'], 'validation differs')
    require(hardware['rows']['cpu']['all_window']['prediction_intervals'] ==
            hardware['rows']['ane']['all_window']['prediction_intervals'] == 0 and
            hardware['rows']['ane']['gated_window']['fully_contained_predictions'] == 0, 'hardware observations differ')
    require(hardware['physical_screen'] == 'UNPROVEN' and quality['all_outputs_quality'] == 'PASS', 'hardware verdict differs')
    require(placement['models'] == 1 and placement['operations'] == 1098 and
            placement['known_preferred'] == {'cpu': 398, 'unavailable': 700}, 'placement summary differs')
    require(first['terminal'] is True and first['phase'] == 'failed' and
            second['terminal'] is True and second['phase'] == 'finished' and second['returncode'] == 0, 'attempt history differs')
    for device, row in hardware['rows'].items():
        capture = ROOT / 'hardware-b1-s32' / device / 'capture'
        for name, seal in row['raw_clock_seal'].items():
            path = capture / name
            require(sha(path) == seal['sha256'] and path.stat().st_mtime_ns == seal['mtime_ns'],
                    'raw capture byte/timestamp seal changed: ' + str(path))
    selected = {p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py', '.patch', '.json', '.jsonl', '.log', '.md']}
    for folder in ['validation-attempt1', 'placement-b1-s32']:
        selected.update(p for p in (ROOT / folder).rglob('*') if p.is_file())
    selected.update(p for p in (ROOT / 'pilot').rglob('*') if p.is_file() and
                    'cache' not in p.relative_to(ROOT / 'pilot').parts and p.name != 'native.json.gz')
    hardware_root = ROOT / 'hardware-b1-s32'
    selected.update(p for p in hardware_root.rglob('*') if p.is_file() and
                    'hardware.trace' not in p.relative_to(hardware_root).parts and p.name != 'engine.json')
    selected.update(ROOT / n for n in ['source/src/execution/linear.rs', 'source/src/execution/linear/tests.rs'])
    payloads = {p for p in (ROOT / 'pilot').glob('**/native.json.gz') if 'cache' not in p.parts}
    payloads.update(hardware_root.glob('*/capture/engine.json'))
    guarded = selected | payloads
    before = {str(p): fingerprint(p) for p in guarded}
    DEST.mkdir(parents=True, exist_ok=False)
    entries = []
    for source in sorted(selected):
        destination = DEST / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        require(destination.read_bytes() == source.read_bytes(), 'copy changed artifact bytes')
        entries.append(dict(fingerprint(destination), path=str(destination.relative_to(DEST))))
    for source in sorted(hardware_root.glob('*/capture/engine.json')):
        destination = DEST / (str(source.relative_to(ROOT)) + '.gz')
        with destination.open('xb') as stream:
            stream.write(gzip.compress(source.read_bytes(), mtime=0))
        entries.append(dict(fingerprint(destination), path=str(destination.relative_to(DEST)),
                            decompressed_sha256=sha(source), decompressed_bytes=source.stat().st_size))
    local = [fingerprint(p) for p in sorted((ROOT / 'pilot').glob('**/native.json.gz')) if 'cache' not in p.parts]
    external = [dict(v, archived_path=str(Path(k).relative_to(ROOT)) if Path(k) in selected else None)
                for k, v in sorted(references.items())]
    generated = {'README.md': readme(table, hardware, placement, validation, first, second),
                 'comparison-derived.json': json_bytes(table),
                 'external-references.json': json_bytes({'references': external,
                     'limit': 'Fingerprints disclose local dependencies; the archive is not a standalone execution package.'})}
    for name, data in generated.items():
        destination = DEST / name
        with destination.open('xb') as stream:
            stream.write(data)
        entries.append(dict(fingerprint(destination), path=name))
    require({str(p): fingerprint(p) for p in guarded} == before, 'source artifact or raw payload changed during packaging')
    for device, row in hardware['rows'].items():
        capture = hardware_root / device / 'capture'
        require(all(sha(capture / name) == seal['sha256'] and
                    (capture / name).stat().st_mtime_ns == seal['mtime_ns']
                    for name, seal in row['raw_clock_seal'].items()), 'raw timestamp changed during packaging')
    require(registration_bindings() == references, 'registered dependency changed during packaging')
    require({str(p): fingerprint(p) for p in decision_paths} == decision_before,
            'decision evidence changed after the initial packaging snapshot')
    value = {'schema': 'mesh-onnx.failed-projection-coalescing-package.v1', 'files': entries,
             'local_raw_timing_payloads': local, 'packager_sha256': sha(Path(__file__)),
             'integrated': False, 'goal_complete': False, 'speed_claim': 'UNPROVEN',
             'omissions': ['Raw timing tensors, frozen dependencies not explicitly copied, compiler caches, executables and binary traces remain local.',
                           'Git does not preserve historical filesystem ns mtimes; retained raw seals bind the original timestamps.'],
             'parent_checksum_update': 'Root responsibility after review; this script does not update the parent index.'}
    with (DEST / 'checksums.json').open('xb') as stream:
        stream.write(json_bytes(value))
    print(json.dumps({'files': len(entries), 'bytes': sum(e['bytes'] for e in entries), 'destination': str(DEST)}))


if __name__ == '__main__':
    main()
