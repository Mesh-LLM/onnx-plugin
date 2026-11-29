"""Offline screen audit of every retained instrumented output and raw seal."""
import gzip
from pathlib import Path
import hardware_screen as screen

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'registered-v14-default'


def packed(path):
    with gzip.open(path, 'rt') as stream:
        import json
        return json.load(stream)


def main():
    captured = ROOT / 'hardware-b1-s32'
    summary = screen.read(captured / 'summary.json')
    registered = screen.read(captured / 'registration.json')
    paths = [Path(path) for path in registered['bindings']]
    screen.require(screen.fingerprints(paths) == registered['bindings'], 'hardware source or input binding changed')
    checker = screen.load(BASE / 'source/scripts/check_heldout_quality.py', 'linear_hardware_quality')
    aa = ROOT / 'pilot/aa'
    reference = packed(aa / 'b1-s32/r1-parent_cpu4/native.json.gz')
    repeat = packed(aa / 'b1-s32/r2-parent_cpu4/native.json.gz')
    gallery = {key: packed(aa / f'b4-s32/r{number}-parent_cpu4/native.json.gz')
               for key, number in [('reference', 1), ('repeat', 2)]}
    rows = {}
    for device in ['cpu', 'ane']:
        row = summary['rows'][device]
        capture = captured / device / 'capture'
        seals = {name: {'sha256': screen.sha(capture / name), 'mtime_ns': (capture / name).stat().st_mtime_ns}
                 for name in row['raw_clock_seal']}
        screen.require(seals == row['raw_clock_seal'], 'raw capture or timestamp seal changed')
        result = checker.compare_records('minilm', reference, repeat, screen.read(capture / 'engine.json'), gallery_record=gallery)
        rows[device] = {'quality': result, 'raw_seals_valid': True}
    screen.write(captured / 'quality-audit.json', {'all_outputs_quality': 'PASS' if all(row['quality']['verdict'] == 'PASS' for row in rows.values()) else 'FAIL',
                  'rows': rows, 'source_sha256': screen.sha(Path(__file__)), 'full_goal': 'UNPROVEN',
                  'physical_hypothesis': ('PASS for hardware screen only' if summary['physical_screen'] == 'PASS' else 'FAIL: captured candidate had zero ANE intervals' if summary['gates']['both_captured'] and summary['gates']['both_raw_seals_valid'] and summary['gates']['final_bindings_unchanged'] and summary['rows']['ane']['all_window']['prediction_intervals'] == 0 else 'UNPROVEN'),
                  'quality_scope': 'fixture task decisions for initial and every changed output; no broad accuracy claim'})


if __name__ == '__main__':
    main()
