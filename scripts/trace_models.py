#!/usr/bin/env python3
"""Collect post-warmup hardware evidence, separately from performance timings.

Examples (repeat each exact case with --device cpu as its matched control):
  python3 scripts/trace_models.py --task depth --device ane --model-dir MODELS \\
    --image INPUT.png --binary target/release/examples/models_bench --out CAPTURE
  python3 scripts/trace_models.py --task minilm --device ane --model-dir MODELS \\
    --batch 4 --sequence-length 128 --binary target/release/examples/heldout_bench \\
    --iterations 1000 --out CAPTURE

Choose enough iterations to overlap the recording window; fast models can finish
60 iterations quickly. Capture completion never establishes hardware PASS: join
matched CPU controls with ORT executed partitions and their exact compute plans.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from trace_indra import summarize
from benchmark_zero_touch import ane_policy_errors, cpu_only_control


HELDOUT = {'mobilenet', 'minilm'}
LIMITS = (
    'Neural Engine intervals are system-wide and do not attribute activity to the '
    'benchmark PID. Recorder process launch is not confirmation of instrument '
    'readiness. Corroborate with an exact input/shape/binary/model-matched CPU '
    'control, ORT executed Core ML partitions, and compute plans for those exact '
    'partitions. Compute-plan preference alone is not executed-device proof. '
    'Instrumented timings are excluded from latency and throughput claims. '
    'Before/after hashes establish snapshot equality, not absence of transient changes.'
)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def file_record(path):
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def asset_manifest(root):
    if not root.is_dir():
        raise ValueError(f'model directory does not exist: {root}')
    files = [dict(file_record(path), relative_path=path.relative_to(root).as_posix())
             for path in sorted(root.rglob('*')) if path.is_file()]
    if not files:
        raise ValueError(f'model directory contains no files: {root}')
    # Include all assets, including tokenizers and ONNX external tensor data.
    encoded = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    return {'root': str(root.resolve()), 'file_count': len(files), 'files': files,
            'sha256': hashlib.sha256(encoded).hexdigest()}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_owned_group(process):
    """Every caller creates a new session, so only its process group is signaled."""
    if process is None:
        return
    # Reap an exited leader before signaling (macOS can reject zombie-only groups).
    process.poll()
    # A leader may have exited while its descendants still own the group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 3
    while group_exists(process.pid) and time.monotonic() < deadline:
        process.poll()  # Reap the leader while waiting for descendants to stop.
        time.sleep(.05)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=30)


def launch(command, log):
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


def export_trace(command, log, commands, timeout):
    commands.append(command)
    process = None
    try:
        process = launch(command, log)
        process.wait(timeout=timeout)
        if process.returncode:
            raise RuntimeError(f'export exited {process.returncode}: {shlex.join(command)}; see export.log')
    finally:
        stop_owned_group(process)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=['indra', 'clip', 'whisper', 'depth', 'mobilenet', 'minilm'], required=True)
    p.add_argument('--device', choices=['cpu', 'ane'], required=True)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--binary', type=Path, help='Exact executable; defaults to models_bench or heldout_bench by task')
    p.add_argument('--image', type=Path, default=Path('tests/fixtures/scan.png'))
    p.add_argument('--audio', type=Path, help='Whisper WAV; defaults to tests/fixtures/speech.wav')
    p.add_argument('--batch', type=int, help='heldout_bench only; default 1')
    p.add_argument('--sequence-length', type=int, help='heldout_bench only; default 32')
    p.add_argument('--warmups', type=int, default=2)
    p.add_argument('--iterations', type=int, default=60)
    p.add_argument('--capture-seconds', type=float, default=8)
    p.add_argument('--release-delay-seconds', type=float, default=3)
    p.add_argument('--warmup-timeout', type=float, default=600)
    p.add_argument('--workload-timeout', type=float, default=600)
    p.add_argument('--recorder-timeout', type=float, default=240)
    p.add_argument('--export-timeout', type=float, default=180)
    p.add_argument('--recording-mode', choices=['neural-engine', 'coreml'], default='neural-engine')
    return p


def validate_args(p, args):
    if args.iterations <= 0 or args.cpu_threads <= 0 or args.warmups < 0:
        p.error('iterations and cpu-threads must be positive; warmups must be nonnegative')
    for name in ('capture_seconds', 'warmup_timeout', 'workload_timeout', 'recorder_timeout', 'export_timeout'):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            p.error(f'--{name.replace("_", "-")} must be finite and positive')
    if not math.isfinite(args.release_delay_seconds) or not 0 <= args.release_delay_seconds < args.capture_seconds:
        p.error('release delay must be nonnegative and smaller than capture duration')
    if args.task not in HELDOUT and (args.batch is not None or args.sequence_length is not None):
        p.error('--batch and --sequence-length require mobilenet or minilm (heldout_bench)')
    if args.audio is not None and args.task != 'whisper':
        p.error('--audio requires whisper')
    if args.task in HELDOUT:
        args.batch = 1 if args.batch is None else args.batch
        args.sequence_length = 32 if args.sequence_length is None else args.sequence_length
        if args.task == 'mobilenet' and args.batch != 1:
            p.error('mobilenet requires --batch 1')
        if args.task == 'minilm' and (args.batch not in (1, 4) or args.sequence_length not in (32, 128)):
            p.error('minilm requires --batch 1/4 and --sequence-length 32/128')
    if args.binary is None:
        args.binary = Path('target/release/examples') / ('heldout_bench' if args.task in HELDOUT else 'models_bench')
    if args.task == 'whisper' and args.audio is None:
        args.audio = Path('tests/fixtures/speech.wav')
    args.binary = args.binary.resolve()
    args.model_dir = args.model_dir.resolve()
    args.out = args.out.resolve()
    if args.out.is_relative_to(args.model_dir):
        p.error('--out must be outside --model-dir to keep model assets unchanged')


def native_command(args, ready, start):
    command = [str(args.binary), '--task', args.task, '--device', args.device,
               '--cpu-threads', str(args.cpu_threads), '--model-dir', str(args.model_dir),
               '--warmups', str(args.warmups), '--iterations', str(args.iterations),
               '--ready-file', str(ready), '--start-file', str(start),
               '--output', str(args.out / 'engine.json')]
    # models_bench decodes its image even for Whisper; MiniLM never reads it.
    command += ['--image', str(args.image.resolve())]
    if args.task == 'whisper':
        command += ['--audio', str(args.audio.resolve())]
    if args.task in HELDOUT:
        command += ['--batch', str(args.batch), '--sequence-length', str(args.sequence_length)]
    return command


def provenance(args):
    inputs = {}
    if args.task != 'minilm':
        inputs['image'] = file_record(args.image)
    if args.task == 'whisper':
        inputs['audio'] = file_record(args.audio)
    return {'binary': file_record(args.binary), 'inputs': inputs,
            'model_assets': asset_manifest(args.model_dir)}


def main():
    p = parser()
    args = p.parse_args()
    validate_args(p, args)
    # Convert termination into an unwind so owned child groups are cleaned up.
    def terminated(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminated)
    args.out.mkdir(parents=True, exist_ok=False)
    ready, start, trace = (args.out / name for name in ('ready', 'start', 'hardware.trace'))
    command = native_command(args, ready, start)
    instrument = ['--instrument', 'Neural Engine'] if args.recording_mode == 'neural-engine' else ['--template', 'Core ML']
    recorder_command = ['xcrun', 'xctrace', 'record', *instrument, '--all-processes',
                        '--time-limit', f'{args.capture_seconds:g}s', '--output', str(trace)]
    result = {'task': args.task, 'device': args.device, 'cpu_threads': args.cpu_threads,
              'status': 'FAILED', 'hardware_verdict': 'UNPROVEN', 'pid': None,
              'command': command, 'command_shell': shlex.join(command), 'cwd': str(Path.cwd()),
              'binary': str(args.binary), 'model_dir': str(args.model_dir),
              'input_arguments': {'image': str(args.image.resolve()),
                                  'audio': str(args.audio.resolve()) if args.audio else None,
                                  'batch': args.batch, 'sequence_length': args.sequence_length},
              'warmups': args.warmups, 'iterations': args.iterations,
              'timeouts_seconds': {'warmup': args.warmup_timeout, 'workload': args.workload_timeout,
                                   'recorder': args.recorder_timeout, 'export': args.export_timeout},
              'script_sha256': sha(Path(__file__)), 'recording_mode': args.recording_mode,
              'recorder_command': recorder_command, 'export_commands': [], 'schemas': {},
              'capture': {'requested_seconds': args.capture_seconds,
                          'release_delay_seconds': args.release_delay_seconds,
                          'clock': 'time.monotonic; process launch does not establish recorder readiness'},
              'limits': LIMITS}
    child = recorder = None
    failure = None
    try:
        result['provenance_before'] = provenance(args)
        write_json(args.out / 'assets-before.json', result['provenance_before']['model_assets'])
        write_json(args.out / 'capture-request.json', result)
        with (args.out / 'engine.log').open('w') as engine_log, (args.out / 'record.log').open('w') as record_log:
            try:
                child = launch(command, engine_log)
                result['pid'] = child.pid
                result['process_group'] = child.pid
                deadline = time.monotonic() + args.warmup_timeout
                while not ready.exists():
                    if child.poll() is not None:
                        raise RuntimeError(f'engine exited {child.returncode} before warmup; see engine.log')
                    if time.monotonic() >= deadline:
                        raise TimeoutError('engine warmup timeout; see engine.log')
                    time.sleep(.1)
                result['ready_file_contents'] = ready.read_text()
                if ready.read_text().strip() != str(child.pid):
                    raise RuntimeError('ready-file PID differs from benchmark child PID')
                recorder_launch = time.monotonic()
                recorder = launch(recorder_command, record_log)
                result['recorder_pid'] = recorder.pid
                result['capture']['recorder_launch_monotonic'] = recorder_launch
                deadline = recorder_launch + args.release_delay_seconds
                while time.monotonic() < deadline:
                    if recorder.poll() is not None:
                        raise RuntimeError(f'recorder exited {recorder.returncode} before workload release; see record.log')
                    if child.poll() is not None:
                        raise RuntimeError(f'engine exited {child.returncode} during handshake; see engine.log')
                    time.sleep(min(.1, max(0, deadline - time.monotonic())))
                if recorder.poll() is not None or child.poll() is not None:
                    raise RuntimeError('engine or recorder exited before workload release; see logs')
                result['capture']['workload_release_monotonic'] = time.monotonic()
                start.write_text('start\n')
                deadline = time.monotonic() + args.workload_timeout
                while child.poll() is None:
                    if recorder.poll() is not None and recorder.returncode:
                        raise RuntimeError(f'recorder exited {recorder.returncode}; see record.log')
                    if time.monotonic() >= deadline:
                        raise TimeoutError('engine workload timeout; see engine.log')
                    time.sleep(.05)
                completion = time.monotonic()
                result['capture']['workload_completion_observed_monotonic'] = completion
                release = result['capture']['workload_release_monotonic']
                result['capture']['nominal_workload_overlap_seconds'] = max(0, min(completion, recorder_launch + args.capture_seconds) - release)
                result['capture']['workload_completion_limit'] = 'Polling observation includes up to 50ms delay; nominal overlap assumes recording began at process launch.'
                if child.returncode:
                    raise RuntimeError(f'engine exited {child.returncode}; see engine.log')
                recorder.wait(timeout=args.recorder_timeout)
                if recorder.returncode:
                    raise RuntimeError(f'recorder exited {recorder.returncode}; see record.log')
                if result['capture']['nominal_workload_overlap_seconds'] <= 0:
                    raise RuntimeError('no nominal post-warmup workload overlap with requested capture window')
            finally:
                cleanup_errors = []
                for process in (child, recorder):
                    try:
                        stop_owned_group(process)
                    except Exception as error:
                        cleanup_errors.append(f'{type(error).__name__}: {error}')
                if cleanup_errors:
                    result['cleanup_errors'] = cleanup_errors
                result['engine_returncode'] = child.returncode if child else None
                result['recorder_returncode'] = recorder.returncode if recorder else None
            if result.get('cleanup_errors'):
                raise RuntimeError(f'owned process group cleanup failed: {result["cleanup_errors"]}')
        with (args.out / 'export.log').open('w') as export_log:
            toc = args.out / 'toc.xml'
            export_trace(['xcrun', 'xctrace', 'export', '--input', str(trace), '--toc', '--output', str(toc)], export_log, result['export_commands'], args.export_timeout)
            schemas = {table.attrib['schema'] for table in ET.parse(toc).findall('.//table') if 'schema' in table.attrib}
            result['available_schemas'] = sorted(schemas)
            for schema in ('ane-hw-intervals', 'ane-hw-intervals-internal'):
                if schema not in schemas:
                    continue
                xml = args.out / (schema + '.xml')
                export_trace(['xcrun', 'xctrace', 'export', '--input', str(trace), '--xpath', f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]', '--output', str(xml)], export_log, result['export_commands'], args.export_timeout)
                result['schemas'][schema] = summarize(xml)
        result['status'] = 'CAPTURED'
    except BaseException as error:
        failure = error
        result['error'] = f'{type(error).__name__}: {error}'
    finally:
        try:
            result['provenance_after'] = provenance(args)
            write_json(args.out / 'assets-after.json', result['provenance_after']['model_assets'])
            result['provenance_unchanged'] = result.get('provenance_before') == result['provenance_after']
            if not result['provenance_unchanged']:
                raise RuntimeError('benchmark binary, input or model assets changed during capture')
        except Exception as error:
            result['integrity_error'] = f'{type(error).__name__}: {error}'
            result['provenance_unchanged'] = False
            if failure is None:
                failure = error
                result['error'] = result['integrity_error']
        if failure is not None:
            result['status'] = 'FAILED'
        before = result.get('provenance_before', {})
        result['binary_sha256'] = before.get('binary', {}).get('sha256')
        for name, record in before.get('inputs', {}).items():
            result[name + '_sha256'] = record['sha256']
        if (args.out / 'engine.json').is_file():
            result['engine_output'] = file_record(args.out / 'engine.json')
            try:
                native = json.loads((args.out / 'engine.json').read_text())
                result['cpu_only_control'] = cpu_only_control(native) or (args.device == 'ane' and os.environ.get('ONNX_COREML_CPU_ONLY_CONTROL') == '1')
                result['native_policy'] = {key: native[key] for key in ('coreml_cpu_only_control', 'cpu_only_control', 'coreml_policy', 'execution_info') if key in native}
                result['ane_policy_errors'] = ane_policy_errors(result, args.device)
            except (ValueError, TypeError) as error:
                result['ane_policy_errors'] = [f'native policy unreadable: {type(error).__name__}: {error}']
            result['ane_policy_valid'] = not result['ane_policy_errors']
        write_json(args.out / 'hardware-summary.json', result)
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ('schemas', 'provenance_before', 'provenance_after')}, indent=2), flush=True)
    print({schema: {key: value for key, value in report.items() if key != 'intervals'}
           for schema, report in result['schemas'].items()}, flush=True)
    if failure is not None:
        raise failure


if __name__ == '__main__':
    main()
