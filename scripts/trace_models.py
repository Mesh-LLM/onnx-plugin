#!/usr/bin/env python3
"""Post-warmup ANE hardware capture for a native task; never use these timings."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET
from trace_indra import summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['indra','clip','whisper','depth'], required=True)
    p.add_argument('--device', choices=['cpu','ane'], required=True)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--binary', type=Path, default=Path('target/release/examples/models_bench'))
    p.add_argument('--iterations', type=int, default=60)
    p.add_argument('--recording-mode', choices=['neural-engine','coreml'], default='neural-engine')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    ready = (args.out/'ready').resolve()
    start = (args.out/'start').resolve()
    trace = (args.out/'hardware.trace').resolve()
    binary_hash = sha(args.binary)
    child = recorder = None
    with (args.out/'engine.log').open('w') as engine_log, (args.out/'record.log').open('w') as record_log:
        try:
            child = subprocess.Popen([str(args.binary.resolve()),'--task',args.task,'--device',args.device,'--cpu-threads',str(args.cpu_threads),'--model-dir',str(args.model_dir.resolve()),'--warmups','2','--iterations',str(args.iterations),'--ready-file',str(ready),'--start-file',str(start),'--output',str((args.out/'engine.json').resolve())],stdout=engine_log,stderr=subprocess.STDOUT)
            deadline = time.monotonic()+600
            while not ready.exists():
                if child.poll() is not None: raise RuntimeError('engine failed before warmup; see engine.log')
                if time.monotonic()>deadline: raise RuntimeError('engine warmup timeout')
                time.sleep(.1)
            instrument = ['--instrument','Neural Engine'] if args.recording_mode == 'neural-engine' else ['--template','Core ML']
            recorder = subprocess.Popen(['xcrun','xctrace','record',*instrument,'--all-processes','--time-limit','8s','--output',str(trace)],stdout=record_log,stderr=subprocess.STDOUT)
            time.sleep(3)
            if recorder.poll() is not None: raise RuntimeError('recorder exited before workload release')
            start.write_text('start\n')
            child.wait(timeout=600)
            if child.returncode: raise RuntimeError('engine failed; see engine.log')
            recorder.wait(timeout=240)
            if recorder.returncode: raise RuntimeError('recorder failed; see record.log')
        finally:
            for process in [child,recorder]:
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait(timeout=30)
    toc = args.out/'toc.xml'
    subprocess.run(['xcrun','xctrace','export','--input',str(trace),'--toc','--output',str(toc.resolve())],check=True,capture_output=True,timeout=180)
    schemas = {t.attrib['schema'] for t in ET.parse(toc).findall('.//table')}
    reports = {}
    for schema in ['ane-hw-intervals','ane-hw-intervals-internal']:
        if schema not in schemas: continue
        xml = args.out/(schema+'.xml')
        subprocess.run(['xcrun','xctrace','export','--input',str(trace),'--xpath',f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]','--output',str(xml.resolve())],check=True,capture_output=True,timeout=180)
        reports[schema] = summarize(xml)
    if sha(args.binary)!=binary_hash: raise RuntimeError('benchmark executable changed')
    result = {'task':args.task,'device':args.device,'cpu_threads':args.cpu_threads,'binary_sha256':binary_hash,'script_sha256':sha(Path(__file__)),'image_sha256':sha(Path('tests/fixtures/scan.png')),'audio_sha256':sha(Path('tests/fixtures/speech.wav')),'schemas':reports,'recording_mode':args.recording_mode,'capture':'8 seconds after warmup; workload released 3 seconds after recorder process launch','limits':'System-wide activity, corroborate with matching CPU control and executed-partition compute plans. Instrumented times excluded from latency claims.'}
    (args.out/'hardware-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='schemas'}),flush=True)
    print({s:{k:v for k,v in r.items() if k!='intervals'} for s,r in reports.items()},flush=True)


if __name__ == '__main__':
    main()
