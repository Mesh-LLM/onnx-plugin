#!/usr/bin/env python3
"""Reuse an exact frozen recorder helper; omit only the ANE default worker flag."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def remove_default_worker_flag(command, device, threads):
    if device != 'ane' or threads != 4:
        raise ValueError('native default omission requires ANE and resolved default workers')
    result = list(command)
    if result.count('--cpu-threads') != 1:
        raise ValueError('frozen helper has an unsupported worker command')
    index = result.index('--cpu-threads')
    if result[index + 1] != '4':
        raise ValueError('frozen helper default workers changed')
    del result[index:index + 2]
    return result


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--frozen-helper', type=Path, required=True)
    parser.add_argument('--frozen-helper-sha256', required=True)
    parser.add_argument('--native-default-ane', action='store_true')
    args, remaining = parser.parse_known_args()
    helper = args.frozen_helper.resolve()
    if digest(helper) != args.frozen_helper_sha256:
        raise RuntimeError('frozen trace helper changed before wrapper import')
    sys.path.insert(0, str(helper.parent))
    spec = importlib.util.spec_from_file_location('default_ane_exact_frozen_trace', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.native_command
    if args.native_default_ane:
        def command(native_args, ready, start):
            return remove_default_worker_flag(original(native_args, ready, start), native_args.device, native_args.cpu_threads)
        module.native_command = command
    sys.argv = [str(helper), *remaining]
    module.main()
    if digest(helper) != args.frozen_helper_sha256:
        raise RuntimeError('frozen trace helper changed during capture')


if __name__ == '__main__':
    main()
