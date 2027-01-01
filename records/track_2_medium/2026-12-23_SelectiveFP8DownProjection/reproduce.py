"""Launch the frozen four-pair protocol; dry-run unless --execute is supplied.

This portable launcher copies the exact measured training sources. The original
Inspire driver performed the same launches after staging its offline runtime.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    record = Path(__file__).resolve().parent
    source = record / 'source'
    manifest = json.loads((source / 'manifest.json').read_text())
    for name, expected in manifest.items():
        assert digest(source / name) == expected, name
    root = args.output.resolve()
    seeds = [841, 842, 843, 844]
    state = dict(seeds=seeds, hardware='8xH100, one node', runs={}, complete=False,
                 record_claim=False, order={str(s): ['candidate', 'control'] if s % 2
                                          else ['control', 'candidate'] for s in seeds})
    if not args.execute:
        print(json.dumps(dict(protocol=state, output=str(root), data_root=str(args.data_root.resolve()),
                              executes_training=False), indent=2))
        return
    assert not root.exists(), 'Use a fresh output directory; preserve previous runs'
    identity = json.loads((record / 'data-sha256.json').read_text())['files']
    data = args.data_root.resolve()
    for name, expected in identity.items():
        path = data / name
        assert path.stat().st_size == expected['bytes'] and digest(path) == expected['sha256'], name
    import torch
    assert torch.__version__.split('+')[0] == '2.10.0' and torch.version.cuda == '12.8'
    assert torch.cuda.device_count() == 8
    names = [torch.cuda.get_device_name(i) for i in range(8)]
    assert all('H100' in name for name in names)
    environment = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, gpu_names=names)
    root.mkdir(parents=True)
    state['new_host_raw_dataset_hashes_verified'] = True

    def save(path, value):
        path.write_text(json.dumps(value, indent=2) + '\n')

    env = os.environ.copy()
    env.pop('DISABLE_FP8', None)
    env.update(OMP_NUM_THREADS='1', TORCHINDUCTOR_CACHE_DIR=str(root / 'cache/inductor'),
               TRITON_CACHE_DIR=str(root / 'cache/triton'))
    save(root / 'confirmation-results.json', state)
    for seed in seeds:
        path = root / f'seed-{seed}'
        path.mkdir()
        pair = dict(seed=seed, official_hardware_required=True, source_manifest=manifest,
                    source_pr=440, control_commit='54f33f63bcf466c06389392f5b4f083fa480dff9',
                    steps=4150, training_targets=1905262592, validation_targets=10485760,
                    target_loss=2.92, order=state['order'][str(seed)], environment=environment,
                    training_timer='unchanged upstream timer, excludes validation', runs={}, complete=False)
        state['runs'][str(seed)] = dict(started_epoch=time.time())
        for arm in pair['order']:
            work = path / arm
            (work / 'data').mkdir(parents=True)
            (work / 'data/fineweb10B').symlink_to(data, target_is_directory=True)
            for name in ['triton_kernels.py', 'LICENSE']:
                shutil.copyfile(source / name, work / name)
            trainer = 'candidate_medium.py' if arm == 'candidate' else 'upstream_medium.py'
            shutil.copyfile(source / trainer, work / 'train_gpt_medium.py')
            if arm == 'candidate':
                shutil.copyfile(source / 'selective_fp8_mlp.py', work / 'selective_fp8_mlp.py')
            runenv = dict(env, T2_SEED=str(seed), T2_ARM=arm, DATA_PATH=str(work))
            run = pair['runs'][arm] = dict(started_epoch=time.time())
            save(path / 'pair-results.json', pair)
            with (work / 'console.log').open('w') as console:
                process = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                                          '--nproc_per_node=8', 'train_gpt_medium.py'], cwd=work,
                                         env=runenv, stdin=subprocess.DEVNULL,
                                         stdout=console, stderr=subprocess.STDOUT)
            run.update(exit_code=process.returncode, wall_seconds=time.time() - run['started_epoch'])
            save(path / 'pair-results.json', pair)
            assert process.returncode == 0, 'Failed run preserved; no automatic retry'
            logs = list((work / 'logs').glob('*.txt'))
            assert len(logs) == 1
            metrics = re.findall(r'^step:4150/4150 val_loss:([0-9.]+) train_time:([0-9.]+)ms ',
                                 logs[0].read_text(), re.MULTILINE)
            assert len(metrics) == 1
            loss, milliseconds = map(float, metrics[0])
            run.update(validation_loss=loss, training_seconds=milliseconds / 1000,
                       target_reached=loss <= 2.92, log_sha256=digest(logs[0]))
            save(path / 'pair-results.json', pair)
        control, candidate = (pair['runs'][arm] for arm in ['control', 'candidate'])
        pair.update(complete=True, seconds_saved=control['training_seconds'] - candidate['training_seconds'],
                    loss_delta=candidate['validation_loss'] - control['validation_loss'],
                    both_target_reached=control['target_reached'] and candidate['target_reached'])
        save(path / 'pair-results.json', pair)
        state['runs'][str(seed)]['pair'] = pair
        save(root / 'confirmation-results.json', state)
    state['complete'] = True
    save(root / 'confirmation-results.json', state)


if __name__ == '__main__':
    main()
