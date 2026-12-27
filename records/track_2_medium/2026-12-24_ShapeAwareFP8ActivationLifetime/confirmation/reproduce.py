"""Portable fresh eight-H100 fixed paired confirmation protocol; the GPU study uses this entry.

Supply the pinned Torch/FA3 environment and verified public raw data. Default
is a dry run. All training, validation, sources and raw logs stay in a fresh
output directory; no personal paths or previously learned state are required.
Shanghai Innovation Institute (SII, 上海创智学院).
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
    plan = json.loads(Path(__file__).with_name('plan.json').read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path)
    parser.add_argument('--seed', type=int, choices=plan['seeds'], default=plan['seeds'][0])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = root / 'source'
    manifest = json.loads((source / 'manifest.json').read_text())
    for name, expected in manifest.items():
        assert digest(source / name) == expected, name
    pair = dict(seed=args.seed, control_commit='759d97edd2b4f0f4d4b418187639d9c417661930',
                source_pr=449, source_manifest=manifest, world_size=8,
                control_memory_instrumentation_only=True, schedule_regression_gate=True,
                steps=4150, training_targets=1905262592, validation_targets=10485760,
                target_loss=2.92, order=plan['order_by_seed'][str(args.seed)], runs={}, complete=False,
                record_claim=False, training_timer='unchanged upstream timer, excludes validation')
    if not args.execute:
        print(json.dumps(dict(protocol=pair, executes_training=False,
                              data_root=str(args.data_root.resolve()), output=str(args.output.resolve())), indent=2))
        return
    data, output = args.data_root.resolve(), args.output.resolve()
    assert not output.exists(), 'Use a fresh output; preserve previous attempts'
    identity = json.loads((root / 'public-dataset-identity.json').read_text())
    assert identity['all_match'] and len(identity['files']) == 41
    for entry in identity['files']:
        path = data / entry['name']
        assert path.stat().st_size == entry['upstream_bytes'] and digest(path) == entry['upstream_sha256']
    import torch
    from kernels import get_kernel
    assert torch.__version__.split('+')[0] == '2.10.0' and torch.version.cuda == '12.8'
    assert torch.cuda.device_count() == 8
    names = [torch.cuda.get_device_name(i) for i in range(8)]
    assert all('H100' in name for name in names)
    fa3 = get_kernel('devenpzak/flash-attn3-12864',
                     revision='64c1e6d1f2780e7931839f41426ddcdb564a7cb9', trust_remote_code=True)
    binary, = Path(fa3.__file__).parent.glob('_flash_attn3_cuda_*.so')
    assert digest(binary) == '9beee90dbef9c9c221e677dad9f932108b70c46aa35841fc0862281d5b84c09b'
    pair.update(environment=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                                  gpu_names=names, fa3_sha256=digest(binary)),
                public_raw_dataset_hashes_verified=True)
    output.mkdir(parents=True)

    def save():
        path = output / 'pair-results.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(pair, indent=2) + '\n')
        tmp.replace(path)

    save()
    env = os.environ.copy()
    env.pop('DISABLE_FP8', None)
    cache = args.cache_root.resolve() if args.cache_root else output / 'cache'
    env.update(OMP_NUM_THREADS='1', T2_SEED=str(args.seed),
               TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
               TRITON_CACHE_DIR=str(cache / 'triton'))
    initial = []
    for arm in pair['order']:
        work = output / arm
        (work / 'data').mkdir(parents=True)
        (work / 'data/fineweb10B').symlink_to(data, target_is_directory=True)
        for name in ['triton_kernels.py', 'LICENSE', 'selective_fp8_mlp.py']:
            shutil.copyfile(source / name, work / name)
        trainer = {'control':'published_medium.py','candidate':'candidate_medium.py'}[arm]
        shutil.copyfile(source / trainer, work / 'train_gpt_medium.py')
        if arm != 'control':
            shutil.copyfile(source / 'shape_aware_fp8_mlp.py', work / 'shape_aware_fp8_mlp.py')
        run = pair['runs'][arm] = dict(started_epoch=time.time())
        save()
        runenv = dict(env, DATA_PATH=str(work), T2_ARM=arm)
        with (work / 'console.log').open('w') as console:
            p = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                                '--nproc_per_node=8', str(work / 'train_gpt_medium.py')],
                               cwd=work, env=runenv, stdin=subprocess.DEVNULL,
                               stdout=console, stderr=subprocess.STDOUT)
        run.update(exit_code=p.returncode, wall_seconds=time.time() - run['started_epoch'])
        save()
        assert p.returncode == 0, 'Preserve failed run; never retry automatically'
        logs = list((work / 'logs').glob('*.txt'))
        assert len(logs) == 1
        text = logs[0].read_text()
        matches = re.findall(r'^step:4150/4150 val_loss:([0-9.]+) train_time:([0-9.]+)ms ', text, re.M)
        assert len(matches) == 1
        loss, milliseconds = map(float, matches[0])
        first = re.findall(r'^step:0/4150 val_loss:([0-9.]+)', text, re.M)
        assert len(first) == 1
        initial.append(first[0])
        memory = re.findall(r'^formal_peak_bytes allocated=(\d+) reserved=(\d+) world_size=8$', text, re.M)
        assert len(memory) == 1
        run.update(formal_peak_allocated_bytes=int(memory[0][0]), formal_peak_reserved_bytes=int(memory[0][1]))
        if arm != 'control':
            depth = re.findall(r'^depth_schedule step=(\d+) full_depth=(True|False) active_layers=(\d+) global_batch=(\d+)$', text, re.M)
            if plan['early_skipped_layers']:
                count = 16-len(plan['early_skipped_layers'])
                assert depth == [('0','False',str(count),'131072'),('1032','True','16','524288')], depth
            else:
                assert not depth
            run['architecture_verified'] = True
        run.update(validation_loss=loss, training_seconds=milliseconds / 1000,
                   target_reached=loss <= 2.92, log_sha256=digest(logs[0]),
                   initial_validation_loss=float(first[0]))
        save()
    assert len(set(initial)) == 1, 'Initial BF16 validation must match after warmup reset'
    control=pair['runs']['control']
    pair.update(complete=True, initial_validation_matched=True, comparisons={})
    for arm in ['candidate']:
        candidate=pair['runs'][arm]
        pair['comparisons'][arm]=dict(seconds_saved=control['training_seconds']-candidate['training_seconds'],
            time_reduction=1-candidate['training_seconds']/control['training_seconds'],
            loss_delta=candidate['validation_loss']-control['validation_loss'],
            both_target_reached=control['target_reached'] and candidate['target_reached'],
            formal_peak_allocated_bytes_saved=control['formal_peak_allocated_bytes']-candidate['formal_peak_allocated_bytes'])
    save()
    print(json.dumps(pair, indent=2))


if __name__ == '__main__':
    main()
