"""Portable single-node Track 2 experiment. The default performs local checks only."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

def checked_sources(source):
    modules=('train_gpt_medium.py','triton_kernels.py','selective_fp8_mlp.py','shape_aware_fp8_mlp.py')
    for arm in ('base','trial'):
        folder=source/arm
        assert folder.is_dir()
        files=set(f.name for f in folder.iterdir())
        assert not files-set(modules)-{'shifted_rope.py','LICENSE','__pycache__'}, 'Unexpected input files'
        assert all(f in files for f in modules)
        for filename in files-{'LICENSE','__pycache__'}:
            f=folder/filename
            assert f.is_file() and not f.is_symlink()
            s=f.read_text(encoding='utf-8')
            ast.parse(s)
            assert not any(k in s for k in ('/Users/','/inspire/','/home/','/root/'))
        main=(folder/'train_gpt_medium.py').read_text()
        assert 'num_scheduled_iterations: int = 4125' in main and 'num_extension_iterations: int = 25' in main
        assert '10485760' in main and 'warmup_reset_verified' in main
        assert 'os.environ.get("T2_SEED"' in main
    for s in ('selective_fp8_mlp.py','triton_kernels.py'):
        assert (source/'trial'/s).read_bytes()==(source/'base'/s).read_bytes()
    a,b=((source/k/'train_gpt_medium.py').read_text() for k in ('base','trial'))
    assert a[a.index('def _load_data_shard('):]==b[b.index('def _load_data_shard('):]
    assert a.count('torch.compile(')==b.count('torch.compile(')
    if (source/'trial'/'shifted_rope.py').exists():
        assert 'HeadTransform.apply' in b and 'from shifted_rope import HeadTransform' in b
    assert a!=b

def get_shards(data):
    root=Path(__file__).resolve().parent
    expected=json.loads((root/'hf-manifest.json').read_text())
    train=['fineweb_train_%06d.bin'%i for i in range(1,41)]
    val=['fineweb_val_000000.bin']
    assert sorted(p.name for p in data.glob('fineweb_train_*.bin'))[:40]==train
    assert sorted(p.name for p in data.glob('fineweb_val_*.bin'))[:1]==val
    for key in val+train:
        dig=hashlib.sha256()
        with (data/key).open('rb') as fp:
            for x in iter(lambda:fp.read(8388608),b''):
                dig.update(x)
        assert dig.hexdigest()==expected[key],key
    return train+val

def consume(output,arm,i,seed,elapsed,historical=False):
    from audit_medium import parse,num_train
    tag=f'{i:02d}-{arm}-{seed}'
    wd=output/tag
    log,=(wd/'logs').glob('*.txt')
    dest=output/(tag+'.txt')
    if dest.exists():raise FileExistsError(dest)
    shutil.copyfile(log,dest)
    if historical and arm=='base':
        from audit_anchor import parse_archive
        vals=parse_archive(dest.read_text(),wd,seed)
        ntx=2176974848
        info={}
    else:
        vals,peak=parse(dest.read_text(),wd,seed,arm)
        ntx=num_train()
        info={'peak':peak}
    record=dict(order=i,arm=arm,seed=seed,steps=vals[-1][0],tokens=ntx,initial=vals[0][1],
                train_ms=vals[-1][2],loss=vals[-1][1],wall=round(elapsed,2),**info)
    if historical:record['reference']='historical18'
    with (output/'scores.jsonl').open('a') as f:
        print(json.dumps(record),file=f)
    print(json.dumps(record),flush=True)

def train(source,data,output,seed,reference=None,offline=None):
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    if any(output.is_relative_to(root)for root in (source,data)):raise ValueError("Keep run output outside source and data")
    if os.getenv("DISABLE_FP8"):raise ValueError('Remove DISABLE_FP8 to match the parent')
    hw=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total',
                              '--format=csv,noheader'],text=True).strip().splitlines()
    if len(hw)!=8 or not all('H100' in x for x in hw):
        raise RuntimeError('Use one dedicated node with eight NVIDIA H100 GPUs')
    # Exit the preflight process before torchrun so GPU 0 keeps no extra context.
    subprocess.run([sys.executable,'-c',"""
import torch, triton
assert __debug__ and torch.cuda.device_count()==8
assert all('H100' in torch.cuda.get_device_name(i) for i in range(8))
assert torch.__version__.split('+')[0]=='2.10.0' and torch.version.cuda=='12.8'
assert triton.__version__=='3.6.0'
"""],check=True)
    if offline:
        assert offline.is_dir() and (offline/'__init__.py').is_file()
        binary,=offline.glob('_flash_attn3_cuda_*.so')
        assert hashlib.sha256(binary.read_bytes()).hexdigest()=='9beee90dbef9c9c221e677dad9f932108b70c46aa35841fc0862281d5b84c09b'
    assert shutil.disk_usage(output.parent).free>=18*1024**3
    print('Checking the first 40 public training shards and validation once, before launching.',flush=True)
    names=get_shards(data)
    output.mkdir(mode=0o700)
    dataset=output/'data/fineweb10B'
    dataset.mkdir(parents=True)
    for name in names:(dataset/name).symlink_to((data/name).resolve(strict=True))
    if offline:
        provider=output/'pinned'
        provider.mkdir()
        (provider/'fa3_local').symlink_to(offline,target_is_directory=True)
        shutil.copyfile(Path(__file__).with_name('offline_provider.py'),provider/'kernels.py')
    def report(*x):
        with (output/'status.txt').open('a') as f:print(round(time.monotonic()-t0),*x,file=f)
        print(*x,flush=True)
    t0=time.monotonic()
    report('hardware',len(hw),hw[0])
    order=['trial','base'] if seed%2 else ['base','trial']
    for i,arm in enumerate(order):
        tag=f'{i:02d}-{arm}-{seed}'
        cwd=output/tag
        folder=reference if reference and arm=='base' else source/arm
        shutil.copytree(folder,cwd,ignore=shutil.ignore_patterns('__pycache__'))
        cache=cwd/'cache'
        cache.mkdir()
        env=os.environ.copy()
        for var in ('PYTHONPATH','TRAIN_SEED','NUM_SCHEDULED_ITERATIONS','TORCH_LOGS'):
            env.pop(var,None)
        if offline:env.update(PYTHONPATH=str(provider),HF_HUB_OFFLINE='1')
        env.update(DATA_PATH=str(output),T2_ARM=arm,T2_SEED=str(seed),OMP_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',
                   TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
                   CUDA_CACHE_PATH=str(cache/'cuda'),TORCH_EXTENSIONS_DIR=str(cache/'extensions'))
        report('begin',tag)
        t=time.monotonic()
        with (output/(tag+'.stdout')).open('xb') as log:
            subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=8',
                           'train_gpt_medium.py'],cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        consume(output,arm,i,seed,time.monotonic()-t,reference is not None)
    report('done')
    if reference is None:
        from audit_medium import scan
        print(scan(output,source)[0])
    else:
        from audit_anchor import scan_archive
        print(scan_archive(output,reference,source/'trial'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'source')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--data',type=Path,help='Directory containing the original fineweb_train_*.bin and fineweb_val_000000.bin')
    p.add_argument('--out',type=Path,help='A fresh path for one pair. Its parent must exist.')
    p.add_argument('--run',action='store_true',help='Launch two complete training runs on a dedicated node.')
    p.add_argument('--record18',action='store_true',help='Use a separate 4740-step historical baseline')
    p.add_argument('--offline-fa3-dir',type=Path,help='Trusted, unpacked pinned FA3 Python package with its verified CUDA binary')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Keep Python assertions enabled')
    if not 0<=args.seed<2**32:p.error('invalid seed')
    os.umask(0o077)
    source=args.source.resolve(strict=True)
    checked_sources(source)
    ref=None
    if args.record18:
        ref=Path(__file__).resolve().parent/'historical/source'
        assert 'num_scheduled_iterations: int = 4700' in (ref/'train_gpt_medium.py').read_text()
        assert (ref/'triton_kernels.py').read_bytes()==(source/'base/triton_kernels.py').read_bytes()
    print('PASS source preflight',args.seed,'trial-first' if args.seed%2 else 'base-first','record18' if ref else 'matched')
    if args.run:
        if not args.data or not args.out:p.error('--run requires --data and --out')
        if args.out.is_symlink():p.error('Output may not be a link')
        offline=args.offline_fa3_dir.resolve(strict=True) if args.offline_fa3_dir else None
        train(source,args.data.resolve(strict=True),args.out.resolve(),args.seed,ref,offline)
if __name__=='__main__':main()
