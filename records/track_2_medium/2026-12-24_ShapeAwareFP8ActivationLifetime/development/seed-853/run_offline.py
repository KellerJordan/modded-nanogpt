"""Platform-only offline environment setup, then the unmodified public entry."""
from pathlib import Path
import json
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
local = Path('/tmp/ngpt-combined-v2-1224')
assets = local / 'runtime-assets'
dependencies = local / 'dependencies'
with (root / 'dependencies.log').open('w') as log:
    p = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index',
                        '--find-links', str(assets / 'wheels'), '--target', str(dependencies),
                        'kernels==0.16.1', 'huggingface-hub==1.29.0',
                        'typing-extensions==4.15.0', 'nvidia-cuda-runtime==13.0.96'],
                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=180)
assert p.returncode == 0
cudart = list(dependencies.rglob('libcudart.so.13'))
assert len(cudart) == 1
env = os.environ.copy()
env.update(PYTHONPATH=str(dependencies) + os.pathsep + env.get('PYTHONPATH', ''),
           LD_LIBRARY_PATH=str(cudart[0].parent) + os.pathsep + env.get('LD_LIBRARY_PATH', ''),
           HF_HOME=str(assets / 'hf-cache'), HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1',
           TORCHINDUCTOR_CACHE_DIR=str(local / 'verification-inductor'),
           TRITON_CACHE_DIR=str(local / 'verification-triton'))
with (root / 'verification.log').open('w') as log:
    p = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        '--nproc_per_node=8', str(root / 'verify_fused.py')], cwd=root, env=env,
                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=600)
assert p.returncode == 0, 'Compact production kernel did not pass numerical equivalence'
verified = json.loads((root / 'production-verification/results.json').read_text())
assert verified['complete'] and len(verified['ranks']) == 8
with (root / 'reproduction.log').open('w') as log:
    p = subprocess.run([sys.executable, str(root / 'reproduce.py'),
                        '--data-root', str(local / 'data/fineweb10B'),
                        '--cache-root', str(local / 'reproduction-cache'),
                        '--output', str(root / 'seed-853'), '--seed', '853', '--execute'],
                       cwd=root, env=env, stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT)
assert p.returncode == 0, 'Portable reproduction entry failed; preserve all evidence'
