"""Platform-only offline environment setup, then the unmodified public entry."""
from pathlib import Path
import json
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
local = Path('/tmp/ngpt-final-compat-1224')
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
hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip().splitlines()
assert len(hardware) == 8
if all(int(v.split('.')[0]) == 570 for v in hardware):
    import hashlib
    compat = json.loads((root / 'compat-package.json').read_text())
    assert hashlib.sha256((root / compat['filename']).read_bytes()).hexdigest() == compat['sha256']
    subprocess.run(['dpkg-deb', '-x', str(root / compat['filename']), str(local / 'compat')], check=True, timeout=60)
    libdir = local / 'compat/usr/local/cuda-13.0/compat'
    assert (libdir / 'libcuda.so.1').is_file()
    env['LD_LIBRARY_PATH'] = str(libdir) + os.pathsep + env['LD_LIBRARY_PATH']
else:
    assert all(int(v.split('.')[0]) >= 580 for v in hardware)
driver_check = 'import ctypes,json,torch; d=ctypes.CDLL("libcuda.so.1"); assert d.cuInit(0)==0; v=ctypes.c_int(); assert d.cuDriverGetVersion(ctypes.byref(v))==0; assert v.value>=13000 and torch.cuda.device_count()==8; print(json.dumps(dict(effective_cuda_driver=v.value,gpu_count=torch.cuda.device_count(),torch=torch.__version__,training=False)))'
r = subprocess.run([sys.executable, '-c', driver_check], env=env, capture_output=True, text=True, check=True, timeout=30)
proof = json.loads(r.stdout)
proof.update(kernel_driver_versions=hardware,forward_compatibility_used=all(v.startswith('570.') for v in hardware),
             reference='https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html')
(root / 'runtime-compatibility.json').write_text(json.dumps(proof,indent=2)+'\n')
with (root / 'verification.log').open('w') as log:
    p = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        '--nproc_per_node=8', str(root / 'verify_fused.py')], cwd=root, env=env,
                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=600)
assert p.returncode == 0, 'Compact production kernel did not pass numerical equivalence'
verified = json.loads((root / 'production-verification/results.json').read_text())
assert verified['complete'] and len(verified['ranks']) == 8
with (root / 'reproduction.log').open('w') as log:
    p = subprocess.run([sys.executable, str(root / 'run_confirmation.py'),
                        '--data-root', str(local / 'data/fineweb10B'),
                        '--cache-root', str(local / 'reproduction-cache'),
                        '--output', str(root / 'confirmation'), '--execute'],
                       cwd=root, env=env, stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT)
assert p.returncode == 0, 'Portable reproduction entry failed; preserve all evidence'
