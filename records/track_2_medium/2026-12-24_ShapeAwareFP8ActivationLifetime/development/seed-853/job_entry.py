"""Fresh, fixed eight-H100 pair for the shape-aware FP8 candidate."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
assert str(root) == '/inspire/hdd/global_user/260108090044/nanogpt-combined-v2-20261224'
state_path = root / 'job-state.json'
assert not state_path.exists(), 'Keep earlier attempts; never restart implicitly'
state = dict(phase='preflight', started_epoch=time.time(), complete=False,
             seed=853, order=['control', 'fusion', 'skip4', 'skip6'], world_size=8,
             official_record_claim=False, maximum_runtime_seconds=9000)


def save():
    state_path.write_text(json.dumps(state, indent=2) + '\n')


def phase(name):
    state['phase'] = name
    save()
    print(json.dumps(dict(phase=name, epoch=time.time())), flush=True)


save()
try:
    manifest = json.loads((root / 'package-manifest.json').read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    with (root / 'schedule-check.log').open('w') as log:
        check = subprocess.run([sys.executable, str(root / 'verify_schedule.py'), '--check'],
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               timeout=30)
    assert check.returncode == 0, 'Actual schedule or parent data pipeline differs from frozen protocol'
    visible = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=15)
    names = visible.stdout.strip().splitlines()
    assert visible.returncode == 0 and len(names) == 8 and all('H100' in n for n in names)
    busy = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                          capture_output=True, text=True, timeout=15)
    assert busy.returncode == 0 and not busy.stdout.strip(), 'Other GPU work found'
    assert shutil.disk_usage('/tmp').free > 15_000_000_000
    state['gpu_names'] = names
    phase('staging_public_raw_assets')
    p = subprocess.run([sys.executable, str(root / 'consume_assets.py')],
                       stdin=subprocess.DEVNULL, timeout=900)
    assert p.returncode == 0, 'Asset staging failed'
    assets = json.loads((root / 'assets/asset-state.json').read_text())
    assert assets['complete'] and len(assets['copied_data']) == 41
    phase('compact_production_and_portable_reproduction')
    fused=json.loads((root/'fused-screen.json').read_text())
    assert fused['complete'] and all(r['complete'] for r in fused['ranks'])
    p = subprocess.run([sys.executable, str(root / 'run_offline.py')],
                       stdin=subprocess.DEVNULL, timeout=7900)
    assert p.returncode == 0, 'Preserved failed pair; no automatic retry'
    result = json.loads((root / 'seed-853/pair-results.json').read_text())
    assert result['complete']
    state.update(complete=True, pair=result)
    phase('complete')
except BaseException as error:
    state.update(phase='failed', error_class=type(error).__name__, error=str(error))
    save()
    raise
finally:
    state['finished_epoch'] = time.time()
    save()
