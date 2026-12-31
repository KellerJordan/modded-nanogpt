"""Run the frozen fixed sample through the same portable pair entry.

This program never creates resources or publishes a PR. Default is a dry run.
Every success and failure remains in a fresh per-seed directory.
Shanghai Innovation Institute (SII, 上海创智学院).
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time

parser=argparse.ArgumentParser()
parser.add_argument('--data-root',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--cache-root',type=Path,required=True)
parser.add_argument('--execute',action='store_true')
args=parser.parse_args()
root=Path(__file__).resolve().parent
plan=json.loads((root/'plan.json').read_text())
assert plan['seeds'] in [list(range(861,865)),list(range(861,869))]
state=dict(seeds=plan['seeds'],order=plan['order_by_seed'],world_size=8,
           source_manifest=json.loads((root/'source/manifest.json').read_text()),
           plan_sha256=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest(),
           runs={},complete=False,record_claim=False)
if not args.execute:
    print(json.dumps(state,indent=2))
    raise SystemExit(0)
assert not args.output.exists(),'Preserve previous attempts; use a fresh output'
args.output.mkdir(parents=True)


def save():
    path=args.output/'confirmation-results.json'
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state,indent=2)+'\n')
    temporary.replace(path)


save()
for seed in plan['seeds']:
    output=args.output/f'seed-{seed}'
    run=state['runs'][str(seed)]=dict(started_epoch=time.time())
    save()
    print(json.dumps(dict(phase='seed_started',seed=seed,order=plan['order_by_seed'][str(seed)])),flush=True)
    with (args.output/f'seed-{seed}.console.log').open('w') as console:
        p=subprocess.run([sys.executable,str(root/'reproduce.py'),
                          '--data-root',str(args.data_root),'--output',str(output),
                          '--cache-root',str(args.cache_root),'--seed',str(seed),'--execute'],
                         cwd=root,stdin=subprocess.DEVNULL,stdout=console,stderr=subprocess.STDOUT)
    run.update(exit_code=p.returncode,finished_epoch=time.time())
    pair_path=output/'pair-results.json'
    if pair_path.is_file():
        run['pair']=json.loads(pair_path.read_text())
    save()
    assert p.returncode==0 and run.get('pair',{}).get('complete'), 'Keep failed attempt; no automatic retry'
    assert run['pair']['order']==plan['order_by_seed'][str(seed)]
    print(json.dumps(dict(phase='seed_complete',seed=seed,runs=run['pair']['runs'])),flush=True)
    # Finite above-target individual losses remain included in the fixed sample.
state['complete']=True
save()
print(json.dumps(state,indent=2))
