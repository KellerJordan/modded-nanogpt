"""Check data coverage, source identity, and probability tests included with the record."""
from pathlib import Path
import json,sys,hashlib,collections,ast
root=Path(__file__).resolve().parent
def read(name):return json.loads((root/name).read_text())
def lines(name):return [json.loads(v) for v in (root/name).read_text().splitlines() if v.strip()]
def main():
    assert __debug__
    log=lines('replay.jsonl')
    control=lines('baseline.jsonl')
    assert log[0]['candidate']==read('trees.json')['cand']
    assert log[0]['base']==read('trees.json')['base']
    assert log[0]['steps']==1495 and log[0]['ranks']==8 and log[-1]['passed'] and log[-2]['matched_targets']
    ordered=lambda rows:{v['rank']:v for v in rows if 'rank' in v}
    a=ordered(control);b=ordered(log);first=ordered(read('train-replay.json')['rows'])
    assert set(a)==set(b)==set(first)==set(range(8))
    for r in range(8):
        assert a[r]['train_sha256']==b[r]['train_sha256']==first[r]['train_sha256']
        assert a[r]['val_sha256']==b[r]['val_sha256']
        s=b[r]['stats']
        assert s['train_targets']==51249152 and s['val_targets']==1310720
        assert s['sampled_steps']==1475 and s['candidate_slabs']==1696
    assert min(r['stats']['negative_floor_0'] for r in b.values())==955
    assert min(r['stats']['negative_floor_1'] for r in b.values())==2257
    assert min(r['stats']['min_tail'] for r in b.values())==5536
    assert sum(r['stats']['train_targets'] for r in b.values())==409993216
    assert sum(r['stats']['val_targets'] for r in b.values())==10485760
    assert lines('layer.log')==[dict(checked=14336,compiled=True,cpu=True,normalized=True,passed=True)]
    import argparse
    arg=argparse.ArgumentParser()
    arg.add_argument('--repo',type=Path,default=root.parent/'cand' if (root.parent/'cand').is_dir() else root.parents[3])
    model=(arg.parse_args().repo/'track_1_short/perf/kernels/cplm.py').read_text()
    kernel=(root/'layer_under_test.py').read_text()
    assert model.count(kernel[kernel.index('@triton.jit'):].rstrip())==1
    if (root/'rescore.csv').exists():
        import csv,statistics
        rows=list(csv.DictReader((root/'rescore.csv').read_text().splitlines()))
        assert [int(v['seed']) for v in rows]==[1112,1113,1114,1115]
        assert all(int(v['targets'])==10485760 and abs(float(v['off'])-float(v['on'])-float(v['gain']))<2e-6 for v in rows)
        print('Same-weight mean NLL reduction',statistics.mean(float(v['gain']) for v in rows))
    print('All rank hashes, candidate capacity checks and continuation kernel evidence agree.')
if __name__=='__main__':main()
