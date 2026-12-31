"""A deliberately simple additive model evaluated against full training.
Makes a prospective prediction for X before seeing the first eight-GPU X result.
All estimates are seconds per job. No multiplication by GPU count.
"""
from pathlib import Path
import ast, math, itertools, statistics, csv, json, argparse
from collections import Counter
from check_scope import main as scope
def project():
    d=Path(__file__).resolve().parent
    raw=[json.loads(l) for l in (d/'matrix/test.jsonl').read_text().splitlines()]
    scope(d/'source')
    source=(d/'source/base/train_gpt_medium.py').read_text()
    tree=ast.parse(source)
    hp,=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='Hyperparameters']
    windows,=[ast.literal_eval(n.value)for n in hp.body if isinstance(n,ast.AnnAssign) and n.target.id=='ws_schedule']
    assert windows==(3,3,3,3,7,7,7,11,11,13,19,27)
    assert 'qkv_fp8=(ws_long <= 13)' in source
    lengths=[(1+min(i*12//4125,3))*16384 for i in range(4150)]
    assert list(Counter(lengths).values())==[344,344,344,3118]
    def fp(i):return (windows[i*12//4125]if i<4125 else 27)<=13
    assert sum(map(fp,range(4150)))==3438
    def decompose(use_fp8):
        stats=Counter()
        rows=[r for r in raw if r['case'][0]==65536 and r['case'][2]==use_fp8 and not r['case'][-1]]
        assert len(rows)==4
        weights=0
        for row in rows:
            t,shift,_,ve,mudd,eval_=row['case']
            assert shift==False and not mudd or shift and ve
            # Original graph has one MUDD layer and ten VE layers, four shifted.
            k=(1 if mudd else 3)if shift else 6
            weights+=k
            a,b,c,d=(row['med_ms'][arm]for arm in ('base','trial','squeeze','both'))
            for name,v in zip(['R','V','S','X','X_on_S'],[a-b,(a-b if shift else 0),a-c,a-d,c-d]):
                stats[name]+=k*v/1000
        assert weights==16
        return stats
    factors={f:decompose(f)for f in [True,False]}
    def segment(a,b):
        return {key:sum(factors[fp(i)][key]*lengths[i]/65536 for i in range(a,b))for key in factors[True]}
    results={}
    for a,b in [(0,1000),(1000,1250),(1250,4000),(4000,4150),(0,4150)]:
        seg=segment(a,b)
        print(a,b,*[f'{key} {v:.3f}' for key,v in seg.items()])
        results[a,b]=seg
    return results
def check(rows):
    # Include whole confirmation only, and any pilot or kernel ablation separately.
    with rows.open() as f:rt=list(csv.DictReader(f))
    assert set(int(r['seed']) for r in rt)==set(range(901,909)) and len(rt)==8
    a=project()
    for k,field in [((0,1000),'first_1000_ms'),((1250,4000),'steady_1250_4000_ms'),((4000,4150),'last_150_ms'),((0,4150),'saved_ms')]:
        observed=statistics.mean(float(r[field])for r in rt)/1000
        predicted=a[k]['X']
        print(k,'X observed',round(observed,4),'residual',round(observed-predicted,4))
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm-X',type=Path)
    a=p.parse_args()
    if a.confirm_X:check(a.confirm_X)
    else:project()
