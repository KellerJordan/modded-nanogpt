"""Audit the early projection gate separately. Retain, do not refit, the original forecast."""
import ast, itertools, json, math
from collections import Counter
from pathlib import Path

def regimes():
    d=Path(__file__).resolve().parent
    src=(d/'source/base/train_gpt_medium.py').read_text()
    assert 'self.training and attn_args.qkv_fp8 and T >= 49152' in src
    assert 'qkv_fp8=(ws_long <= 13)' in src
    m=ast.parse(src)
    hp,=[k for k in m.body if isinstance(k,ast.ClassDef) and k.name=='Hyperparameters']
    attrs={n.target.id:n.value for n in hp.body if isinstance(n,ast.AnnAssign)}
    ws=ast.literal_eval(attrs['ws_schedule'])
    bs=ast.literal_eval(attrs['train_bs_schedule'])
    assert ws==(3,3,3,3,7,7,7,11,11,13,19,27)
    assert bs==(131072,262144,393216)+(524288,)*9
    assert ast.literal_eval(attrs['num_scheduled_iterations'])==4125
    assert ast.literal_eval(attrs['num_extension_iterations'])==25
    regimes=[]
    for i in range(4150):
        k=int(i/4125*12)
        long=ws[k] if i<4125 else 27
        size=bs[k]//8 if i<4125 else 65536
        actual=long<=13 and size>=49152
        regimes.append((size,long<=13,actual))
    assert Counter(x[2]for x in regimes)=={True:2750,False:1400}
    assert [i for i,x in enumerate(regimes)if x[1]!=x[2]]==list(range(688))
    return regimes

def main():
    d=Path(__file__).resolve().parent
    raw=[json.loads(l) for l in (d/'matrix/test.jsonl').read_text().splitlines()]
    assert len(raw)==12
    estimates={}
    for f in (False,True):
        rows=[r for r in raw if r['case'][0]==65536 and r['case'][2]==f and not r['case'][5]]
        assert len(rows)==4
        masses=Counter()
        for r in rows:
            _,shift,_,ve,mudd,_=r['case']
            k=(1 if mudd else 3)if shift else 6
            b,t,s,c=[r['med_ms'][a]for a in ('base','trial','squeeze','both')]
            for arm,gain in zip(('R','V','S','X','X_vs_S'),(b-t,b-t if shift else 0,b-s,b-c,s-c)):
                masses[arm]+=k*gain/1000
        estimates[f]=masses
    steps=regimes()
    def gains(i,j,use_gate,arm):
        return math.fsum(n/65536*estimates[f if use_gate else approx][arm]for n,approx,f in steps[i:j])
    print('Schedule flag true 3438, actual QKV FP8 2750, actual BF16 1400. Indices are zero-based.')
    for i,j in ((0,688),(0,1000),(1250,4000),(0,4150)):
        for arm in ('X','X_vs_S'):
            a=gains(i,j,False,arm)
            b=gains(i,j,True,arm)
            print(i,j,arm,'original %.6f, gated %.6f, change %+.6f'%(a,b,b-a))
            if i>=688:assert a==b
            if i==0 and j==4150:assert round(a,3)=={'X':16.830,'X_vs_S':17.842}[arm]
if __name__=='__main__':
    assert __debug__
    main()
