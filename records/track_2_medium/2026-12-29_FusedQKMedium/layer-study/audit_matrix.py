"""Audit a four-way attention experiment. Each row uses a single GPU and identical activations."""
from pathlib import Path
import sys, statistics as s, math, json
from collections import defaultdict
def audit(path):
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    assert len(rows)==12 and len(set(tuple(r["case"])for r in rows))==12
    assert rows[-1]["equal"] is True and rows[-1]["case"][-1]==True
    arms=('base','trial','squeeze','both')
    print('n   shift fp8 ve mudd   us saved relative to #457: R / squeeze / R+squeeze / R on squeeze')
    primary=defaultdict(list)
    maximum=defaultdict(float)
    for row in rows[:-1]:
        t,shift,fp8,ve,mudd,ev=row['case']
        assert not ev and row['prefix'] is True
        for arm in arms:
            times=row['times_ms'][arm]
            assert len(times)==15 and all(u>0 and math.isfinite(u) for u in times)
            assert row['med_ms'][arm]==s.median(times)
            for field in ('differences','repeat_or_squeeze'):
                assert set(row[field][arm])>={'w','x','out_gate','y','scalars'}
                assert all(u>=0 and math.isfinite(u)for u in row[field][arm].values())
                for feat,u in row[field][arm].items():
                    if feat=='scalars':feat='gain'
                    elif feat!='y':feat='grad'
                    maximum[field,feat]=max(maximum[field,feat],u)
            assert row['repeat_or_squeeze'][arm]['y']==0
        a,b,c,d=(row['med_ms'][arm]*1000 for arm in arms)
        gains=[a-b,a-c,a-d,c-d]
        print(t,int(shift),int(fp8),int(ve),int(mudd),*[round(v,1) for v in gains])
        if t==65536:primary[fp8,shift].append((ve,mudd,gains))
    for k,v in sorted(maximum.items()):print(*k,'max',format(v,'.4g'))
    print('Illustration at 65536 tokens, ms saved per full step: R / squeeze / R+squeeze / R on squeeze / V / V+squeeze')
    for fp8 in (True,False):
        assert all(len(primary[fp8,m])==2 for m in [True,False])
        regular={v:g for v,m,g in primary[fp8,False]}
        offset={m:g for v,m,g in primary[fp8,True]}
        a=[(6*regular[True][i]+6*regular[False][i])/1000 for i in range(4)]
        b=[(3*offset[False][i]+1*offset[True][i])/1000 for i in range(4)]
        print('FP8' if fp8 else 'BF16',*[round(u,3)for u in [x+y for x,y in zip(a,b)]+[b[0],a[1]+b[2]]])
    print('Diagnostic only. The actual end-to-end effect requires a complete training run.')
if __name__=='__main__':
    assert __debug__
    audit(Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).parent/'matrix/test.jsonl')
