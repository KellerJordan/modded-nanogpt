"""Compute exploratory timing of two implementation strategies on one GPU."""
from pathlib import Path
import json, math, statistics as s, random,sys
def review(path):
    rows=[json.loads(l)for l in path.read_text().splitlines()]
    assert [r['n']for r in rows]==[16384,32768,49152,65536]
    rng=random.Random(4391)
    output=[]
    print('tokens, read us, producer us, paired saving us, paired 25/75 pct, wins, first/second')
    for r in rows:
        assert r['equal'] is True
        x=r['timing_us']['read'];y=r['timing_us']['produce']
        planned=[]
        for i in range(14):
            order=['read','produce']
            if rng.random()<.5:order.reverse()
            if i>=2:planned+=order
        assert planned==r['first'] and len(x)==len(y)==24
        assert all(math.isfinite(j)and j>0 for j in x+y)
        assert all(s.median(seq)==r['median_us'][k]for k,seq in r['timing_us'].items())
        d=[a-b for a,b in zip(x,y)]
        q1,mid,q3=s.quantiles(d,n=4,method='inclusive')
        f=[s.median(v for v,k in zip(d,planned)if k==b)for b in ('produce','read')]
        print(r['n'],*(round(v,4)for v in [s.median(x),s.median(y),mid,q1,q3,sum(v>0 for v in d),*f]))
        output.append((r['n'],s.median(x),s.median(y),mid,q1,q3,sum(v>0 for v in d),*f))
    estimate=sum(k*v[3]for k,v in zip((344,344,344,3118),output,strict=True))*4/1e6
    print('Rough additive estimate over the 4 shifted layers only, seconds',round(estimate,5))
    return output
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    review(Path(sys.argv[1])if sys.argv[1:]else Path(__file__).resolve().parent/'placement/test.jsonl')
