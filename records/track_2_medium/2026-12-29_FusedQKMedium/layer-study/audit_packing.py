"""Check the backward layout ablation without a GPU or third-party modules."""
from pathlib import Path
import json,statistics as s,math,random,sys
from itertools import product


def review(path):
    rows=[json.loads(l)for l in path.read_text().splitlines()]
    planned=list(product([16384,32768,49152,65536],(False,True),(1024,3072)))
    assert [(r['tokens'],r['shift'],r['stride'])for r in rows]==planned
    names=['fused','split','dense']
    rng=random.Random(817)
    print('tokens shift input stride | fused / split / dense, median us | split minus fused / dense minus fused, paired medians us | faster counts')
    for r in rows:
        t=r['timing_us']
        assert r['finite'] and r['dv_exact']
        assert set(t)==set(r['median_us'])==set(names)
        for key in names:
            assert len(t[key])==24 and all(v>0 and math.isfinite(v)for v in t[key])
            assert r['median_us'][key]==s.median(t[key])
        order=[]
        for j in range(9):
            p=rng.sample(names,3)
            if j:order.extend(p[i:]+p[:i]for i in range(3))
        assert r['order']==order
        assert all(sum(k[i]==arm for k in order)==8 for arm in names for i in range(3))
        for wd in ('before','after'):
            for key in names[1:]:
                q=r[wd][key]
                assert (0<=q['rel']<.001) and (not q['equal'] or q['rel']==0.)
        samples=[[a-b for a,b in zip(t[key],t['fused'])]for key in names[1:]]
        print(r['tokens'],r['shift'],r['stride'],*(round(s.median(t[k]),3) for k in names),
              *(round(s.median(v),3)for v in samples),*(sum(vv>0 for vv in v)for v in samples))
    worst=max(v['rel']for r in rows for wd in ('before','after')for v in r[wd].values())
    print('Max dQK relative L2',worst)
    return rows


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    review(Path(sys.argv[1])if sys.argv[1:]else Path(__file__).parent/'packing/test.jsonl')
