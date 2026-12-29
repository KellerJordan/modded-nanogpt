"""Check a microbenchmark and project its costs across the frozen Medium schedule."""
from pathlib import Path
import json, argparse, statistics, math

def check(path):
    measurements={}
    counts={16384:344,32768:344,49152:344,65536:3118}
    rows=path.read_text().splitlines()
    assert len(rows)==8
    for l in rows:
        r=json.loads(l)
        assert type(r['shift']) is bool and r['n'] in counts
        key=(r['n'],r['shift'])
        assert key not in measurements
        for name in ['base','trial']:
            seq=r['timings'][name]
            assert len(seq)==20 and all(math.isfinite(x) and x>0 for x in seq)
            assert abs(statistics.median(seq)-r['med'][name])<=.005001
        assert len(r['rel'])==4 and r['rel'][2]==0 and 0<=min(r['rel']) and max(r['rel'])<.003
        measurements[key]=r
    estimates=[]
    print('tokens / offset / baseline us / fused us / percent time saved / rel-L2 dQKV')
    for n,k in counts.items():
        total=0
        for off in (False,True):
            r=measurements[n,off]
            b,t=r['med']['base'],r['med']['trial']
            total+=(4 if off else 12)*(b-t)
            print(n,off,b,t,round(100*(b-t)/b,2),format(r['rel'][3],'.4g'))
        estimates.append((n,k,total/1000,k*total/1e6))
    print('maximum relative L2 (Q, K, V, dQKV)',[max(r['rel'][i] for r in measurements.values()) for i in range(4)])
    print('per-rank tokens, steps, isolated delta ms/step, projected seconds')
    for n,k,ms,s in estimates:print(n,k,round(ms,4),round(s,4))
    print('Isolated additive projection, NOT full training:',round(sum(r[3]for r in estimates),4),'s')
    return measurements,estimates

if __name__=='__main__':
    assert __debug__
    args=argparse.ArgumentParser()
    args.add_argument('micro',type=Path,nargs='?',default=Path(__file__).parent/'micro/test.jsonl')
    check(args.parse_args().micro)
