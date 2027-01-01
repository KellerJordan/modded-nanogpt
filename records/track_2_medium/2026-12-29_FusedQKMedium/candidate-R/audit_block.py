"""Recompute the summaries of the synthetic whole-block attention diagnostic."""
from pathlib import Path
import math, json, statistics as st, argparse
def audit(path):
    cases=[(16384,0,0,0,0,0),(16384,1,0,1,0,0),(49152,1,1,1,1,0),(65536,0,1,0,0,0),
           (65536,1,0,1,1,0),(65536,0,0,1,0,0),(16384,1,1,1,1,1)]
    measurements=[json.loads(x) for x in path.read_text().splitlines()]
    assert len(measurements)==len(cases)
    print("tokens / shift / FP8 / VE / precomputed / base ms / trial ms / percent saved")
    for case,m in zip(cases,measurements):
        assert tuple(m['case'])==case
        if case[-1]:
            assert m['equal'] is True
            print("unchanged evaluation passed")
            continue
        assert m["prefix"] is True
        errors=m['differences']
        required={'y','x','w','out_gate','scalars'}
        if case[3]:required.add('value')
        if case[4]:required.update(('mudd','pre_gate'))
        elif case[3]:required.add('value_gate')
        assert set(errors)==required
        assert all(math.isfinite(x) and x>=0 for x in errors.values())
        assert errors['y']<.018 and max(x for k,x in errors.items() if k!='scalars')<.045
        for arm in ('base','trial'):
            times=m["times_ms"][arm]
            assert len(times)==15 and all(x>0 and math.isfinite(x) for x in times)
            assert st.median(times)==m["med_ms"][arm]
        a,b=(m["med_ms"][arm] for arm in ('base','trial'))
        print(*case[:-1],a,b,round(100*(1-b/a),3))
    errors=[m["differences"]for m in measurements[:-1]]
    print("max relative L2 by quantity")
    print({k:round(max(d.get(k,0)for d in errors),8)for k in sorted(set().union(*errors))})
    return measurements
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",nargs="?",type=Path,default=Path(__file__).parent/'block/test.jsonl')
    audit(p.parse_args().evidence)
