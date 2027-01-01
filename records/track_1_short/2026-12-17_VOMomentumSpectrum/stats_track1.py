"""Recompute single-sided Student's t statistics with Python's standard library."""
from math import atan, cos, pi, sin, sqrt
from statistics import mean, stdev

def t_cdf(t, df):
    def primitive(angle):
        exponent = df - 1
        result = sin(angle) if exponent % 2 else angle
        for k in range(3 if exponent % 2 else 2, exponent + 1, 2):
            result = (sin(angle) * cos(angle)**(k - 1) + (k - 1) * result) / k
        return result
    return .5 + .5 * primitive(atan(t / sqrt(df))) / primitive(pi / 2)

def describe(samples, bound=None):
    n = len(samples)
    avg, sd = mean(samples), stdev(samples)
    row = dict(n=n, mean=avg, sd=sd, min=min(samples), max=max(samples))
    if bound is not None:
        row['n_at_or_below'] = sum(s <= bound for s in samples)
        if sd:
            row['t'] = (avg - bound) * sqrt(n) / sd
            row['p'] = t_cdf(row['t'], n-1)
        else:
            row['t'] = None
            row['p'] = 0. if avg < bound else 1.
    return row

def analyze_pairs(runs):
    by_arm = {arm:{r['seed']:r for r in runs if r['arm']==arm} for arm in ('candidate','pr416')}
    assert list(sorted(by_arm['candidate']))==list(sorted(by_arm['pr416']))==list(range(500, 516))
    assert len(runs)==32
    pairs = [by_arm['pr416'][s]['ms']/1000 - by_arm['candidate'][s]['ms']/1000 for s in sorted(by_arm['candidate'])]
    summaries={arm:dict(nll=describe([r['nll'] for r in group.values()],3.28),
                        seconds=describe([r['ms']/1000 for r in group.values()]))
               for arm,group in by_arm.items()}
    # t(.975, df=15), with all 16 pairs present.
    speed=describe(pairs)
    margin=2.131449545559323*speed['sd']/sqrt(16)
    speed['ci95']=[speed['mean']-margin,speed['mean']+margin]
    speed['pct']=100*speed['mean']/summaries['pr416']['seconds']['mean']
    return dict(arms=summaries,speedup_seconds=speed,
                quality_pass=summaries['candidate']['nll']['mean']<3.28 and summaries['candidate']['nll']['p']<.01)
