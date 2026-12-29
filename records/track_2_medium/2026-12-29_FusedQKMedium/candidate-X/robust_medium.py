"""Secondary diagnostics for a *complete* preselected set of eight pairs.

Effects in this file are in seconds. The sign test assumes independent,
equiprobable signs under the null, an assumption that may fail on shared hosts.
The signed-mean sensitivity calculation assumes symmetry of pair differences.
The regression on order is descriptive. Do not use these extra endpoints to
decide when to stop.
"""
import sys,itertools,math,statistics as s,json
from pathlib import Path
from check_logs import inspect,summary
from pairs import critical
def interval(mean,se,df):
    z=critical(df,.975)*se
    return [mean-z,mean+z]
def tab(rows):
    assert len(rows)==8
    block={arm:[r['saved_ms']/1000 for r in rows if r['first']==arm]for arm in ('base','trial')}
    assert len(block['base'])==len(block['trial'])==4
    arm_means=[s.mean(v)for v in block.values()]
    y=[r['saved_ms']/1000 for r in rows]
    x=[r['loss_delta'] for r in rows]
    p=summary(rows)
    gain=s.mean(y)
    assert abs(gain-p['saving_ms']['mean']/1000)<1e-12
    sse=sum(sum((v-s.mean(g))**2 for v in g)for g in block.values())
    pooled=sse/(len(rows)-2)
    halfgap=(arm_means[0]-arm_means[1])/2
    # With +/-1 coding the timing shift of running first is half the mean difference.
    order_se=math.sqrt(pooled/len(rows))
    n=sum(v!=0 for v in y)
    w=sum(v>0 for v in y)
    sign_right=sum(math.comb(n,k) for k in range(w,n+1))/2**n
    sums=[sum(v*e for v,e in zip(y,signs)) for signs in itertools.product((-1,1),repeat=len(rows))]
    sign_mean=sum(t>=sum(y)-1e-10 for t in sums)/len(sums)
    sorted_loss=sorted(r['trial_loss']for r in rows)
    seg=(('0_1000','first_1000_ms'),('1250_4000','steady_1250_4000_ms'),('4000_4150','last_150_ms'))
    parts={key:s.mean(r[col]for r in rows)/1000 for key,col in seg}
    parts['rest_including_1000_1250']=gain-sum(parts.values())
    loo_lo=min([s.mean(y[:i]+y[i+1:])for i in range(len(y))])
    loo_hi=max([s.mean(y[:i]+y[i+1:])for i in range(len(y))])
    return dict(
        seed=[r['seed']for r in rows],
        wins=w,ties=8-n,
        saving_s=gain,median_s=s.median(y),sd_s=s.stdev(y),
        paired_ci95_s=[v/1000 for v in p['saving_ms']['ci95']],
        sign_p_faster=sign_right,symmetric_p_faster=sign_mean,
        mean_saving_when_base_first_s=arm_means[0],mean_saving_when_trial_first_s=arm_means[1],
        order_adjusted_ci95_s=interval(gain,order_se,6),
        second_arm_advantage_s=halfgap,second_arm_advantage_ci95_s=interval(halfgap,order_se,6),
        leave_one_out_mean_range_s=[loo_lo,loo_hi],by_segment_s=parts,
        candidate_range_loss=[min(sorted_loss),max(sorted_loss)],
        mean_delta_loss=s.mean(x),delta_loss_ci95=p['loss_delta']['ci95'],
        stock_p_below_292=p['base_loss'].get('p_one_sided'),
        candidate_p_below_292=p['trial_loss'].get('p_one_sided'),
        candidate_upper99=p['trial_loss']['upper99'],
        trial_mean_wall_s=p['mean_trial_wall_s'],base_mean_wall_s=p['mean_base_wall_s'])
def check_summary(recorded, observed):
    """Permit last-bit differences in libm across hosts when evaluating Student tails."""
    if isinstance(recorded, dict):
        assert isinstance(observed, dict) and recorded.keys() == observed.keys()
        for k, item in recorded.items():
            check_summary(item, observed[k])
    elif isinstance(recorded, list):
        assert isinstance(observed, list) and len(recorded) == len(observed)
        for a, b in zip(recorded, observed):
            check_summary(a, b)
    elif isinstance(recorded, float):
        assert isinstance(observed, float) and math.isfinite(recorded) and math.isfinite(observed)
        assert math.isclose(recorded, observed, abs_tol=1e-14, rel_tol=5e-14), (recorded, observed)
    else:
        assert type(recorded) is type(observed) and recorded == observed

def run(root):
    ds=sorted(d for d in (root/'confirmation').iterdir() if d.is_dir() and d.name.isdigit())
    rows=[inspect(d,root/'source')[0]for d in ds]
    assert [str(r['seed']) for r in rows]==[d.name for d in ds]
    ref=json.loads((root/'analysis/summary.json').read_text())
    check_summary(ref, json.loads(json.dumps(summary(rows),allow_nan=False)))
    return tab(rows)
if __name__=='__main__':
    assert __debug__
    root=Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).resolve().parent
    print(json.dumps(run(root),indent=2,sort_keys=True,allow_nan=False))
