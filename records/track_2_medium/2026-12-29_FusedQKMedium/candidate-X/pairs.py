"""Analysis of paired *native* logs. No downloads or external services. Standard Python only."""
from pathlib import Path
from statistics import mean, median, stdev
from math import atan, sin, cos, pi, sqrt
import re, argparse, json, csv

def tcdf(x, df):
    """Student CDF via integral of cos(theta)^(df - 1); integer degrees only."""
    assert df >= 1
    angle = atan(x / sqrt(df))
    if df % 2:
        f, norm, first = angle, pi / 2, 2
    else:
        f, norm, first = sin(angle), 1.0, 3
    for n in range(first, df, 2):
        f = (sin(angle) * cos(angle)**(n-1) + (n-1)*f) / n
        norm *= (n-1)/n
    return max(0.0,min(1.0,0.5*(1+f/norm)))

def critical(df,prob):
    lo,hi=0.,256.
    for _ in range(65):
        mid=(lo+hi)/2
        if tcdf(mid,df)<prob: lo=mid
        else: hi=mid
    return (lo+hi)/2

def describe(xs, threshold, smaller=False):
    mu=mean(xs)
    result=dict(n=len(xs),mean=mu,median=median(xs),min=min(xs),max=max(xs))
    if len(xs)<2: return result
    se=stdev(xs)/sqrt(len(xs))
    h=critical(len(xs)-1,.975)*se
    result.update(sd=stdev(xs),ci95=(mu-h,mu+h),upper99=mu+critical(len(xs)-1,.99)*se)
    if se>0: result['p_one_sided']=tcdf((mu-threshold)/se*(1 if smaller else -1),len(xs)-1)
    return result

def parse(name):
    s=name.read_text()
    parts=re.fullmatch(r'(\d+)-(base|trial)-(\d+)\.txt',name.name)
    ix,arm,seed=parts.groups()
    hits=re.findall(r'(?m)^step:(\d+)/(\d+) val_loss:([0-9.]+) train_time:(\d+)ms\b',s)
    assert len(hits)==1 and hits[0][0:2]==('1194','1194'), name.name
    assert re.search(r'\bseed='+seed+r'\b',s), 'incorrect training seed'
    assert 'Running PyTorch' in s and 'Running Triton' in s
    assert 'NVIDIA H100' in s or 'H100' in s
    val,ms=float(hits[0][2]),int(hits[0][3])
    assert 0<val<20 and 0<ms
    return int(ix),arm,int(seed),val,ms

def analyze(roots):
    rows=[]
    seen=set()
    for path in roots:
        entries=sorted(parse(f) for f in path.glob('[0-9]*-*-*.txt'))
        if not entries or len(entries)%2: raise ValueError('no complete paired log set in '+str(path))
        for j in range(0,len(entries),2):
            pair=entries[j:j+2]
            assert [v[0] for v in pair]==[j,j+1] and pair[0][2]==pair[1][2] and pair[0][2] not in seen
            by_arm={v[1]:v for v in pair}
            ctrl,cand=by_arm['base'],by_arm['trial']
            seen.add(ctrl[2])
            rows.append(dict(run=path.name,seed=ctrl[2],first=pair[0][1],base_ms=ctrl[4],trial_ms=cand[4],
                             saved_ms=ctrl[4]-cand[4],base_loss=ctrl[3],trial_loss=cand[3],delta_loss=cand[3]-ctrl[3]))
    return rows

def report(rows):
    def col(key): return [r[key] for r in rows]
    saves=col('saved_ms')
    ans={'pairs':len(rows),'wins':sum(d>0 for d in saves),'percent_saved':100*mean(saves)/mean(col('base_ms')),
         'mean_base_ms':mean(col('base_ms')),'mean_trial_ms':mean(col('trial_ms')),
         'mean_base_loss':mean(col('base_loss')),'trial_losses_over':sum(x>3.28 for x in col('trial_loss')),
         'saving_ms':describe(saves,0),'trial_loss':describe(col('trial_loss'),3.28,True),
         'delta_loss':describe(col('delta_loss'),0,True)}
    for first in ('base','trial'):
        group=[r['saved_ms'] for r in rows if r['first']==first]
        if group: ans[first+'_first_mean_saving_ms']=mean(group)
    return ans

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='*',type=Path)
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    if args.test:
        for df,expected in [(1,12.706205),(2,4.302653),(7,2.364624),(15,2.131450),(30,2.042272)]:
            assert abs(critical(df,.975)-expected)<1e-6
            assert abs(tcdf(0,df)-.5)<1e-12
        assert abs(tcdf(-2.602480,15)-.01)<1e-6
        assert abs(describe([1,2,3],0)['ci95'][0]+.48413771175)<1e-7
        print('PASS Student t, confidence limits, tail direction')
    if args.runs:
        rows=analyze(args.runs)
        if args.csv:
            with args.csv.open('x',newline='') as fp:
                w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(json.dumps(report(rows),indent=2))
