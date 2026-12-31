"""Independently inspect evidence from each native log; do not change it."""
from pathlib import Path
import argparse, json, math, re, statistics
from audit_medium import scan, read, analyze

def gpu(text):
    # Parse the environment section, not the nvidia-smi call in the code dump.
    lines=text.split('\n'+'='*100+'\n')
    assert len(lines)>=3
    env=lines[-2]
    names=re.findall(r'^\|\s+([0-7])\s+NVIDIA H100[^\n|]*\|',env,re.M)
    assert names==list('01234567'), names
    driver,=re.findall(r'Driver Version:\s+([.\d]+)',env)
    versions=[next(l for l in env.splitlines() if l.startswith('Running '+x+' ')) for x in ['Python','PyTorch','Triton']]
    assert '2.10.0+cu128' in versions[1] and '3.6.0' in versions[2]
    return (driver,*versions)

def inspect(d,source):
    d=Path(d)
    row,trace=scan(d,source)
    status=read(d/'status.txt').splitlines()
    assert 'hardware 8 NVIDIA H100' in status[0]
    a,b=sorted(d.glob('[01][01]-*-*.txt'))
    assert a.name.startswith('00-') and b.name.startswith('01-')
    assert gpu(read(a))==gpu(read(b))
    meta=gpu(read(a))
    assert meta[0] in status[0]
    row['driver']=meta[0]
    scores=[json.loads(x)for x in read(d/'scores.jsonl').splitlines()]
    for item in scores:
        name=item['arm']
        assert math.isfinite(item['wall']) and item['wall']>0.001*item['train_ms']
        row[name+'_wall_s']=item['wall']
    row['wall_saved_s']=row['base_wall_s']-row['trial_wall_s']
    def diff(k):
        b=next(v for v in trace['base']if v[0]==k)
        t=next(v for v in trace['trial']if v[0]==k)
        return b[2]-t[2]
    # Use synchronized validation endpoints only. 1000--1250 straddles a change of batch.
    row['first_1000_ms']=diff(1000)-diff(0)
    row['steady_1250_4000_ms']=diff(4000)-diff(1250)
    row['last_150_ms']=diff(4150)-diff(4000)
    row['same_init']=True
    return row,trace

def summary(rows):
    result=analyze(rows)
    for key in ('first_1000_ms','steady_1250_4000_ms','last_150_ms','base_wall_s','trial_wall_s','wall_saved_s'):
        result['mean_'+key]=statistics.mean(r[key] for r in rows)
    result['driver_groups']={k:dict(n=sum(r['driver']==k for r in rows),
        mean_saving_ms=statistics.mean(r['saved_ms']for r in rows if r['driver']==k))for k in sorted(set(r['driver']for r in rows))}
    result['leave_one_out_saving_ms']=[statistics.mean(z['saved_ms']for z in rows if z is not r) for r in rows] if len(rows)>1 else []
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).parent
    p.add_argument('--source',type=Path,default=root/'source')
    p.add_argument('--fixed',action='store_true',help='Require eight fresh pairs with seeds 891 through 898')
    p.add_argument('results',type=Path,nargs='+')
    args=p.parse_args()
    assert __debug__
    rows=[inspect(d,args.source)[0] for d in args.results]
    rows.sort(key=lambda r:r['seed'])
    if args.fixed:
        assert [r['seed'] for r in rows]==list(range(891,899))
    print(json.dumps(dict(pairs=rows,summary=summary(rows)),indent=2,sort_keys=True,allow_nan=False))
if __name__=='__main__': main()
