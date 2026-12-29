"""Supplemental consistency checks for matched #457 sessions, independent of timings."""
from pathlib import Path
import json,re,ast,math,argparse
from check_logs import inspect,read

def parts(text):
    env,body=text.split('\n'+'='*100+'\n')[-2:]
    gpu=re.findall(r'(?m)^\|\s+([0-7])\s+NVIDIA H100 80GB HBM3.*?\|\s+([0-9A-Fa-f:.]+) ',env)
    assert len(gpu)==len(set(b for a,b in gpu))==8
    assert [a for a,b in gpu]==list('01234567')
    assert 'warmup_reset_verified model_tensors=17 optimizer_tensors=36 yarn=True sparse_mask=True' in body.splitlines()
    assert body.count('Resetting Model')==body.count('warmup_reset_verified')==1
    sampling,=re.findall(r'(?m)^Sampling steps (\[[0-9, ]+\]) for warmup$',body)
    warm=ast.literal_eval(sampling)
    assert warm==[0,1,343,344,345,687,688,689,1031,1032,1033,1374,1375,1376,2406,2407,2408,3093,3094,3095,3437,3438,3439,3781,3782,3783]
    observed=re.findall(r'(?m)^step:(\d+)/4150 (val_loss:[.0-9]+ )?train_time:(\d+)ms step_avg:([0-9.]+)ms$',body)
    plan=[(i,v)for i in range(4151)for v in (False,True) if (v and (i%250==0 or i==4150)) or (not v and i>0)]
    assert [(int(i),bool(v))for i,v,t,a in observed]==plan
    elapsed=[int(t) for _,_,t,_ in observed]
    assert all(y>=x for x,y in zip(elapsed,elapsed[1:]))
    for (i,v,t,avg) in observed:
        # Native clock formats total ms with no decimals and averages with two.
        assert abs(float(avg)-int(t)/max(int(i),1))<.005001+.500001/max(int(i),1)
    assert body.index('Sampling steps')<body.index('Resetting Model')<body.index('warmup_reset_verified')<body.index('step:0/4150')
    assert re.fullmatch(r'formal_peak_bytes allocated=\d+ reserved=\d+ world_size=8',body.strip().splitlines()[-1])
    return gpu,warm

def session(path,src):
    row,_=inspect(path,src)
    scores=[json.loads(x)for x in read(path/'scores.jsonl').splitlines()]
    b,c=sorted(path.glob('[01][01]-*-*.txt'))
    assert parts(read(b))==parts(read(c))
    status=read(path/'status.txt').splitlines()
    assert status[0].startswith('0 hardware 8 NVIDIA H100 80GB HBM3')
    assert len(status) in (4,6)
    int_times=[int(x.split()[0])for x in status]
    assert int_times==sorted(int_times)
    expected=['%02d-%s-%d'%(r['order'],r['arm'],r['seed'])for r in scores]
    assert re.findall(r'(?m)^\d+ begin (\S+)$','\n'.join(status))==expected
    assert expected==[b.stem,c.stem]
    assert abs(int_times[-1]-sum(r['wall']for r in scores))<10
    if len(status)==6:
        assert [json.loads(x.split(' score ',1)[1])for x in status if ' score ' in x]==scores
    print('PASS session',row['seed'],row['first'],'identical device ordering, reset checks, 4168 timed rows per arm, status and timing')
    return row
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'source')
    p.add_argument('results',type=Path,nargs='+')
    a=p.parse_args()
    for f in a.results:session(f,a.source)
