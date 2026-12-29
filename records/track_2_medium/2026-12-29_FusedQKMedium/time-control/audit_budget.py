"""Approximate equal-budget diagnostic. This module is independent of confirmation."""
from pathlib import Path
import hashlib, math, re, json, csv, sys, argparse

def shortened(base):
    line='num_scheduled_iterations: int = 4125'
    assert base.count(line)==1
    return base.replace(line,'num_scheduled_iterations: int = 4040')

def train_targets(scheduled):
    sizes=(131072,262144,393216)+(524288,)*9
    n=sum(sizes[int(i/scheduled*12)]for i in range(scheduled))+25*sizes[-1]
    assert n=={4040:1866334208,4125:1905262592}[scheduled]
    return n
def read(f):return f.read_text(encoding='utf8')
def check_input(source):
    a=source/'base'
    b=source/'trial'
    p=read(a/'train_gpt_medium.py')
    x=read(b/'train_gpt_medium.py')
    assert p==shortened(p.replace('num_scheduled_iterations: int = 4040','num_scheduled_iterations: int = 4125'))
    assert p!=x and 'num_scheduled_iterations: int = 4125' in x
    assert p[p.index('def _load_data_shard('):].replace('num_scheduled_iterations: int = 4040','num_scheduled_iterations: int = 4125')==x[x.index('def _load_data_shard('):]
    for f in ('selective_fp8_mlp.py','shape_aware_fp8_mlp.py','LICENSE','triton_kernels.py'):assert (a/f).read_bytes()==(b/f).read_bytes()
    for f in (p,x):
        for t in ('num_extension_iterations: int = 25','val_tokens: int = 10485760','warmup_reset_verified','T2_SEED'):assert t in f
    assert 'HeadTransform.apply' in x and 'HeadTransform.apply' not in p
    assert not (a/'shifted_rope.py').exists() and (b/'shifted_rope.py').is_file()
def check_arm(text,source,seed,arm):
    assert arm in ['base','trial'] and 0<=seed<2**32
    n=4065 if arm=='base' else 4150
    tokens=train_targets(n-25)
    expected=read(source/'train_gpt_medium.py')
    assert f'num_scheduled_iterations: int = {n-25}' in expected
    for name in ('shifted_rope.py','selective_fp8_mlp.py','shape_aware_fp8_mlp.py'):
        f=source/name
        if f.exists():expected+='\n# === '+name+' ===\n'+read(f)
    mark='\n'+'='*100+'\n'
    assert text.startswith(expected+mark)
    hardware,body=text[len(expected+mark):].split(mark)
    assert 'PyTorch 2.10.0+cu128' in hardware and 'Triton version 3.6.0' in hardware
    ids=re.findall(r'(?m)^\|\s+([0-7])\s+NVIDIA H100 80GB HBM3.*?\|\s+([0-9A-Fa-f:.]+) ',hardware)
    assert [i for i,v in ids]==list('01234567')and len(set(v for i,v in ids))==8
    version,=re.findall(r'Driver Version:\s+([.\d]+)',hardware)
    assert [f"run_seed={seed} arm={arm} sha256_kernels="+hashlib.sha256((source/'triton_kernels.py').read_bytes()).hexdigest()]==re.findall(r'^run_seed=.*$',body,re.M)
    reset='warmup_reset_verified model_tensors=17 optimizer_tensors=36 yarn=True sparse_mask=True'
    assert body.count(reset)==1 and body.index('Resetting Model')<body.index(reset)<body.index(f'step:0/{n} val_loss:')
    transitions=[math.ceil(k*(n-25)/12) for k in (0,1,2,3,4,7,9,10,11)]
    warm=sorted(set(i+j for i in transitions for j in (-1,0,1) if i+j>=0))
    assert re.findall('(?m)^Sampling steps (.*) for warmup$',body)==[str(warm)]
    rec=re.findall(r'(?m)^step:(\d+)/(\d+) (?:val_loss:([.\d]+) )?train_time:(\d+)ms step_avg:([.\d]+)ms$',body)
    assert [(int(i),int(m),bool(v))for i,m,v,t,g in rec]==[(i,n,v)for i in range(n+1)for v in (False,True)if (v and(i%250==0 or i==n))or(not v and i>0)]
    assert len(rec)==len(re.findall(r'(?m)^step:',body))
    vals=[]
    prev=0
    for i,m,v,t,g in rec:
        i,t=int(i),int(t)
        assert t>=prev and abs(float(g)-t/max(i,1))<.005001+.500001/max(i,1)
        prev=t
        if v:
            assert 0<float(v)<25
            vals.append((i,float(v),t))
    assert len(vals)==18 and all(x[2]<y[2]for x,y in zip(vals,vals[1:]))
    peaks=re.findall(r'(?m)^formal_peak_bytes allocated=(\d+) reserved=\d+ world_size=8$',body)
    assert len(peaks)==1
    return (vals,int(peaks[0]),tokens,ids,version)
def inspect(d,source):
    check_input(source)
    rows=[json.loads(s)for s in read(d/'scores.jsonl').splitlines()]
    assert len(rows)==2
    seed=rows[0]['seed']
    assert seed in (921,922)
    status=read(d/'status.txt').splitlines()
    assert len(status)==4 and status[-1].endswith(' done')and status[0].startswith('0 hardware 8 NVIDIA H100')
    order=['trial','base']if seed%2 else ['base','trial']
    assert abs(int(status[-1].split()[0])-sum(r['wall']for r in rows))<10
    cards=[];byarm={}
    for i,r in enumerate(rows):
        a=order[i]
        assert r['order']==i and r['arm']==a and r['seed']==seed
        tag=f'{i:02d}-{a}-{seed}'
        assert status[i+1].endswith(' begin '+tag)
        v,peak,tokens,ids,driver=check_arm(read(d/(tag+'.txt')),source/a,seed,a)
        assert driver in status[0] and r['train_ms']/1000<r['wall']<7200
        cards.append(ids)
        assert (r['steps'],r['loss'],r['train_ms'])==v[-1] and r['initial']==v[0][1]
        assert r['peak']==peak>0 and r['tokens']==tokens
        byarm[a]=r
    assert cards[0]==cards[1]
    b,t=byarm['base'],byarm['trial']
    assert b['initial']==t['initial']
    return dict(seed=seed,first=order[0],short_ms=b['train_ms'],full_ms=t['train_ms'],short_loss=b['loss'],full_loss=t['loss'],saved_ms=b['train_ms']-t['train_ms'],loss_delta=t['loss']-b['loss'])

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'source')
    a=p.parse_args()
    for d in a.folders:print(json.dumps(inspect(d,a.source)))
