"""Validate full Medium runs from logs. Python >=3.10. Do not fit on partial pairs."""
import sys, json, re, math, hashlib, csv, argparse
from pathlib import Path
from statistics import mean
from pairs import describe
def read(f):
    return f.read_text(encoding="utf-8")
def num_train():
    batches = [131072,262144,393216]+[524288]*9
    return sum(batches[12*i//4125] for i in range(4125))+25*524288
def parse(text,source,seed,arm):
    if not __debug__: raise RuntimeError('Run the audit with Python assertions enabled')
    expected=read(source/'train_gpt_medium.py')
    for name in ("shifted_rope.py","selective_fp8_mlp.py","shape_aware_fp8_mlp.py"):
        f=source/name
        if f.exists():expected+='\n# === '+name+' ===\n'+read(f)
    header=expected+'\n'+'='*100+'\n'
    assert text.startswith(header), "Logged code differs from source"
    text=text[len(header):]
    assert 'Running PyTorch' in text and 'Running Triton' in text and 'H100' in text
    resets=re.findall(r'^warmup_reset_verified model_tensors=\d+ optimizer_tensors=\d+ yarn=True sparse_mask=True$', text,re.M)
    assert len(resets)==1 and 0<=text.find(resets[0])<text.find('step:0/4150 val_loss:')
    assert [f"run_seed={seed} arm={arm} sha256_kernels="+hashlib.sha256((source/'triton_kernels.py').read_bytes()).hexdigest()]==re.findall(r'^run_seed=.*$',text,re.M)
    assert re.search(r'^    val_tokens: int = 10485760\b',expected,re.M)
    assert re.search(r'^    num_scheduled_iterations: int = 4125\b',expected,re.M)
    assert re.search(r'^    num_extension_iterations: int = 25\b',expected,re.M)
    assert 'T2_SEED' in expected and num_train()==1905262592
    vals=[(int(k),float(l),int(ms))for k,l,ms in re.findall(r'(?m)^step:(\d+)/4150 val_loss:([\d.]+) train_time:(\d+)ms',text)]
    assert [v[0]for v in vals]==list(range(0,4150,250))+[4150]
    assert all(math.isfinite(v[1]) and 0<v[1]<25 for v in vals)
    assert all(a[2]<b[2] for a,b in zip(vals,vals[1:]))
    assert [int(x)for x in re.findall(r'^step:(\d+)/4150 train_time:',text,re.M)]==list(range(1,4151))
    mem=re.findall(r'^formal_peak_bytes allocated=(\d+) reserved=(\d+) world_size=8$',text,re.M)
    assert len(mem)==1
    return vals,int(mem[0][0])
def scan(d,source):
    data=[json.loads(l) for l in read(d/'scores.jsonl').splitlines()]
    assert len(data)==2 and {r['arm'] for r in data}=={'base','trial'}
    assert [r['order'] for r in data]==[0,1]
    assert len(set(r['seed']for r in data))==1
    seed=data[0]['seed']
    assert data[0]['arm']==('trial' if seed%2 else 'base')
    assert read(d/'status.txt').strip().endswith(' done')
    v={}
    for r in data:
        a=r['arm']
        f=d/('%02d-%s-%s.txt'%(r['order'],a,seed))
        v[a],peak=parse(read(f),source/a,seed,a)
        assert v[a][-1]==(4150,r['loss'],r['train_ms']) and r["tokens"]==num_train()
        assert peak==r['peak'] and peak>0 and r['steps']==4150 and r['initial']==v[a][0][1]
    b,t=v['base'],v['trial']
    assert b[0][1]==t[0][1], 'Initial validation mismatch'
    z={r['arm']:r for r in data}
    return dict(seed=seed,first=data[0]['arm'],base_loss=b[-1][1],trial_loss=t[-1][1],
                base_ms=b[-1][2],trial_ms=t[-1][2],saved_ms=b[-1][2]-t[-1][2],
                loss_delta=t[-1][1]-b[-1][1],base_gib=z['base']['peak']/2**30,
                trial_gib=z['trial']['peak']/2**30,initial=b[0][1]),v
def analyze(rows):
    seeds=[r['seed']for r in rows]
    assert len(set(seeds))==len(seeds)
    col=lambda n:[r[n]for r in rows]
    return dict(n=len(rows),wins=sum(x>0 for x in col('saved_ms')),
                mean_base_ms=mean(col('base_ms')),mean_trial_ms=mean(col('trial_ms')),
                percent=100*mean(col('saved_ms'))/mean(col('base_ms')),saving_ms=describe(col('saved_ms'),0),
                base_loss=describe(col('base_loss'),2.92,True),trial_loss=describe(col('trial_loss'),2.92,True),
                loss_delta=describe(col('loss_delta'),0,True),
                mean_base_gib=mean(col('base_gib')),mean_trial_gib=mean(col('trial_gib')),
                trial_over=sum(x>2.92 for x in col('trial_loss')),
                order_effect={k:mean(r['saved_ms']for r in rows if r['first']==k)for k in set(col('first'))})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('results',nargs='+',type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--detail',action='store_true')
    args=p.parse_args()
    rows=[]
    for d in args.results:
        r,trace=scan(d,args.source)
        rows.append(r)
        print(r['seed'],r['first'],r['base_ms'],r['trial_ms'],r['saved_ms'],r['base_loss'],r['trial_loss'])
        if args.detail:
            for b,t in zip(trace['base'],trace['trial']):print(b[0],b[1],t[1],b[2]-t[2])
    print(json.dumps(analyze(rows),indent=2))
    if args.csv:
        with args.csv.open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

