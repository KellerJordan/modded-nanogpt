"""Audit the historical Record 18 replay separately. No significance test on historical pairs."""
from pathlib import Path
import argparse, json, re, math, hashlib
from audit_medium import parse, num_train, read

def parse_archive(text,folder,seed):
    s=read(folder/'train_gpt_medium.py')
    header=s+'\n'+'='*100+'\n'
    assert text.startswith(header)
    body=text[len(header):]
    assert 'num_scheduled_iterations: int = 4700' in s and 'num_extension_iterations: int = 40' in s
    assert 'val_tokens: int = 10485760' in s and 'def get_bs(' in s
    assert all(k in body for k in ('Running PyTorch','Running Triton','NVIDIA H100'))
    assert [f"run_seed={seed} arm=base sha256_kernels="+hashlib.sha256((folder/'triton_kernels.py').read_bytes()).hexdigest()]==re.findall(r'^run_seed=.*$',body,re.M)
    assert re.findall(r'^Resetting Model$',body,re.M)==['Resetting Model']
    assert body.find('Resetting Model')<body.find('step:0/4740 val_loss:')
    assert [int(x) for x in re.findall(r'^step:(\d+)/4740 train_time:',body,re.M)]==list(range(1,4741))
    vals=[(int(k),float(l),int(ms))for k,l,ms in re.findall(r'(?m)^step:(\d+)/4740 val_loss:([\d.]+) train_time:(\d+)ms',body)]
    assert [v[0] for v in vals]==list(range(0,4740,250))+[4740]
    assert all(math.isfinite(v[1]) and 0<v[1]<25 for v in vals)
    assert all(a[2]<b[2] for a,b in zip(vals,vals[1:]))
    return vals

def scan_archive(d,reference,trial):
    records=[json.loads(l) for l in read(d/'scores.jsonl').splitlines()]
    assert len(records)==2 and {r['arm'] for r in records}=={'base','trial'}
    assert [r['order'] for r in records]==[0,1]
    assert len(set(r['seed']for r in records))==1
    seed=records[0]['seed']
    assert records[0]['arm']==('trial' if seed%2 else 'base')
    info=read(d/'status.txt').strip()
    assert info.endswith(' done') and 'hardware 8 NVIDIA H100' in info
    tokens=sum(([131072,262144,393216]+[524288]*9)[12*i//4700] for i in range(4700))+40*524288
    assert tokens==2176974848
    byarm={}
    for r in records:
        a=r['arm']
        f=d/('%02d-%s-%s.txt'%(r['order'],a,seed))
        text=read(f)
        if a=='trial':
            v,_=parse(text,trial,seed,a)
            assert r['tokens']==num_train() and r['steps']==4150
        else:
            v=parse_archive(text,reference,seed)
            assert r['tokens']==tokens and r['steps']==4740
        assert v[-1]==(r['steps'],r['loss'],r['train_ms']) and v[0][1]==r['initial']
        byarm[a]=r
    b,t=byarm['base'],byarm['trial']
    return dict(seed=seed,first=records[0]['arm'],base_loss=b['loss'],trial_loss=t['loss'],
                base_ms=b['train_ms'],trial_ms=t['train_ms'],saved_ms=b['train_ms']-t['train_ms'],
                percent=100*(1-t['train_ms']/b['train_ms']))
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('result',nargs='+',type=Path)
    p.add_argument('--reference',type=Path,default=Path(__file__).parent/'historical/source')
    p.add_argument('--trial',type=Path,default=Path(__file__).parent/'source/trial')
    a=p.parse_args()
    for root in a.result:print(json.dumps(scan_archive(root,a.reference,a.trial)))
