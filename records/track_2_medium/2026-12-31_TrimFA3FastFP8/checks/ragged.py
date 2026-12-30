"""Screen fewer empty FA3 rows on real Medium document boundaries.
Usage: torchrun --standalone --nproc_per_node=8 ragged.py --out ragged-results
       python ragged.py --out ragged-results --summarize
Input lengths.json contains per-device lengths, after target adjustment, and
caps including the leading zero. No model state, optimizer, or network needed.
"""
import argparse, collections, hashlib, json, math, os, random, sys
from pathlib import Path
from statistics import median

def schedule():
    counts=collections.Counter()
    for step in range(4150):
        i=min(11, int(12*step/4125))
        t=min(i+1,4)*16384
        long=[3,3,3,3,7,7,7,11,11,13,19,27][i]
        counts[t,128*min(11,long//2)]+=12
        counts[t,128*long]+=4
    return counts

def pairs(entry,field):
    return median(row[field] for row in entry['pairs'])

def summarize(folder):
    runs=[json.loads(p.read_text()) for p in sorted(folder.glob('rank-*.json'))]
    assert runs and all(r['done'] and r['world']==len(runs) for r in runs)
    assert len({r['input_sha256'] for r in runs})==1
    print("8-head FA3 fwd+bwd. All timings incl both directions, per layer, in us.")
    print("rows window layout mode base tested gain positive_ranks byte_exact_Y_dQ_dK_dV out_of",len(runs))
    grouped=collections.defaultdict(lambda:collections.defaultdict(list))
    stats={}
    for key in runs[0]['cases']:
        cases=[r['cases'][key] for r in runs]
        t,w,layout=key.split('_')
        for mode in cases[0]['variants']:
            rec=[c['variants'][mode] for c in cases]
            cols=[[pairs(d,k) for d in rec] for k in ['base','test','gain']]
            exact=[sum(d['bits'][j] for d in rec) for j in range(4)]
            print(t,w,layout,mode,*(round(median(v),2) for v in cols),sum(x>0 for x in cols[2]),exact)
            grouped[mode][int(t),int(w)][0:0]=[median(cols[-1])]
            for name,items in [('repeat',[c['repeat'] for c in cases]),(mode,rec)]:
                vals=stats.setdefault(name,[[],[],[],[]])
                for j in range(4):
                    vals[j].extend(r['relative'][j] for r in items)
    print("Largest relative L2 by tensor, in order y, dq, dk, dv")
    for k,v in stats.items(): print(k,*(f'{max(row):.5g}' for row in v))
    print("Schedule-weighted savings in seconds for the tested workloads only, not training")
    for mode,vals in grouped.items():
        counts=schedule()
        n=sum(counts[k] for k in vals)
        t=sum(median(v)*counts[k] for k,v in vals.items())/1e6
        print(mode,'calls',n,'of',sum(counts.values()),'extrapolated_s',round(t,3))

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--lengths',type=Path,default=Path('lengths.json'))
p.add_argument('--rows',nargs='+',type=int,default=[65536,49152,32768,16384])
p.add_argument('--windows',nargs='+',type=int)
p.add_argument('--layout',nargs='+',choices=['contiguous','strided'],default=['contiguous','strided'])
p.add_argument('--modes',nargs='+',choices=['cap','trim','actual','maxonly'],default=['cap','trim','actual'])
p.add_argument('--pairs',type=int,default=8)
p.add_argument('--reps',type=int,default=2)
p.add_argument('--summarize',action='store_true')
args=p.parse_args()
if args.summarize:
    summarize(args.out)
    sys.exit()

import torch
from kernels import get_kernel
rank=int(os.environ.get('LOCAL_RANK','0'))
torch.cuda.set_device(rank)
fa3=get_kernel('devenpzak/flash-attn3-12864',revision='64c1e6d1f2780e7931839f41426ddcdb564a7cb9',trust_remote_code=True)
binary,=Path(fa3.__file__).parent.glob('_flash_attn3_cuda_*.so')
assert hashlib.sha256(binary.read_bytes()).hexdigest()=='9beee90dbef9c9c221e677dad9f932108b70c46aa35841fc0862281d5b84c09b'
attention=fa3.flash_attn_interface.flash_attn_varlen_func
args.out.mkdir(parents=True,exist_ok=True)
dest=args.out/f'rank-{rank}.json'
assert not dest.exists()
data=json.loads(args.lengths.read_text())
report=dict(rank=rank,world=int(os.environ.get('WORLD_SIZE','1')),
            input_sha256=hashlib.sha256(args.lengths.read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            pairs=args.pairs,reps=args.reps,done=False,cases={})

def comparison(a,b):
    bits=[]
    relative=[]
    for x,y in zip(a,b):
        assert x.shape==y.shape and x.dtype==y.dtype==torch.bfloat16
        ok=torch.equal(x.view(torch.int16),y.view(torch.int16))
        bits.append(ok)
        if ok:
            relative.append(0.)
        else:
            n=(x.float()-y.float()).norm()
            d=x.float().norm().clamp_min_(1.e-20)
            relative.append(float(n/d))
    return dict(bits=bits,relative=relative)

def measure(run,modes,rng):
    jobs=[]
    out={mode:[] for mode in modes}
    for j in range(args.pairs):
        rng.shuffle(modes)
        for mode in modes:
            events=[torch.cuda.Event(enable_timing=True) for i in range(5)]
            for e in events:e.record()
            jobs.append((j,mode,events))
    for k in ['base',*modes]:
        for _ in range(2):run(k)
    torch.cuda.synchronize()
    for j,mode,e in jobs:
        e[0].record()
        order=[mode,'base','base',mode] if (rank+j)%2 else ['base',mode,mode,'base']
        for b,k in enumerate(order):
            for _ in range(args.reps):run(k)
            e[b+1].record()
    torch.cuda.synchronize()
    for j,mode,e in jobs:
        us=[a.elapsed_time(b)*1000/args.reps for a,b in zip(e,e[1:])]
        a,b=(us[0]+us[3])/2,(us[1]+us[2])/2
        if (rank+j)%2:a,b=b,a
        out[mode].append(dict(base=a,test=b,gain=a-b,base_first=not (rank+j)%2,us=us))
    return out

def case(t,window,layout):
    n=str(t)
    seed=1711+rank+t+window+(layout=='strided')
    torch.manual_seed(seed)
    lens=data[n][rank]
    assert sum(lens)==t and 0<=min(lens)<=max(lens)<=4096
    pad=((t//300+127)//128)*128
    size=len(lens)+1
    cap=int(data['caps'][n])
    assert size<=cap<=pad,(n,size,cap,pad)
    offsets=torch.tensor([0,*lens,*([0]*(pad-size))],dtype=torch.int32).cumsum(0,dtype=torch.int32).to('cuda')
    actual=min(4096,128*((max(max(lens),window+1)+127)//128))
    opt={'base':(offsets,4096),'cap':(offsets[:cap],4096),'trim':(offsets[:size],4096),
         'actual':(offsets[:size],actual),'maxonly':(offsets,actual)}
    def sample(h=8):
        return torch.randn(t,h,128,device='cuda',dtype=torch.bfloat16)
    q,k,dy=sample(),sample(),sample()
    v=sample() if layout=='contiguous' else sample(24)[:,16:24]
    for x in (q,k,v):x.requires_grad_(True)
    def run(mode):
        cu,ml=opt[mode]
        y=attention(q,k,v,cu_seqlens_q=cu,cu_seqlens_k=cu,
                   max_seqlen_q=ml,max_seqlen_k=ml,causal=True,
                   softmax_scale=.1,window_size=(window,0))
        dx=torch.autograd.grad(y,(q,k,v),dy)
        return (y.detach(),*dx)
    a=run('base')
    res=dict(seed=seed,docs=size-1,input_max_len=max(lens),pad=pad,cap=cap,
             narrowed_max_len=actual,repeat=comparison(a,run('base')),variants={})
    for key in args.modes:
        r=comparison(a,run(key))
        res['variants'][key]=r
    del a
    stats=measure(run,list(args.modes),random.Random(seed))
    for key,vals in stats.items():res['variants'][key]['pairs']=vals
    print(rank,t,window,layout,'docs',len(lens),'max',max(lens),'repeat',res['repeat']['bits'],
          {k:(r['bits'],round(pairs(r,'gain'),1)) for k,r in res['variants'].items()},flush=True)
    return res

for t in args.rows:
    windows=args.windows or sorted({w for size,w in schedule() if t==size})
    for w in windows:
        for layout in args.layout:
            key=f'{t}_{w}_{layout}'
            report['cases'][key]=case(t,w,layout)
            dest.write_text(json.dumps(report))
report['done']=True
dest.write_text(json.dumps(report))
