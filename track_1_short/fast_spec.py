"""Spectral gains computed with a matrix polynomial on the actual pre-polar momentum."""
import os
import torch

SOURCE=os.getenv("SPECTRUM_SOURCE","momentum")
assert SOURCE in ("momentum","weight","gradient")
BANKS=set(os.getenv("FILTER_BANKS","qk_bank").split(","))
POWER=int(os.getenv("FILTER_POWER","128"))
assert POWER in (16,32,64,128,256,512,1024,2048)
LARGE=float(os.environ["SPEC_LARGE"])
SMALL=float(os.environ["SPEC_SMALL"])
SQUARES=POWER.bit_length()-1
CHECKS={12,64,128,256,384,512,704,864,1008,1160,1280,1392,1450,1472}

@torch.compile(dynamic=False,fullgraph=True)
def spectral_gain(gram,delta,large,small):
    tall=delta.size(-2)>delta.size(-1)
    scale=gram.diagonal(dim1=-2,dim2=-1).sum(-1)[:,None,None].clamp_min(1e-30)
    high=(gram/scale).half()
    for _ in range(SQUARES):
        high=2*high-high@high
    d=delta.mT if tall else delta
    # The unnormalized gain ranges from 1 to 'large' (0 < large <= 1).
    # 'small' is the uniform global control, 1 on all directional runs.
    out=d+(high@d.half()).float()*(large-1.)
    before=d.square().sum((-1,-2),keepdim=True)
    after=out.square().sum((-1,-2),keepdim=True)
    norm=torch.where(before>0,(before/after.clamp_min(1e-30)).sqrt(),1.)
    out=out*(norm*small)
    return out.mT if tall else out


@torch.compile(dynamic=False,fullgraph=True)
def _unpack(upper,lower):
    return ((upper.int()<<16)|lower.int()).view(torch.float32)

def master(b):
    return _unpack(b.p_slice.view(torch.int16),b.mantissa)

@torch.compile(dynamic=False,fullgraph=True)
def _finish(old,change,base,large,small):
    out=torch.where((large==1.)&(small==1.),base,old+change)
    bits=out.contiguous().view(torch.int32)
    return (bits>>16).to(torch.int16),bits.to(torch.uint16)

def apply_filter(bank,x,old):
    assert SOURCE=="momentum"
    a=x.mT if x.size(-2)>x.size(-1) else x
    gram=torch.bmm(a,a.mT,out_dtype=torch.float32)
    base=master(bank)
    delta=base-old
    change=spectral_gain(gram,delta,bank.spectral_large,bank.spectral_small)
    hi,lo=_finish(old,change,base,bank.spectral_large,bank.spectral_small)
    bank.p_slice.view(torch.int16).copy_(hi)
    bank.mantissa.copy_(lo)
    bank.spectral_base.copy_(base)

def snapshot(b):
    return master(b),b.p_slice.float()

class Monitor:
    def __init__(self):
        self.step=-1
        self.rows=[];self.monitored={}

    def begin(self,b):
        if self.step in CHECKS and b.label in BANKS:
            self.monitored[b.label]=b
            self.old=snapshot(b)

    def end(self,b):
        if self.step in CHECKS and b.label in BANKS:
            self.rows.append((self.step,b.label,b.spectral_x.clone(),self.old,b.spectral_base.clone(),snapshot(b)))
            self.old=None

    def save(self):
        import json
        import numpy as np
        import torch.distributed as dist
        rank=dist.get_rank()
        records=[]
        # Recompute the ideal gain normalization in the measured singular basis.
        threshold="per-matrix"
        strengths={k:float(b.spectral_large) for k,b in self.monitored.items()}
        for step,name,x,(w,p),base,(new,actual) in self.rows:
            if name=="qk_bank" and rank==7:continue
            x=x.float()
            # The polynomial acts on the smaller matrix side. Ignore structural padding
            # in both update differences for narrow Q/K heads.
            def view(v):
                if name=='qk_bank' and rank<5:
                    return v.view(v.size(0),2,128,-1)[:,:,:64].flatten(1,2)
                return v
            x=view(x);tall=x.size(-2)>x.size(-1)
            if tall:x=x.mT
            eig,q=torch.linalg.eigh(x@x.mT)
            sig=(eig.clamp_min(0)/eig.sum(-1,keepdim=True).clamp_min(1e-30)).sqrt()
            d=view(base-w)
            coeff=q.mT@(d.mT if tall else d)
            e=coeff.square().sum(-1)
            large=strengths[name]
            gains=large+(1-large)*(1.-sig.square()).pow(POWER)
            norm=(e.sum(-1)/(e*gains.square()).sum(-1).clamp_min(1e-30)).sqrt()
            # For controls, use the threshold of a nominal 0.7 run on the same data.
            if large==1.:
                gains=.7+.3*(1.-sig.square()).pow(POWER)
                norm=(e.sum(-1)/(e*gains.square()).sum(-1).clamp_min(1e-30)).sqrt()
            high=(gains*norm[:,None]<1.) & (e.sum(-1,keepdim=True)>0)
            def energy(d):
                change=view(d)
                proj=q.mT@(change.mT if tall else change)
                power=proj.square().sum(-1)
                return torch.stack([(power*high).sum(-1),(power*~high).sum(-1)],-1)
            baseline_bf=(base.view(torch.int32)>>16).to(torch.int16).view(torch.bfloat16).float()
            data=torch.cat([high.sum(-1,keepdim=True),sig[:,-1:],energy(base-w),energy(new-w),
                            energy(baseline_bf-p),energy(actual-p)],-1)
            records.append(dict(step=step,bank=name,data=data.tolist(),normalizers=norm.tolist(),large=large,source=SOURCE))
        dest=os.environ["SPEC_RECORD"]+f".r{rank}.audit"
        with open(dest,"w") as f:
            json.dump(dict(threshold=threshold,degree=POWER,rank=rank,records=records),f)
