"""Test the exact proposed kernel, its compiled form, and its normalization against a CPU reference."""
from pathlib import Path
import random,sys,torch,triton,json,os
import triton.language as tl
from reference import fixture,starts
import layer_under_test as layer

def forecast(x,y,s):
    freq=torch.empty_like(x,dtype=torch.float32)
    weight=torch.empty_like(freq)
    layer._continuation[(x.size(0),)](x,y,s,freq,weight)
    return freq,weight

def cpu(x,y,start):
    # Update only from historical continuations, starting fresh on document boundaries.
    hist={}; freq=[];weight=[]
    for i,(v,s) in enumerate(zip(x,start)):
        if i==s:hist.clear()
        for k in range(min(16,i-s+1),0,-1):
            choices=hist.get(tuple(x[i-k+1:i+1]))
            if choices:break
        else:k=0;choices=[]
        freq.append(choices.count(y[i])/max(1,len(choices)))
        weight.append(.5*(k/16.)**2.5)
        for h in range(1,min(i-s,16)+1):
            hist.setdefault(tuple(x[i-h:i]),[]).append(v)
    return list(map(torch.tensor,[freq,weight]))
def check():
    rng=random.Random(684)
    x=[rng.randrange(7) for i in range(1024)]
    x[320:410]=x[3:93]
    x[520:880]=[5]*360
    x[880:925]=x[6:51]
    x[970:1000]=x[700:730]
    cu=[0,0,1,9,10,29,101,930,950,999,len(x),len(x)]
    s=list(starts(len(x),cu))
    t=lambda a:torch.tensor(a,device='cuda',dtype=torch.int32)
    comp=torch.compile(forecast,fullgraph=True,dynamic=False)
    tol=dict(rtol=1e-6,atol=1e-7)
    cnt=0
    for fn in (forecast,comp):
        tot=0
        for i in range(7):
            y=[i]*len(x)
            a,w=fn(t(x),t(y).long(),t(s))
            u,v=cpu(x,y,s)
            torch.testing.assert_close(a.cpu(),u,**tol)
            torch.testing.assert_close(w.cpu(),v,**tol)
            tot=tot+(1-w)/7+w*a
            cnt+=len(x)
        torch.testing.assert_close(tot,torch.ones_like(tot),**tol)
        assert w.min().item()==0 and w.max().item()==.5
    print(json.dumps(dict(checked=cnt,compiled=True,cpu=True,normalized=True,passed=True)))
if __name__=='__main__': check()
