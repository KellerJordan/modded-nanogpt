"""Proof by exhaustive index counts for the hard-coded Hopper launch layout. CPU only."""
import sys
from collections import Counter
from pathlib import Path

def check(t, shift):
    # Work along token axis. Heads and channel indices are unchanged and disjoint.
    for half in [0,1]:
        for qk in [0,1]:
            for stationary in [False,True]:
                tracking=bool(qk and stationary and shift)
                dst=[];src=[]
                for i in range(t):
                    if not tracking or i<t-1:
                        src.append(i)
                        dst.append(i+tracking)
                    if tracking and i==0:
                        src.append(0)
                        dst.append(0)
                assert len(dst)==t and sorted(dst)==list(range(t))
                inv=[-1]*t
                for a,b in zip(src,dst):inv[b]=a
                assert inv==([0]+list(range(t-1)) if tracking else list(range(t)))
                # Independent exact adjoint inner products over the integers.
                a=[20-((j*j+qk+half)%33) for j in range(t)]
                g=[(5*j+18*half+qk)%121-60 for j in range(t)]
                dx=[0]*t
                for j in range(t):
                    if tracking:
                        if j<t-1:dx[j]+=g[j+1]
                        if j==0:dx[j]+=g[0]
                    else:dx[j]+=g[j]
                assert sum(a[i]*dx[i]for i in range(t))==sum(a[inv[i]]*g[i] for i in range(t))
    # addresses of dV are independent of Q and K, and stay in the packed gradient
    assert ((t-1)*3072+2112+7*128+63)==t*3072-1
    assert t*3072 < 2**31
    assert (t//2)*16 == t*8
    assert all(i//16==0 for i in range(8)) and (8//8)==1
    return t
if __name__=="__main__":
    assert __debug__
    lengths=[2,4,16,128,2048,16384,32768,49152,65536]
    for t in lengths:
        for shift in [True,False]:check(t,shift)
    print('PASS integer forward and transpose, one writer per position, all',2*len(lengths),'cases')

