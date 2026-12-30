"""Pure Python oracle for suffix/kernel.py and the NK=1 _history in suffix/build.py.

Run python -B reference.py. To compare a GPU run, convert tensors with .tolist().
count_history returns (counts, target frequencies) per order. history_attn returns
(p_copy[target], a_sink, lse) per mode. Neither model needs a target to form its
distribution. This is a scalar reference, not an execution of the Triton code.
"""
from collections import Counter
from itertools import product
from math import exp, fsum, isclose, log, sqrt


def starts(n, cu):
    """Equivalent to right search with implicit start 0 and padded boundaries."""
    boundaries = [min(n, b) for b in cu]
    assert boundaries == sorted(boundaries) and all(b >= 0 for b in boundaries)
    cuts = [0] + boundaries + [n]
    return [a for a,b in zip(cuts, cuts[1:]) for _ in range(a,b)]


def matches(x, i, s, depth):
    """Indices of observed continuations. The current input itself is excluded."""
    assert 0 <= s <= i < len(x) and depth > 0
    query = x[i+1-depth:i+1] if i+1-s >= depth else ()
    return [j for j in range(s+depth, i) if x[j-depth:j] == query]


def count_history(x, y, cu, order):
    assert len(x) == len(y)
    counts, freq = [], []
    for i,s in enumerate(starts(len(x), cu)):
        rows = matches(x, i, s, order)
        counts.append(len(rows))
        freq.append(sum(x[j] == y[i] for j in rows) / max(1,len(rows)))
    return counts, freq


def pointer(x, i, s, L, depth, bias, score, sink_logit, lb):
    """score(j) is the scaled q[i] dot k[j]. Return the entire sparse PMF."""
    assert L > 0 and lb >= 0 and depth >= 0 and 0 <= s <= i < len(x)
    lo = max(s, (i//L - 1)*L, i-lb)
    hits = set(matches(x, i, s, depth)) if depth else set()
    logits = {j: score(j) + bias*(j in hits) if depth else score(j)*(1+bias)
              for j in range(lo,i)}
    m = max([sink_logit, *logits.values()])
    denom = exp(sink_logit-m) + fsum(exp(a-m) for a in logits.values())
    probs = Counter()
    for j, a in logits.items():
        probs[x[j]] += exp(a-m) / denom
    return probs, exp(sink_logit-m)/denom, m+log(denom)


def history_attn(q, k, sink, x, y, cu, L, depth, bias, lb=None):
    n, d = len(x), len(sink)
    assert n == len(q) == len(k) == len(y) and d > 0
    assert all(len(v) == d for bank in (q,k) for v in bank)
    p, a, lse = [], [], []
    for i,s in enumerate(starts(n,cu)):
        def dot(key):
            return fsum(u*v for u,v in zip(q[i],key)) / sqrt(d)
        dist, z, l = pointer(x,i,s,L,depth,bias,lambda j: dot(k[j]),dot(sink),n if lb is None else lb)
        p.append(dist[y[i]])
        a.append(z)
        lse.append(l)
    return p, a, lse


def mixture(lm, alpha, copy, sink, hist, strength):
    """lm is conditional on a non-copy token. hist contains continuation counts."""
    assert 0 <= alpha <= 1 and 0 <= strength <= 1
    assert isclose(fsum(lm),1.) and isclose(fsum(copy.values()) + sink,1.)
    assert all(0 <= tok < len(lm) for tok in set(copy) | set(hist))
    total = sum(hist.values())
    p = [(1-alpha*(1-sink))*u + alpha*copy.get(t,0.) for t,u in enumerate(lm)]
    if total:
        p = [(1-strength)*u + strength*hist.get(t,0)/total for t,u in enumerate(p)]
    return p


def layout_ok(n, L):
    # _history reads 128 keys without a tail mask; each query tile shares one band.
    return n > 0 and n % 128 == 0 and L > 0 and L % 64 == 0


def fixture():
    """Small aligned GPU fixture with non-aligned document starts, repeats and padding."""
    n, d = 384,64
    q = [[((i+3*j)%11-5)/8 for j in range(d)] for i in range(n)]
    k = [[((3*i-j)%13-6)/8 for j in range(d)] for i in range(n)]
    sink = [(j%7-3)/4 for j in range(d)]
    x = [(i//11+i%3)%5 for i in range(n)]
    return q,k,sink,x,x[1:]+[7],[0,0,1,63,65,127,128,129,n,n],128


def exhaustive():
    checked = 0
    for n in range(1,7):
        for x in product((0,1), repeat=n):
            for cuts in product((0,1), repeat=n-1):
                cu = [0,0] + [j+1 for j,cut in enumerate(cuts) if cut] + [n,n,n+2]
                for i,s in enumerate(starts(n,cu)):
                    assert s == max(j for j in cu if j <= i)
                    for depth in (0,1,2,3,8):
                        # Independent scalar form of the kernel's mask, including prefix bounds.
                        valid, hist = [], Counter()
                        for j in range(n):
                            if j >= i or j < s:
                                continue
                            hit = depth > 0 and j >= s+depth and all(
                                x[i-d] == x[j-1-d] for d in range(depth))
                            if hit:
                                hist[x[j]] += 1
                            if j >= (i//2-1)*2 and i-j <= 3:
                                valid.append((j,hit))
                        if depth:
                            assert Counter(x[j] for j in matches(x,i,s,depth)) == hist
                        # Independent softmax including one sink, with source-index-dependent logits.
                        p,a,l = pointer(x,i,s,2,depth,.5,lambda j:j/4,-.25,3)
                        z = exp(-.25)
                        weights = Counter()
                        for j,hit in valid:
                            mass = exp(j/4 + (.5*hit if depth else j/8))
                            weights[x[j]] += mass
                            z += mass
                        assert isclose(a,exp(-.25)/z) and isclose(l,log(z),abs_tol=1e-13)
                        assert all(isclose(p[t], weights[t]/z) for t in (0,1))
                        # Even a masked LM token may receive copy mass; empty histories back off.
                        base = mixture([.6,0.,.4],.4,p,a,hist,0.)
                        mixed = mixture([.6,0.,.4],.4,p,a,hist,.35)
                        assert min(mixed) >= 0 and isclose(fsum(mixed),1.)
                        assert hist or base == mixed
                        checked += 1
    return checked


def edges():
    assert layout_ok(262144,8192) and layout_ok(384,128)
    assert not any(layout_ok(n,L) for n,L in ((0,128),(64,128),(192,128),(256,96)))
    q,k,sink,x,y,cu,L = fixture()
    n = len(x)
    assert history_attn(q,k,sink,x,y,cu,L,0,0.) == history_attn(q,k,sink,x,y,cu,L,8,0.)
    for depth in (1,2,3,4,5,6,8,12,16):
        count, freq = count_history([1]*n,[1]*n,cu,depth)
        assert count == [max(0,i-s-depth) for i,s in enumerate(starts(n,cu))]
        assert freq == [float(v>0) for v in count]
    # No self-copy, no previous document, no future tokens. Changing Y only gathers a different class.
    i = 311
    for depth in (0,1,3,8):
        ref = history_attn(q,k,sink,x,y,cu,L,depth,.6)
        xx = [t if 129 <= j <= i else 7 for j,t in enumerate(x)]
        yy = [t if j == i else 9 for j,t in enumerate(y)]
        changed = history_attn(q,k,sink,xx,yy,[0,129,i+1,n],L,depth,.6)
        assert all(a[i] == b[i] for a,b in zip(ref,changed))
        assert all(ref[1][j] == 1. and ref[0][j] == 0. for j in cu if j<n)
        assert ref[0][-1] == 0. and min(ref[1]) > 0.
        if depth:
            a = count_history(x,y,cu,depth)
            b = count_history(xx,yy,[0,129,i+1,n],depth)
            assert all(u[i] == v[i] for u,v in zip(a,b))
    # Replay the unaligned _suffix source tiles. Invalid loads get separate sentinels.
    ds = starts(n,cu)
    for depth in (1,4,16):
        for i,s in enumerate(ds):
            m0 = i//64*64
            seen = []
            for j0 in range(ds[m0],m0+64,128):
                for j in range(j0,j0+128):
                    tok = x[j] if j<n else -1
                    match = s+depth <= j < i
                    if match:
                        for d in range(depth):
                            xi = x[i-d] if i>=d else -1
                            xj = x[j-1-d] if j>d and j<n else -2
                            match &= xi == xj
                    if match:
                        assert tok >= 0
                        seen.append(j)
            assert seen == matches(x,i,s,depth)
    # Distinct from _suffix, _history rounds its first key tile down to a 128 boundary.
    for i,s in enumerate(ds):
        m0 = i//64*64
        lo = max(ds[m0],(m0//L-1)*L)//128*128
        valid = []
        for j0 in range(lo,m0+64,128):
            assert 0 <= j0 and j0+128 <= n
            valid.extend(j for j in range(j0,j0+128)
                         if j < i and ds[j]==s and j >= (m0//L-1)*L)
        assert valid == list(range(max(s,(i//L-1)*L),i))
    # Compare the diagnostic log-ratio to mixing full normalized distributions.
    hist = Counter({0:1,1:3})
    base = mixture([.6,0.,.4],.4,{1:.75},.25,hist,0.)
    for strength in (0.,.0003,.7,1.):
        mixed = mixture([.6,0.,.4],.4,{1:.75},.25,hist,strength)
        assert isclose(sum(mixed),1.)
        for t,u in enumerate(base):
            assert isclose(mixed[t]/u,1+strength*(hist[t]/4/u-1))
    p,a,l = pointer([0,1,0],2,0,2,1,1.,lambda j:1000.,-1000.,3)
    assert isclose(fsum(p.values())+a,1.) and l > 1000.


if __name__ == '__main__':
    assert __debug__
    edges()
    print('CPU oracle OK, exhaustive row/depth cases:', exhaustive())
