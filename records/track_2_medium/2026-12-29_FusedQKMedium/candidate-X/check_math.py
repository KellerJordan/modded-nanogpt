"""Independent real-valued test of the Q/K formula. Python only, no Triton or tensors.

Forward uses a gather on the source row, including row 0. Backward scatters
from the perspective of an input row. The central difference is taken before
BF16 rounding. Device indexing and floating-point errors are separate tests.
"""
import math
import random

EPS = 2 ** -23
WIDTH = 128
HALF = WIDTH // 2

def tables(t):
    angle = [t * 1024 ** (-j / 31) if j < 32 else 0.0 for j in range(HALF)]
    return list(zip(map(math.cos,angle), map(math.sin,angle)))

def forward(x, rotate, g, shifted):
    rows = []
    for a, trig in zip(x, rotate, strict=True):
        rms = math.sqrt(math.fsum(z*z for z in a)/WIDTH + EPS)
        v = [z/rms for z in a]
        first, second = [], []
        for j,(c,s) in enumerate(trig):
            first.append(c*v[j] + s*v[j+HALF])
            second.append(c*v[j+HALF] - s*v[j])
        rows.append(first + second)
    # Independent formulation as a target row pulling two slices of its predecessor.
    if shifted:
        out = []
        for i, row in enumerate(rows):
            old = rows[max(0, i-1)]
            out.append(row[:32]+old[32:64]+row[64:96]+old[96:])
        rows = out
    return math.fsum(a*b for row,grad in zip(rows,g,strict=True) for a,b in zip(row,grad,strict=True))

def transpose(x, rotate, g, shifted):
    out = []
    for i,row in enumerate(x):
        u = 1.0 / math.sqrt(EPS + math.fsum(v*v for v in row)*0.0078125)
        r = g[i].copy()
        if shifted:
            for j in range(WIDTH):
                if (j & 63) < 32:
                    continue
                r[j] = (g[i+1][j] if i+1 < len(g) else 0.0) + (g[0][j] if i == 0 else 0.0)
        z = [0.0]*WIDTH
        for j,(c,s) in enumerate(rotate[i]):
            z[j],z[j+HALF] = c*r[j]-s*r[j+HALF], c*r[j+HALF]+s*r[j]
        scale = u**3 * math.fsum(a*b for a,b in zip(row,z,strict=True)) / WIDTH
        out.append([d*u-v*scale for d,v in zip(z,row,strict=True)])
    return out

def main():
    rng = random.Random(626801)
    def mat(t, amplitude=1.0):
        return [[amplitude*rng.uniform(-1,1) for _ in range(WIDTH)] for i in range(t)]
    worst = 0.0
    count = 0
    for t in (2,6,14):
        rotate = [tables(i) for i in range(t)]
        for scale in (0.0, 2e-6, .002, 1.0):
            x = mat(t,scale)
            for shift in (False,True):
                g = mat(t)
                dx = transpose(x,rotate,g,shift)
                for where in (None,0,1,t-1):
                    v = mat(t)
                    if where is not None:
                        v = [z if i==where else [0.0]*WIDTH for i,z in enumerate(v)]
                    h = 2e-6*max(math.sqrt(EPS),scale)
                    def f(step):
                        return forward([[xx+step*vv for xx,vv in zip(r,d,strict=True)] for r,d in zip(x,v,strict=True)],rotate,g,shift)
                    fd = (f(h)-f(-h))/(2*h)
                    exact = math.fsum(a*b for k,q in zip(dx,v,strict=True) for a,b in zip(k,q,strict=True))
                    error = abs(fd-exact)/max(1,abs(fd),abs(exact))
                    assert math.isfinite(error) and error < 1e-7,(t,scale,shift,where,error)
                    worst = max(worst,error)
                    count += 1
    print('PASS central differences across',count,'directions, largest scaled error %.3g'%worst)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    main()
