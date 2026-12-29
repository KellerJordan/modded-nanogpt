# Flat packed attention for the 64-wide QK layers. Document starts are expanded
# once per token so the tiled passes can mask across variable-length boundaries.
# Forward and backward deliberately take different window sizes, as in #416.
import torch, triton
import triton.language as tl


@triton.jit
def _ranges(CU, S, N: tl.constexpr, ROWS: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0)
    a = tl.load(CU + j)
    b = tl.load(CU + j + 1)
    for start in range(a, b, B):
        i = start + tl.arange(0, B)
        tl.store(S + i, a, i < b)
        tl.store(S + N + i, b, i < b)


@triton.jit
def _clipped(
    Q,
    K,
    V,
    Y,
    G,
    L,
    S,
    D,
    DQ,
    DK,
    DV,
    scale: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    BACK: tl.constexpr,
    ORDER: tl.constexpr,
    DVEC: tl.constexpr,
    PRUNE: tl.constexpr,
    EDGE: tl.constexpr,
):
    p = tl.program_id(0)
    if ORDER:
        h = p % H
        start = p // H * M
    else:
        h = p // (N // M)
        start = p % (N // M) * M
    i = start + tl.arange(0, M)
    f = tl.arange(0, 64)
    u = (i[:, None] * H + h) * 64 + f[None, :]
    vf = tl.arange(0, DVEC)
    uv = (i[:, None] * H + h) * DVEC + vf[None, :]
    if BACK:
        last = tl.minimum(tl.load(S + N + i), i + W + 1)
    else:
        first = tl.maximum(tl.load(S + i), i - W)
    acc = tl.zeros((M, 64), tl.float32)
    if BACK:
        k = tl.load(K + u)
        v = tl.load(V + uv)
        av = tl.zeros((M, DVEC), tl.float32)
        lo = start
        hi = tl.minimum(N, start + M + W)
        if PRUNE:
            hi = tl.minimum(hi, tl.cdiv(tl.load(S + N + start + M - 1), B) * B)
    else:
        q = tl.load(Q + u)
        g = tl.load(G + uv)
        y = tl.load(Y + uv)
        l = tl.load(L + h * N + i)
        delta = tl.sum(g.to(tl.float32) * y.to(tl.float32), 1)
        tl.store(D + h * N + i, delta)
        lo = tl.maximum(0, start - W)
        hi = start + M
        if PRUNE:
            lo = tl.maximum(lo, tl.load(S + start) // B * B)
    for t in range(lo, hi, B):
        j = t + tl.arange(0, B)
        z = (j[:, None] * H + h) * 64 + f[None, :]
        zv = (j[:, None] * H + h) * DVEC + vf[None, :]
        if BACK:
            qj = tl.load(Q + z)
            gj = tl.load(G + zv)
            dist = j[None, :] - i[:, None]
            if EDGE:
                valid = dist.to(tl.uint32) < (last - i)[:, None].to(tl.uint32)
            else:
                valid = (j[None, :] >= i[:, None]) & (j[None, :] < last[:, None])
            score = tl.dot(k, tl.trans(qj))
            dp = tl.dot(v, tl.trans(gj))
            prob = tl.exp2(
                tl.where(
                    valid,
                    score * (scale * 1.4426950408889634) - tl.load(L + h * N + j)[None, :] * 1.4426950408889634,
                    -float("inf"),
                )
            )
            ds = (prob * (dp - tl.load(D + h * N + j)[None, :])).to(tl.bfloat16)
            acc = tl.dot(ds, qj, acc)
            av = tl.dot(prob.to(tl.bfloat16), gj, av)
        else:
            kj = tl.load(K + z)
            vj = tl.load(V + zv)
            dist = i[:, None] - j[None, :]
            if EDGE:
                valid = dist.to(tl.uint32) <= (i - first)[:, None].to(tl.uint32)
            else:
                valid = (j[None, :] <= i[:, None]) & (j[None, :] >= first[:, None])
            score = tl.dot(q, tl.trans(kj))
            dp = tl.dot(g, tl.trans(vj))
            prob = tl.exp2(
                tl.where(valid, score * (scale * 1.4426950408889634) - l[:, None] * 1.4426950408889634, -float("inf"))
            )
            ds = (prob * (dp - delta[:, None])).to(tl.bfloat16)
            acc = tl.dot(ds, kj, acc)
    if BACK:
        tl.store(DK + u, acc * scale)
        tl.store(DV + uv, av)
    else:
        tl.store(DQ + u, acc * scale)


flat_cfg = {
    (32768, 64): (((64, 32, 4, 3, 1), (64, 64, 4, 2, 0)), 1, 1, 1, 1024),
    (32768, 128): (((64, 64, 4, 2, 1), (64, 64, 4, 3, 0)), 1, 1, 0, 1024),
    (49152, 64): (((64, 32, 4, 3, 1), (64, 32, 4, 2, 0)), 1, 1, 1, 1024),
    (49152, 128): (((64, 64, 4, 2, 0), (64, 64, 4, 3, 0)), 1, 1, 0, 1024),
}

_verified = set()


@torch.library.custom_op("nanogpt::flat_backward", mutates_args=())
def flat_backward(
    g: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    y: torch.Tensor,
    l: torch.Tensor,
    cu: torch.Tensor,
    maxlen: int,
    scale: float,
    window: int,
    saved: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, h, d = q.shape
    dv = v.size(-1)
    tokens = n // 2 if h in (2, 3) else n
    assert d == 64 and (h, dv) in ((2, 128), (3, 128), (6, 64), (4, 64), (4, 128)) and q.shape == k.shape and g.shape == v.shape == y.shape
    assert v.shape[:2] == q.shape[:2] and l.shape == (h, n) and l.dtype == torch.float32 and l.is_contiguous()
    assert all(x.dtype == torch.bfloat16 for x in (q, k, v, g, y)) and cu.dtype == torch.int32 and cu.is_contiguous()
    pair, p0, p1, edge, bsize = backward_config(q, v, window)
    s = saved if saved.numel() else torch.empty(2 * n, device=q.device, dtype=torch.int32)
    delta = torch.empty_like(l)
    out = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v))
    if not saved.numel():
        _ranges[(cu.numel() - 1,)](cu, s, n, cu.numel(), bsize, num_warps=2)
    ins = tuple(x.contiguous() for x in (q, k, v, y, g))
    for back in (False, True):
        m, b, w, st, order = pair[int(back)]
        assert n % m == 0 and m % b == 0 and window % b == 0
        _clipped[(n // m * h,)](
            *ins,
            l,
            s,
            delta,
            *out,
            scale,
            n,
            h,
            window,
            m,
            b,
            back,
            order,
            dv,
            p1 if back else p0,
            edge,
            num_warps=w,
            num_stages=st,
        )
    key = (h, tokens, dv, window)
    if key not in _verified:
        assert not torch.cuda.is_current_stream_capturing()
        from track_1_short.model.attention import flash_attn_interface as fa

        ref = tuple(torch.empty_like(x) for x in (q, k, v))
        fa._flash_attn_backward(
            g, q, k, v, y, l, cu, cu, None, None, maxlen, maxlen, *ref, scale, True, window, 0, 0.0, False, 0
        )
        errors = [float((a.float() - r.float()).norm() / r.float().norm().clamp_min(1e-20)) for a, r in zip(out, ref)]
        assert all(0 <= e <= 0.005 for e in errors), errors
        import json, os

        record = json.dumps(
            [q.device.index, tokens, dv, window, errors, [not x.is_contiguous() for x in (q, k, v, y, g)]]
        )
        os.write(1, ("[flat check] " + record + "\n").encode())
        _verified.add(key)
    return out


@flat_backward.register_fake
def _(g, q, k, v, y, l, cu, maxlen, scale, window, saved):
    return tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v))


flat_cfg.update(
    {
        (16384, 64): (((64, 32, 4, 3, 0), (64, 32, 4, 3, 0)), 1, 1, 0, 256),
        (16384, 128): (((64, 64, 4, 2, 1), (64, 64, 4, 2, 1)), 1, 1, 0, 256),
        (40960, 64): (((64, 64, 4, 3, 0), (64, 64, 4, 3, 0)), 1, 1, 0, 256),
        (40960, 128): (((64, 64, 4, 2, 0), (64, 64, 4, 2, 0)), 1, 1, 0, 256),
    }
)


@triton.jit
def _single(
    Q,
    K,
    V,
    Y,
    L,
    S,
    SCALE: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    DV: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    ORDER: tl.constexpr,
    PRUNE: tl.constexpr,
    REV: tl.constexpr,
):
    pid = tl.program_id(0)
    if ORDER:
        h = pid % H
        start = pid // H * M
    else:
        h = pid // (N // M)
        start = pid % (N // M) * M
    i = start + tl.arange(0, M)
    f = tl.arange(0, 64)
    vf = tl.arange(0, DV)
    q = tl.load(Q + (i[:, None] * H + h) * 64 + f[None, :])
    first = tl.maximum(tl.load(S + i), i - W)
    lo = tl.maximum(0, start - W)
    if PRUNE:
        lo = tl.maximum(lo, tl.load(S + start) // B * B)
    hi = start + M
    acc = tl.zeros((M, DV), tl.float32)
    mx = tl.full((M,), -1.0e30, tl.float32)
    total = tl.zeros((M,), tl.float32)
    for t in range(lo, hi, B):
        base = hi - B - t + lo if REV else t
        j = base + tl.arange(0, B)
        k = tl.load(K + (j[:, None] * H + h) * 64 + f[None, :])
        v = tl.load(V + (j[:, None] * H + h) * DV + vf[None, :])
        valid = (i[:, None] - j[None, :]).to(tl.uint32) <= (i - first)[:, None].to(tl.uint32)
        score = tl.where(valid, tl.dot(q, tl.trans(k)) * (SCALE * 1.4426950408889634), -float("inf"))
        new = tl.maximum(mx, tl.max(score, 1))
        p = tl.exp2(score - new[:, None])
        ratio = tl.exp2(mx - new)
        total = total * ratio + tl.sum(p, 1)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * ratio[:, None])
        mx = new
    tl.store(Y + (i[:, None] * H + h) * DV + vf[None, :], acc / total[:, None])
    tl.store(L + h * N + i, (mx + tl.log2(total)) * 0.6931471805599453)


@triton.jit
def _twin(
    Q,
    K,
    V,
    Y,
    L,
    S,
    SCALE: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    DV: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    ORDER: tl.constexpr,
    PRUNE: tl.constexpr,
    REV: tl.constexpr,
):
    pid = tl.program_id(0)
    if ORDER:
        h = pid % H
        start = pid // H * M
    else:
        h = pid // (N // M)
        start = pid % (N // M) * M
    i = start + tl.arange(0, M)
    f = tl.arange(0, 64)
    vf = tl.arange(0, DV)
    q = tl.load(Q + (i[:, None] * H + h) * 64 + f[None, :])
    first = tl.maximum(tl.load(S + i), i - W)
    lo = tl.maximum(0, start - W)
    if PRUNE:
        lo = tl.maximum(lo, tl.load(S + start) // (2 * B) * (2 * B))
    hi = start + M
    acc = tl.zeros((M, DV), tl.float32)
    mx = tl.full((M,), -1.0e30, tl.float32)
    total = tl.zeros((M,), tl.float32)
    for t in range(lo, hi, 2 * B):
        base = hi - 2 * B - t + lo if REV else t
        j = base + tl.arange(0, B)
        j2 = j + B
        k = tl.load(K + (j[:, None] * H + h) * 64 + f[None, :])
        k2 = tl.load(K + (j2[:, None] * H + h) * 64 + f[None, :])
        v = tl.load(V + (j[:, None] * H + h) * DV + vf[None, :])
        v2 = tl.load(V + (j2[:, None] * H + h) * DV + vf[None, :])
        span = (i - first)[:, None].to(tl.uint32)
        valid = (i[:, None] - j[None, :]).to(tl.uint32) <= span
        valid2 = (i[:, None] - j2[None, :]).to(tl.uint32) <= span
        z = tl.where(valid, tl.dot(q, tl.trans(k)) * (SCALE * 1.4426950408889634), -float("inf"))
        z2 = tl.where(valid2, tl.dot(q, tl.trans(k2)) * (SCALE * 1.4426950408889634), -float("inf"))
        new = tl.maximum(mx, tl.max(tl.maximum(z, z2), 1))
        p = tl.exp2(z - new[:, None])
        p2 = tl.exp2(z2 - new[:, None])
        ratio = tl.exp2(mx - new)
        total = total * ratio + tl.sum(p + p2, 1)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * ratio[:, None])
        acc = tl.dot(p2.to(tl.bfloat16), v2, acc)
        mx = new
    tl.store(Y + (i[:, None] * H + h) * DV + vf[None, :], acc / total[:, None])
    tl.store(L + h * N + i, (mx + tl.log2(total)) * 0.6931471805599453)


fw_cfg = {
    (16384, 64): ["p111", [64, 32, 4, 3, 1, 1, 0], 256],
    (16384, 128): ["p76", [64, 32, 4, 3, 0, 1, 0], 256],
    (32768, 64): ["p76", [64, 64, 4, 3, 0, 1, 0], 1024],
    (40960, 64): ["p76", [64, 64, 4, 3, 1, 1, 0], 1024],
    (49152, 64): ["p76", [64, 64, 4, 3, 1, 1, 0], 1024],
}

_fw_verified = set()


@torch.library.custom_op("nanogpt::online_attention", mutates_args=())
def online_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, maxlen: int, scale: float, fw: int, bw: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, h, d = q.shape
    dv = v.size(-1)
    tokens = n // 2 if h in (2, 3) else n
    assert d == 64 and (h, dv) in ((2, 128), (3, 128), (6, 64), (4, 64), (4, 128)) and k.shape == q.shape and v.shape[:2] == q.shape[:2]
    assert all(t.dtype == torch.bfloat16 for t in (q, k, v)) and cu.dtype == torch.int32 and cu.is_contiguous()
    kind, (m, b, w, st, order, prune, rev), bs = forward_config(q, v, fw, bw)
    assert n % m == 0 and m % b == 0 and fw % b == 0
    s = torch.empty(2 * n, device=q.device, dtype=torch.int32)
    y = torch.empty_like(v, memory_format=torch.contiguous_format)
    l = torch.empty((h, n), device=q.device, dtype=torch.float32)
    _ranges[(len(cu) - 1,)](cu, s, n, len(cu), bs, num_warps=2)
    _forward = _twin if kind == "p111" else _single
    if kind == "p111":
        assert m % (2 * b) == 0 and fw % (2 * b) == 0
    _forward[(n // m * h,)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        y,
        l,
        s,
        scale,
        n,
        h,
        fw,
        dv,
        m,
        b,
        order,
        prune,
        rev,
        num_warps=w,
        num_stages=st,
    )
    key = h, tokens, dv, fw, bw
    if key not in _fw_verified:
        assert not torch.cuda.is_current_stream_capturing()
        from track_1_short.model.attention import flash_attn_interface as fa

        y0, l0, *_ = fa._flash_attn_forward(
            q,
            k,
            v,
            None,
            None,
            None,
            None,
            cu,
            cu,
            None,
            None,
            None,
            maxlen,
            maxlen,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            scale,
            causal=True,
            window_size_left=fw,
            window_size_right=0,
            attention_chunk=0,
            softcap=0.0,
            num_splits=1,
            pack_gqa=None,
            sm_margin=0,
        )
        # A deterministic upstream tensor: no RNG consumption in warmup.
        g = v.contiguous().roll(3, -1)

        def back(out, lse):
            ans = tuple(torch.empty_like(t) for t in (q, k, v))
            fa._flash_attn_backward(
                g, q, k, v, out, lse, cu, cu, None, None, maxlen, maxlen, *ans, scale, True, bw, 0, 0.0, False, 0
            )
            return ans

        test = back(y, l)
        errors = [
            float((a.float() - r.float()).norm() / r.float().norm().clamp_min(1e-20))
            for a, r in zip((y, l, *test), (y0, l0, *back(y0, l0)))
        ]
        assert all(0 <= e <= 0.005 for e in errors), errors
        import json, os

        record = json.dumps([q.device.index, tokens, dv, errors, [not x.is_contiguous() for x in (q, k, v)]])
        os.write(1, ("[online check] " + record + "\n").encode())
        _fw_verified.add(key)
    return y, l, s


@online_attention.register_fake
def _(q, k, v, cu, maxlen, scale, fw, bw):
    return (
        torch.empty_like(v, memory_format=torch.contiguous_format),
        q.new_empty((q.size(1), q.size(0)), dtype=torch.float32),
        cu.new_empty(2 * q.size(0)),
    )


# mog-v3: H=4 winning configs vs FA3 on H100 (err <= 0.005 verified)
flat_cfg_h4 = {
    (16384, 64):  (((64, 32, 4, 3, 0), (64, 32, 4, 3, 0)), 1, 1, 0, 256),
    (16384, 128): (((64, 64, 4, 2, 1), (64, 64, 4, 2, 1)), 1, 1, 0, 256),
    (32768, 64):  (((64, 64, 4, 3, 0), (64, 64, 4, 3, 0)), 1, 1, 0, 1024),
    (32768, 128): (((64, 64, 4, 2, 1), (64, 64, 4, 2, 1)), 1, 1, 0, 1024),
    (40960, 64):  (((64, 64, 4, 3, 0), (64, 64, 4, 3, 0)), 1, 1, 0, 1024),
    (49152, 64):  (((64, 32, 4, 3, 1), (64, 32, 4, 3, 1)), 1, 1, 0, 1024),
    (49152, 128): (((64, 64, 4, 2, 1), (64, 64, 4, 2, 1)), 1, 1, 0, 1024),
}

fw_cfg_h4 = {
    (16384, 64):  ["p76", [64, 64, 4, 3, 1, 1, 0], 256],
    (16384, 128): ["p76", [64, 32, 4, 3, 0, 1, 0], 256],
    (32768, 64):  ["p76", [64, 64, 4, 3, 1, 1, 0], 1024],
    (32768, 128): ["p76", [64, 32, 4, 3, 0, 1, 0], 1024],
    (40960, 64):  ["p76", [64, 64, 4, 3, 1, 1, 0], 1024],
    (49152, 64):  ["p76", [64, 64, 4, 3, 1, 1, 0], 1024],
}


# Select tiles by actual tensor shape and windows. Paired heads interleave two
# rows per token. Forward and backward can fall back to FA3 independently.
_windows = {16384: (128, 128), 32768: (384, 256), 49152: (640, 384), 40960: (640, 640)}
_paired_bwd = (((64, 32, 4, 3, 0), (64, 64, 4, 3, 1)), 1, 1, 1, 1024)


def forward_config(q, v, fw, bw):
    n, h, d = q.shape
    dv = v.size(-1)
    if d != 64:
        return None
    if h == 2 and dv == 128 and n in (32768, 65536, 98304) and fw == bw == 128:
        return fw_cfg_h4[32768, 128]
    if h == 4 and dv == 64 and bw == 256 and (n, fw) in ((32768, 256), (49152, 384)):
        return fw_cfg_h4[n, dv]
    tokens = n // 2 if h == 3 else n
    if h in (3, 4, 6) and (fw, bw) == _windows.get(tokens):
        return (fw_cfg_h4 if h == 4 else fw_cfg).get((tokens, dv))


def backward_config(q, v, bw):
    n, h, d = q.shape
    dv = v.size(-1)
    if d != 64:
        return None
    if h == 2 and dv == 128 and n in (32768, 65536, 98304) and bw == 128:
        return _paired_bwd
    if h == 4 and dv == 64 and n == 49152 and bw == 256:
        return flat_cfg[32768, 64]
    tokens = n // 2 if h == 3 else n
    if h in (3, 4, 6) and tokens in _windows and bw == _windows[tokens][1]:
        return (flat_cfg_h4 if h == 4 else flat_cfg).get((tokens, dv))
