# CUDA 12 cuBLASLt bindings for the fixed H100 training shapes. Table values
# index heuristic results, not portable algorithm IDs. Check each new shape
# against PyTorch during warmup, before replay can bypass the Python dispatch.
import ctypes as C
import torch

P = C.c_void_p
ref = C.byref
lib = C.CDLL("libcublasLt.so.12")
types = {28: torch.float8_e4m3fn, 29: torch.float8_e5m2, 14: torch.bfloat16, 0: torch.float32}


class Result(C.Structure):
    _fields_ = [
        ("algo", C.c_uint64 * 8),
        ("size", C.c_size_t),
        ("state", C.c_int),
        ("waves", C.c_float),
        ("reserved", C.c_int * 4),
    ]


def call(name, *args):
    rc = getattr(lib, "cublasLt" + name)(*args)
    if rc:
        raise RuntimeError((name, rc))


def init(name, *args):
    p = P()
    call(name + "Create", ref(p), *args)
    return p


def attr(name, p, idx, value):
    call(name + "SetAttribute", p, idx, ref(value), C.c_size_t(C.sizeof(value)))


def plan(handle, work, a, b, sa, sb, out, fast, limit=96, expand=None):
    m, k = a.shape
    n = b.size(0)
    desc = init("MatmulDesc", 68, 0)
    attr("MatmulDesc", desc, 3, C.c_int(int(b.is_contiguous())))
    attr("MatmulDesc", desc, 4, C.c_int(int(not a.is_contiguous())))
    if sa is not None:
        attr("MatmulDesc", desc, 25, C.c_int8(fast))
        for idx, t in [(17, sb), (18, sa)]:
            attr("MatmulDesc", desc, idx, P(t.data_ptr()))

    def layout(dt, x, y):
        return init("MatrixLayout", dt, C.c_uint64(x), C.c_uint64(y), C.c_int64(x))

    code = {v: k for k, v in types.items()}
    A = layout(code[b.dtype], k, n) if b.is_contiguous() else layout(code[b.dtype], n, k)
    B = layout(code[a.dtype], k, m) if a.is_contiguous() else layout(code[a.dtype], m, k)
    D = layout(code[out.dtype], n, m)
    CC = layout(14, n, m) if out.element_size() == 1 else D
    pref = init("MatmulPreference")
    attr("MatmulPreference", pref, 1, C.c_uint64(work.numel()))
    results = (Result * limit)()
    count = C.c_int()
    call("MatmulAlgoGetHeuristic", handle, desc, A, B, CC, D, pref, limit, results, ref(count))
    if expand is not None:
        results = expand((handle, desc, A, B, CC, D), results[: count.value], work.numel())
        count.value = len(results)
    alpha = C.c_float(1)
    beta = C.c_float(0)
    args = (
        handle,
        desc,
        ref(alpha),
        P(b.data_ptr()),
        A,
        P(a.data_ptr()),
        B,
        ref(beta),
        None if CC != D else P(out.data_ptr()),
        CC,
        P(out.data_ptr()),
        D,
    )
    tail = P(work.data_ptr()), C.c_size_t(work.numel()), P(torch.cuda.current_stream().cuda_stream)

    def launch(j):
        call("Matmul", *args, ref(results[j].algo), *tail)

    def close():
        for p in [A, B, D] + ([CC] if CC != D else []):
            call("MatrixLayoutDestroy", p)
        call("MatmulPreferenceDestroy", pref)
        call("MatmulDescDestroy", desc)

    return launch, [j for j in range(count.value) if not results[j].state], close


choices = {
    (32768, 1536, 768, 28, 28, 14, 1): 5,
    (40960, 50304, 768, 28, 28, 28, 1): 6,
    (16384, 1152, 768, 28, 28, 14, 1): 3,
    (32768, 10240, 768, 28, 28, 28, 1): 7,
    (49152, 768, 2816, 28, 28, 14, 1): 5,
    (1536, 768, 32768, 28, 28, 14, 0): 0,
    (32768, 768, 768, 28, 28, 14, 1): 6,
    (40960, 1536, 768, 28, 28, 14, 1): 7,
    (49152, 14336, 768, 28, 28, 28, 1): 6,
    (16384, 10240, 768, 28, 28, 28, 1): 6,
    (40960, 768, 2816, 28, 28, 14, 1): 5,
    (49152, 1536, 768, 28, 28, 14, 1): 5,
    (16384, 768, 768, 28, 28, 14, 1): 6,
    (32768, 2304, 768, 28, 28, 14, 1): 4,
    (49152, 768, 768, 28, 28, 14, 1): 5,
    (1536, 768, 16384, 28, 28, 14, 0): 2,
    (16384, 50304, 768, 28, 28, 28, 1): 5,
    (40960, 1152, 768, 28, 28, 14, 1): 6,
    (49152, 2304, 768, 28, 28, 14, 1): 5,
    (16384, 2304, 768, 28, 28, 14, 1): 6,
    (40960, 768, 768, 28, 28, 14, 1): 3,
    (49152, 1152, 768, 28, 28, 14, 1): 5,
    (1536, 768, 40960, 28, 28, 14, 0): 0,
    (32768, 1152, 768, 28, 28, 14, 1): 5,
    (40960, 2304, 768, 28, 28, 14, 1): 3,
    (49152, 24576, 768, 28, 28, 28, 1): 6,
}

handle = workspace = None
verified = {}
codes = {v: k for k, v in types.items()}


def run(a, b, sa, sb, fast, dt, out=None):
    global handle, workspace

    def original(dest):
        return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, use_fast_accum=fast, out_dtype=types[dt], out=dest)

    shape = (a.size(0), b.size(1), a.size(1), codes[a.dtype], codes[b.dtype], dt, int(fast))

    if a.is_contiguous() and b.T.is_contiguous() and shape in long_cfg and (out is None or long_cfg[shape][0] == 0):
        global long_handle, long_work
        if long_handle is None:
            long_handle = init("")
            long_work = torch.empty(64 << 20, dtype=torch.uint8, device=a.device)
        swap, idx = long_cfg[shape]
        u, v, s, t = (b.T, a, sb, sa) if swap else (a, b.T, sa, sb)
        dest = out if (out is not None and swap == 0) else a.new_empty((u.size(0), v.size(0)), dtype=torch.bfloat16)
        assert dest.is_contiguous()
        fn, ids, end = plan(long_handle, long_work, u, v, s, t, dest, False)
        try:
            assert idx in ids
            fn(idx)
        finally:
            end()
        ans = dest.T.contiguous() if swap else dest
        if shape not in long_verified:
            assert not torch.cuda.is_current_stream_capturing()
            ref = original(None)
            err = float((ans.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12))
            import os

            os.write(1, f"[long check] {a.device.index} {shape} {err}\n".encode())
            assert 0 <= err <= 0.005
            long_verified.add(shape)
        return ans
    if shape not in choices or not a.is_contiguous() or not b.T.is_contiguous():
        return original(out)
    key = (shape, a.data_ptr() % 256, b.data_ptr() % 256, sa.data_ptr() % 16, sb.data_ptr() % 16)
    if verified.get(key) is False or (key not in verified and torch.cuda.is_current_stream_capturing()):
        return original(out)
    if handle is None:
        handle = init("")
        workspace = torch.empty(64 << 20, device=a.device, dtype=torch.uint8)
    if out is None:
        out = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=types[dt])
    assert out.is_contiguous()
    launch, ids, close = plan(handle, workspace, a, b.T, sa, sb, out, fast)
    try:
        if choices[shape] not in ids:
            return original(out)
        launch(choices[shape])
    finally:
        close()
    if key not in verified:
        baseline = original(None)
        verified[key] = torch.equal(out.view(torch.uint8), baseline.view(torch.uint8))
        if a.device.index == 0:
            print("[Lt check]", shape, choices[shape], verified[key])
        if not verified[key]:
            out.copy_(baseline)
    return out


@torch.library.custom_op("nanogpt::selected_lt", mutates_args=())
def _selected(
    a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, fast: bool, dt: int
) -> torch.Tensor:
    return run(a, b, sa, sb, fast, dt)


@_selected.register_fake
def _(a, b, sa, sb, fast, dt):
    return a.new_empty((a.size(0), b.size(1)), dtype=types[dt])


def selected_mm(a, b, *, scale_a, scale_b, use_fast_accum, out_dtype):
    return _selected(a, b, scale_a, scale_b, use_fast_accum, codes[out_dtype])


projection_choices = {
    (16384, 768, 384, False): 7,
    (16384, 768, 768, False): 7,
    (16384, 768, 768, True): 7,
    (32768, 768, 384, False): 6,
    (32768, 768, 768, False): 6,
    (32768, 768, 768, True): 7,
    (40960, 768, 384, False): 7,
    (40960, 768, 768, False): 3,
    (40960, 768, 768, True): 5,
    (49152, 384, 768, True): 1,
    (49152, 768, 384, False): 7,
    (49152, 768, 768, False): 5,
    (49152, 768, 768, True): 5,
}


@torch.library.custom_op("nanogpt::projection_lt", mutates_args=())
def _project(a: torch.Tensor, w: torch.Tensor, back: bool) -> torch.Tensor:
    global handle, workspace
    b = w.T if back else w
    shape = (a.size(0), b.size(0), a.size(1), back)
    if shape not in projection_choices or not w.is_contiguous() or not a.is_contiguous():
        return a @ b.T
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return a @ b.T
    if verified.get(shape) is False or (shape not in verified and torch.cuda.is_current_stream_capturing()):
        return a @ b.T
    if handle is None:
        handle = init("")
        workspace = torch.empty(64 << 20, device=a.device, dtype=torch.uint8)
    out = a.new_empty((a.size(0), b.size(0)))
    launch, ids, close = plan(handle, workspace, a, b, None, None, out, False)
    try:
        algo = projection_choices[shape]
        if algo not in ids:
            return a @ b.T
        launch(algo)
    finally:
        close()
    if shape not in verified:
        ref = a @ b.T
        verified[shape] = torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
        if a.device.index == 0:
            print("[projection check]", shape, verified[shape])
        if not verified[shape]:
            return ref
    return out


@_project.register_fake
def _(a, w, back):
    return a.new_empty((a.size(0), w.size(1 if back else 0)))


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return _project(x.flatten(0, 1), w, False).view(*x.shape[:-1], w.size(0))

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        g = dy.flatten(0, 1)
        return _project(g, w, True).view_as(x), _split_proj(g, x.flatten(0, 1))


choices.update({(24576, 12288, 768, 28, 28, 28, 1): 6})

import torch, triton
import triton.language as tl


@triton.jit
def _merge(P, O, S: tl.constexpr, D: tl.constexpr, B: tl.constexpr, LANES: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    z = tl.full((LANES, B), 0.0, tl.float32)
    for i in tl.static_range(S // LANES):
        z += tl.load(P + (i * LANES + tl.arange(0, LANES))[:, None] * D + j[None, :], eviction_policy="evict_first")
    tl.store(O + j, tl.sum(z, 0))


def compute(g, x, c):
    split, swap, b, lanes, w = c
    t, d = x.shape
    gd = g.size(1)
    a = g.view(split, t // split, gd)
    v = x.view(split, t // split, d)
    u = torch.bmm(v.mT, a, out_dtype=torch.float32) if swap else torch.bmm(a.mT, v, out_dtype=torch.float32)
    if b:
        y = torch.empty(u.shape[1:], device=x.device, dtype=torch.bfloat16)
        _merge[(gd * d // b,)](u, y, split, gd * d, b, lanes, num_warps=w)
    else:
        y = u.sum(0).to(torch.bfloat16)
    return y.T.contiguous() if swap else y


_split_choices = {
    (16384, 768): (4, 0, 1024, 1, 4),
    (32768, 768): (4, 0, 1024, 1, 4),
    (40960, 768): (4, 0, 1024, 2, 8),
    (49152, 768): (4, 0, 512, 1, 8),
}


@torch.library.custom_op("nanogpt::split_proj", mutates_args=())
def _split_proj(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    shape = (x.size(0), x.size(1))
    cfg = _split_choices.get(shape)
    if cfg is None or not g.is_contiguous() or not x.is_contiguous() or g.dtype != torch.bfloat16 or x.dtype != g.dtype:
        return g.T @ x
    key = ("splitproj", shape)
    if verified.get(key) is False or (key not in verified and torch.cuda.is_current_stream_capturing()):
        return g.T @ x
    y = compute(g, x, cfg)
    if key not in verified:
        ref = g.T @ x
        err = float((y.float() - ref.float()).norm() / ref.float().norm().clamp_min(1.0e-20))
        verified[key] = 0.0 <= err <= 0.005
        print("[split check]", g.device.index, shape, err, verified[key])
        if not verified[key]:
            return ref
    return y


@_split_proj.register_fake
def _(g, x):
    return g.new_empty((g.size(1), x.size(1)))


long_handle = long_work = None
long_verified = set()
long_cfg = {
    (1152, 768, 32768, 28, 28, 14, 0): (0, 2),
    (1152, 768, 40960, 28, 28, 14, 0): (0, 0),
    (1152, 768, 49152, 28, 28, 14, 0): (0, 0),
    (1536, 768, 49152, 28, 28, 14, 0): (1, 0),
}

choices.update({
    (16384, 1024, 512, 28, 28, 14, 1): 2,
    (16384, 768, 512, 28, 28, 14, 1): 6,
    (16384, 1536, 512, 28, 28, 14, 1): 0,
    (16384, 512, 512, 28, 28, 14, 1): 1,
    (16384, 512, 2048, 28, 28, 14, 1): 1,
    (16384, 50304, 512, 28, 28, 28, 1): 5,
    (32768, 1024, 512, 28, 28, 14, 1): 6,
    (32768, 768, 512, 28, 28, 14, 1): 5,
    (32768, 1536, 512, 28, 28, 14, 1): 5,
    (32768, 512, 512, 28, 28, 14, 1): 3,
    (32768, 512, 2048, 28, 28, 14, 1): 2,
    (32768, 50304, 512, 28, 28, 28, 1): 6,
    (40960, 1024, 512, 28, 28, 14, 1): 6,
    (40960, 768, 512, 28, 28, 14, 1): 7,
    (40960, 1536, 512, 28, 28, 14, 1): 7,
    (40960, 512, 512, 28, 28, 14, 1): 2,
    (40960, 512, 2048, 28, 28, 14, 1): 2,
    (40960, 50304, 512, 28, 28, 28, 1): 6,
    (49152, 1024, 512, 28, 28, 14, 1): 6,
    (49152, 768, 512, 28, 28, 14, 1): 7,
    (49152, 1536, 512, 28, 28, 14, 1): 3,
    (49152, 512, 512, 28, 28, 14, 1): 6,
    (49152, 512, 2048, 28, 28, 14, 1): 4,
    (49152, 50304, 512, 28, 28, 28, 1): 6,
})


# mog-v3: 512/256-wide H100 cuBLASLt heuristic IDs (100% torch.equal verified on H100)
projection_choices.update({
    (16384, 512, 512, False): 2,
    (16384, 512, 512, True): 2,
    (16384, 256, 512, True): 1,
    (32768, 512, 512, False): 3,
    (32768, 512, 512, True): 3,
    (32768, 512, 256, False): 3,
    (40960, 512, 512, False): 2,
    (40960, 512, 512, True): 2,
    (40960, 512, 256, False): 2,
    (49152, 512, 512, False): 5,
    (49152, 512, 512, True): 5,
    (49152, 512, 256, False): 6,
    (49152, 256, 512, True): 3,
})

_split_choices.update({
    (32768, 512): (4, 0, 1024, 2, 8),
    (32768, 256): (4, 0, 1024, 1, 4),
    (40960, 256): (8, 0, 1024, 2, 8),
    (49152, 512): (8, 0, 1024, 2, 8),
    (49152, 256): (8, 0, 1024, 2, 8),
})

choices.update({
    # qkv_rope & mlp FP8 fast=0 (wgrad & dgrad)
    (512, 512, 16384, 28, 28, 14, 0): 2,
    (16384, 512, 512, 28, 28, 14, 0): 0,
    (768, 512, 16384, 28, 28, 14, 0): 6,
    (2048, 512, 16384, 29, 28, 14, 0): 1,
    (512, 512, 32768, 28, 28, 14, 0): 1,
    (32768, 512, 512, 28, 28, 14, 0): 7,
    (768, 512, 32768, 28, 28, 14, 0): 7,
    (1024, 512, 32768, 28, 28, 14, 0): 2,
    (1536, 512, 32768, 28, 28, 14, 0): 0,
    (2048, 512, 32768, 28, 29, 14, 0): 0,
    (2048, 512, 32768, 29, 28, 14, 0): 0,
    (512, 512, 40960, 28, 28, 14, 0): 7,
    (768, 512, 40960, 28, 28, 14, 0): 6,
    (40960, 512, 768, 28, 28, 14, 0): 4,
    (1024, 512, 40960, 28, 28, 14, 0): 0,
    (1536, 512, 40960, 28, 28, 14, 0): 2,
    (2048, 512, 40960, 28, 29, 14, 0): 0,
    (2048, 512, 40960, 29, 28, 14, 0): 0,
    (512, 512, 49152, 28, 28, 14, 0): 4,
    (768, 512, 49152, 28, 28, 14, 0): 0,
    (1024, 512, 49152, 28, 28, 14, 0): 6,
    (49152, 512, 1024, 28, 28, 14, 0): 4,
    (1536, 512, 49152, 28, 28, 14, 0): 1,
    (2048, 512, 49152, 28, 29, 14, 0): 0,
    (2048, 512, 49152, 29, 28, 14, 0): 0,
    (49152, 512, 2048, 29, 28, 14, 0): 1,
    # Stage 0 dW, stratified Stage 2 logits, and the full-vocabulary taper dX.
    # run() checks each choice byte-for-byte and falls back before capture.
    (512, 10240, 16384, 28, 29, 14, 0): 1,
    (24576, 12288, 512, 28, 28, 28, 1): 6,
    (40960, 512, 50304, 29, 28, 14, 0): 0,
    # sampled_head wg (fp32) & forward logits (e4m3fn)
    (10240, 512, 4096, 29, 28, 0, 0): 0,
    (50304, 512, 12288, 29, 28, 0, 0): 1,
    (16384, 10240, 512, 28, 28, 28, 1): 6,
    (32768, 10240, 512, 28, 28, 28, 1): 3,
    (32768, 14336, 512, 28, 28, 28, 1): 7,
    (32768, 24576, 512, 28, 28, 28, 1): 6,
    (40960, 14336, 512, 28, 28, 28, 1): 6,
    (40960, 24576, 512, 28, 28, 28, 1): 6,
    (49152, 14336, 512, 28, 28, 28, 1): 6,
    (49152, 24576, 512, 28, 28, 28, 1): 6,
})


# mog-v4: 17 verified err=0.00000 wgrad fast=0 wins (swap=0 works with out=bank_grad too!)
_v4_long = {
    (512, 512, 32768, 28, 28, 14, 0): (0, 0),
    (768, 512, 32768, 28, 28, 14, 0): (0, 7),
    (1024, 512, 32768, 28, 28, 14, 0): (0, 2),
    (1536, 512, 32768, 28, 28, 14, 0): (0, 0),
    (2048, 512, 32768, 29, 28, 14, 0): (0, 0),
    (512, 512, 40960, 28, 28, 14, 0): (0, 1),
    (768, 512, 40960, 28, 28, 14, 0): (0, 6),
    (1024, 512, 40960, 28, 28, 14, 0): (0, 0),
    (1536, 512, 40960, 28, 28, 14, 0): (0, 2),
    (2048, 512, 40960, 28, 29, 14, 0): (0, 0),
    (2048, 512, 40960, 29, 28, 14, 0): (0, 0),
    (512, 512, 49152, 28, 28, 14, 0): (0, 0),
    (768, 512, 49152, 28, 28, 14, 0): (0, 4),
    (1024, 512, 49152, 28, 28, 14, 0): (0, 0),
    (1536, 512, 49152, 28, 28, 14, 0): (0, 0),
    (2048, 512, 49152, 28, 29, 14, 0): (0, 0),
    (2048, 512, 49152, 29, 28, 14, 0): (0, 0),
}
long_cfg.update(_v4_long)
for _k in _v4_long:
    choices.pop(_k, None)
