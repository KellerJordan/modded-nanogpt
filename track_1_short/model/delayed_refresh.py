import torch, triton
import triton.language as tl


@triton.jit
def _delay(A, S, i, valid, gain: tl.constexpr, floor: tl.constexpr):
    x = tl.load(A + i, valid, 0.0)
    old = tl.load(S + i, valid, 0.0)
    finite = (x > 0.0) & (x < float("inf"))
    value = tl.maximum(tl.minimum(x, 1.0e12) * gain, floor)
    tl.store(S + i, tl.where(finite, value, old), valid)
    tl.store(A + i, 0.0, valid)


@triton.jit
def _refresh(
    A0,
    S0,
    A1,
    S1,
    A2,
    S2,
    A3,
    S3,
    UP,
    DOWN,
    DEQ,
    DQ,
    SRC,
    LAMBDA,
    FOLD,
    DF,
    QF,
    N: tl.constexpr,
    M: tl.constexpr,
    LAYERS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.arange(0, B)
    mask = i < N
    _delay(A0, S0, i, mask, 1.03 / 448.0, 1.0e-6)
    _delay(A1, S1, i, mask, 1.25 / 57344.0, 1.0e-12)
    _delay(A2, S2, i, i < M, 1.03 / 448.0, 1.0e-6)
    _delay(A3, S3, i, i < M, 1.25 / 57344.0, 1.0e-12)
    j = tl.load(SRC + i, mask, LAYERS)
    p = tl.load(LAMBDA + 2 * j + 1, mask & (j < LAYERS), 1.0).to(tl.bfloat16).to(tl.float32)
    u = tl.load(UP + i, mask, 0.0)
    d = tl.load(DOWN + i, mask, 0.0)
    q = d * (1.0 / 64.0)
    tl.store(DEQ + i, u * (1.0 / 16.0), mask)
    tl.store(DQ + i, q, mask)
    tl.store(FOLD + i, p, mask)
    tl.store(DF + i, d * p, mask)
    tl.store(QF + i, q * p, mask)


def refresh(model, block=8):
    args = [
        getattr(model, "_" + k + "_" + v)
        for k in ("mlp_post", "mlp_dpre", "moe_post", "moe_dpre")
        for v in ("amax", "scales")
    ]
    n = args[0].numel()
    m = args[4].numel()
    assert max(n, m) <= block and all(
        a.is_contiguous() and a.numel() == (n if i < 4 else m) for i, a in enumerate(args)
    )
    assert model.post_lambdas.is_contiguous() and model.post_lambdas.shape[1] == 2
    _refresh[(1,)](
        *args,
        model._mlp_up_scales,
        model._mlp_down_scales,
        model._mlp_up_dequant,
        model._mlp_dq_bwd,
        model._mlp_fold_src,
        model.post_lambdas,
        model._mlp_fold_p,
        model._mlp_down_scales_folded,
        model._mlp_dq_bwd_folded,
        n,
        m,
        model.post_lambdas.size(0),
        block,
        num_warps=1,
    )
