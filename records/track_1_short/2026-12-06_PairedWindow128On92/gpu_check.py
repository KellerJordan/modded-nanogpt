"""GPU check of the paired layers' capped FA3 window on every GPU of the node, before any timed run.

    python records/track_1_short/2026-12-06_PairedWindow128On92/gpu_check.py     (from the repository root)

PAIRED_REACH=128 hands FA3 a left window of 256 doubled positions on layers 0, 2, 5 (model/gpt.py). This runs the
record's pinned FA3 (flash_attn_varlen_func, as model/attention.py calls it) at the paired layers' shapes (3 head pairs,
q/k 64 wide, v 128 wide, bf16, two documents in a varlen pack of doubled positions) and checks, per GPU:
1. forward output and dq, dk, dv match an fp32 reference with the mask "same document, causal, q - k <= 256";
2. the output is far from the uncapped window's (768): the cap is applied, not ignored.
Exits non-zero on any mismatch: do not start a run then.
"""
import os
import sys

sys.path[0] = os.getcwd()  # the repository root, not this folder (its files must not shadow the stdlib)
import torch

from track_1_short.config import PAIRED_REACH, TRAINING_STAGES, BLOCK_SIZE, paired_window_tokens
from track_1_short.model.attention import flash_attn_interface

HEADS, QK_DIM, V_DIM, SCALE = 3, 64, 128, 0.12
DOC_LENS = (1536, 2560)  # doubled positions (two documents of 768 and 1280 tokens)


def reference(q, k, v, doc, window):
    """fp32 attention with the mask the record's FA3 call means: same document, causal, q - k <= window."""
    n = q.size(0)
    pos = torch.arange(n, device=q.device)
    mask = (doc[:, None] == doc[None, :]) & (pos[:, None] >= pos[None, :]) & (pos[:, None] - pos[None, :] <= window)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * SCALE
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float())


def fa3(q, k, v, cu, max_len, window):
    return flash_attn_interface.flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len,
                                                       max_seqlen_k=max_len, causal=True, softmax_scale=SCALE,
                                                       window_size=(window, 0))


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def check(device, window, record_window) -> str | None:
    gen = torch.Generator(device=device).manual_seed(0)
    n = sum(DOC_LENS)
    q, k = (torch.randn(n, HEADS, QK_DIM, device=device, generator=gen, dtype=torch.bfloat16) for _ in range(2))
    v = torch.randn(n, HEADS, V_DIM, device=device, generator=gen, dtype=torch.bfloat16)
    dout = torch.randn(n, HEADS, V_DIM, device=device, generator=gen, dtype=torch.bfloat16)
    cu = torch.tensor([0, DOC_LENS[0], n], device=device, dtype=torch.int32)
    doc = torch.repeat_interleave(torch.arange(2, device=device), torch.tensor(DOC_LENS, device=device))

    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    out = fa3(*leaves, cu, max(DOC_LENS), window)
    out.backward(dout)
    ref_leaves = [t.float().clone().requires_grad_() for t in (q, k, v)]
    ref = reference(*ref_leaves, doc, window)
    ref.backward(dout.float())
    errors = {"out": rel(out, ref)} | {f"d{name}": rel(a.grad, b.grad)
                                       for name, a, b in zip("qkv", leaves, ref_leaves)}
    with torch.no_grad():
        apart = rel(out, reference(q, k, v, doc, record_window))
    bad = [f"{name} rel err {err:.2e}" for name, err in errors.items() if err > 2e-2]
    if apart < 0.1:
        bad.append(f"capped output within {apart:.2e} of the record window's: the cap had no effect")
    print(f"  window {window}: " + ", ".join(f"{name} {err:.1e}" for name, err in errors.items())
          + f"; vs record window {record_window}: {apart:.2f} apart")
    return "; ".join(bad) or None


def main() -> int:
    assert PAIRED_REACH > 0, "PAIRED_REACH=0: nothing to check"
    record_window = TRAINING_STAGES[-1].window_sizes[0] * BLOCK_SIZE  # the final validation's ws_short
    window = paired_window_tokens(record_window)
    failures = 0
    for index in range(torch.cuda.device_count()):
        torch.cuda.set_device(index)
        problem = check(torch.device("cuda", index), window, record_window)
        failures += problem is not None
        print(f"GPU {index} ({torch.cuda.get_device_name(index)}): PAIRED_REACH={PAIRED_REACH} FA3 window {window} "
              f"{'ok' if problem is None else 'MISMATCH: ' + problem}")
    print(f"GPU CHECK {'PASSED' if failures == 0 else 'FAILED'} on {torch.cuda.device_count()} GPUs")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
