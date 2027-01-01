"""
Post-Run-12 Isolated Hopper Kernel Roofline Benchmark (`scripts/bench_kernels_h100.py`).
Runs strictly AFTER the 12 official sign-off runs (~25s = ~$0.25 on 8x H100 node GPU 0) to capture
bottom-up kernel timings on the EXACT sign-off H100 SXM5 silicon & pinned FA3 binary:
  - Pinned `devenpzak/flash-attn3-12864` varlen fwd+bwd: head_dim=128 vs 64 across real ws {384,640,896,1408,3456}
  - `shifted_rope.HeadTransform` fwd+bwd: (128, k=8/2/0) vs (64, k=0, BLOCK=32)
  - `fp8_qkv_forward` (3072,1024) vs (1536,1024) vs BF16 `F.linear` (1536,1024)
  - 2R reverse V-shift Python `torch.cat` fwd+bwd (1 layer)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

def _resolve_code_dirs(cli_code_dir: str | None) -> list[Path]:
    here = Path(__file__).resolve()
    candidates = []
    if cli_code_dir:
        candidates.append(Path(cli_code_dir).resolve())
    candidates.extend([
        here.parent.parent / "upstream_pr463_candB",
        here.parent.parent,
        here.parents[4] if len(here.parents) > 4 else here.parent,
    ])
    cand_dir = next((p for p in candidates if (p / "shifted_rope.py").exists()), None)
    if cand_dir is None:
        raise FileNotFoundError("Could not locate shifted_rope.py; pass --code-dir PATH")
    dirs = [cand_dir]
    for fallback in (here.parents[4] if len(here.parents) > 4 else here.parent, (here.parents[4] / "upstream_pr463_base") if len(here.parents) > 4 else here.parent, here.parent.parent / "upstream_pr463_base", cand_dir.parent / "upstream_pr463_base"):
        if fallback.exists() and (fallback / "shape_aware_fp8_mlp.py").exists() and fallback not in dirs:
            dirs.append(fallback)
    return dirs


def time_cuda(fn, warm: int = 8, iters: int = 25) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=str, default="checks/kernel_roofline_h100.json")
    ap.add_argument("--code-dir", type=str, default="", help="Directory containing shifted_rope.py (and optionally shape_aware_fp8_mlp.py)")
    cli = ap.parse_args()

    for d in reversed(_resolve_code_dirs(cli.code_dir or None)):
        sys.path.insert(0, str(d))
    import shifted_rope  # noqa: E402
    from shape_aware_fp8_mlp import fp8_qkv_forward  # noqa: E402

    from kernels import get_kernel
    fa3 = get_kernel("devenpzak/flash-attn3-12864", revision="64c1e6d1f2780e7931839f41426ddcdb564a7cb9", trust_remote_code=True)
    fa3_fn = fa3.flash_attn_interface.flash_attn_varlen_func

    T = 65536
    ends = torch.linspace(0, T, steps=101, dtype=torch.int32)
    cu = torch.full((160,), T, dtype=torch.int32, device="cuda")
    cu[:101] = ends.to("cuda")
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "T": T, "fa3": [], "head_transform": [], "qkv": [], "v_shift": {}}

    print(f"=== ISOLATED KERNEL ROOFLINE ({out['gpu']}, PyTorch {out['torch']}, T={T}) ===", flush=True)
    for ws in (384, 640, 896, 1408, 3456):
        row = {"ws": ws}
        for D, sc in ((128, 0.1), (64, 0.1 * math.sqrt(2.0))):
            q = torch.randn(T, 8, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(T, 8, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(T, 8, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn(T, 8, D, device="cuda", dtype=torch.bfloat16)
            def step_fa3():
                q.grad = k.grad = v.grad = None
                y = fa3_fn(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=4096, max_seqlen_k=4096, causal=True, softmax_scale=sc, window_size=(ws, 0))
                y.backward(dy)
            row[f"d{D}_ms"] = round(time_cuda(step_fa3), 4)
        row["d64_vs_d128_pct"] = round(100.0 * (row["d64_ms"] / row["d128_ms"] - 1.0), 2)
        out["fa3"].append(row)
        print(f"  FA3 ws={ws:4d}: d128={row['d128_ms']:.3f} ms | d64={row['d64_ms']:.3f} ms ({row['d64_vs_d128_pct']:+.2f}%)", flush=True)

    for D, ksh in ((128, 8), (128, 2), (128, 0), (64, 0)):
        x = torch.randn(1, T, 3 * 8 * D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cos = torch.randn(T, D // 2, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn(T, D // 2, device="cuda", dtype=torch.bfloat16)
        gq = torch.randn(1, T, 8, D, device="cuda", dtype=torch.bfloat16)
        gk = torch.randn(1, T, 8, D, device="cuda", dtype=torch.bfloat16)
        gv = torch.randn(1, T, 8, D, device="cuda", dtype=torch.bfloat16)
        def step_ht():
            x.grad = None
            q, k, v = shifted_rope.HeadTransform.apply(x, cos, sin, ksh, D)
            torch.autograd.backward((q, k, v), (gq, gk, gv))
        ms = round(time_cuda(step_ht), 4)
        out["head_transform"].append({"D": D, "k_shift_heads": ksh, "ms": ms})
        print(f"  HeadTransform D={D:3d} ksh={ksh}: {ms:.3f} ms", flush=True)

    x_in = torch.randn(1, T, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for label, out_dim, use_fp8 in (("wide_3072_fp8", 3072, True), ("narrow_1536_fp8", 1536, True), ("narrow_1536_bf16", 1536, False)):
        w = torch.randn(out_dim, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(1, T, out_dim, device="cuda", dtype=torch.bfloat16)
        def step_qkv():
            x_in.grad = w.grad = None
            y = fp8_qkv_forward(x_in, w) if use_fp8 else F.linear(x_in, w)
            y.backward(dy)
        ms = round(time_cuda(step_qkv), 4)
        out["qkv"].append({"label": label, "ms": ms})
        print(f"  QKV {label:18s}: {ms:.3f} ms", flush=True)

    v_in = torch.randn(1, T, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dv = torch.randn_like(v_in)
    def step_vshift():
        v_in.grad = None
        vs = v_in[:, :, 2:4, :]
        vs_sh = torch.cat((vs[:, :1], vs[:, :-1]), dim=1)
        vo = torch.cat((v_in[:, :, :2, :], vs_sh, v_in[:, :, 4:, :]), dim=-2)
        vo.backward(dv)
    vs_ms = round(time_cuda(step_vshift), 4)
    out["v_shift"] = {"single_layer_ms": vs_ms, "four_layers_ms": round(4 * vs_ms, 4)}
    print(f"  2R V-shift (eager): 1L={vs_ms:.3f} ms | 4L={4*vs_ms:.3f} ms", flush=True)

    p = Path(cli.json_out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
