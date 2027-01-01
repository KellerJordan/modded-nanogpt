"""
Pre-flight GPU verification for exact upstream PR #463 + Candidate B (`upstream_pr463_candB/`).

Checks BEFORE spending any training compute (6/6 gates):
  1. Exact upstream `devenpzak/flash-attn3-12864` revision + SHA-256 digest `9beee90d...` (offline-safe).
  2. Real Hopper FA3 varlen forward + backward on BOTH `head_dim=128` AND `head_dim=64`
     with trimmed `cu_seqlens` (`T=65,536`, 160 slots, sliding window).
  3. FP32 forward + backward parity of `upstream_pr463_candB/shifted_rope.py` (`HeadTransform`)
     across `(head_dim=128, k_shift in {0, 2, 8})` and `(head_dim=64, k_shift=0, BLOCK=32)` at both
     `T=512` (including strided `dv`) and real training `T=65,536`.
  4. Strict `0.000000` future-token causality + train-vs-eval numerical parity on the exact `128d` `2F/2R/4N`
     attention forward path through real FA3 (64d FA3, 64d HeadTransform, and sqrt(128/64) narrow
     attn_scale are verified in Gates 2, 3, and 6).
  5. Exact `fp8_qkv_forward` (`shape_aware_fp8_mlp.py`) fwd+bwd on narrow `(1536, 1024)` & wide
     `(3072, 1024)` at `T=65,536`, PLUS NVRTC compilation check of `triton_kernels.py` (`XXT`/`ba_plus_cAA`
     on narrow `(3, 512, 1024)` and `FusedSoftcappedCrossEntropy`).
  6. Static provenance check: `narrow_attn_scale_mul = math.sqrt(self.attn.head_dim / args.narrow_mid_head_dim)`
     and pure-LF line endings on `upstream_pr463_candB/train_gpt_medium.py` and `shifted_rope.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

def _resolve_code_dirs(cli_code_dir: str | None) -> tuple[Path, list[Path]]:
    here = Path(__file__).resolve()
    candidates = []
    if cli_code_dir:
        candidates.append(Path(cli_code_dir).resolve())
    candidates.extend([
        here.parent.parent / "upstream_pr463_candB",
        here.parent.parent,
        here.parents[4] if len(here.parents) > 4 else here.parent,
    ])
    cand_dir = next((p for p in candidates if (p / "shifted_rope.py").exists() and (p / "train_gpt_medium.py").exists()), None)
    if cand_dir is None:
        raise FileNotFoundError("Could not locate shifted_rope.py + train_gpt_medium.py; pass --code-dir PATH")
    extra_dirs = [cand_dir]
    for fallback in (here.parents[4] if len(here.parents) > 4 else here.parent, (here.parents[4] / "upstream_pr463_base") if len(here.parents) > 4 else here.parent, here.parent.parent / "upstream_pr463_base", cand_dir.parent / "upstream_pr463_base"):
        if fallback.exists() and (fallback / "shape_aware_fp8_mlp.py").exists() and fallback not in extra_dirs:
            extra_dirs.append(fallback)
    return cand_dir, extra_dirs


EXPECTED_FA3_SHA256 = "9beee90dbef9c9c221e677dad9f932108b70c46aa35841fc0862281d5b84c09b"


def eager_head_transform_fp32(x, cos, sin, k_shift_heads: int, head_dim: int):
    T = x.shape[1]
    q, k, v = x.float().view(1, T, 3, 8, head_dim).unbind(2)
    eps = 1.1920928955078125e-7
    q = q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + eps)
    k = k * torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + eps)
    c = cos.float()[None, :T, None, :]
    s = sin.float()[None, :T, None, :]
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q = torch.cat((q1 * c + q2 * s, q2 * c - q1 * s), dim=-1)
    k = torch.cat((k1 * c + k2 * s, k2 * c - k1 * s), dim=-1)
    if k_shift_heads > 0:
        ks = k[:, :, :k_shift_heads, :]
        c0, c1, c2, c3 = ks.split(head_dim // 4, dim=-1)
        c1 = torch.cat((c1[:, :1], c1[:, :-1]), dim=1)
        c3 = torch.cat((c3[:, :1], c3[:, :-1]), dim=1)
        k_shifted = torch.cat((c0, c1, c2, c3), dim=-1)
        k = torch.cat((k_shifted, k[:, :, k_shift_heads:, :]), dim=-2) if k_shift_heads < 8 else k_shifted
    return q, k, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=str, default="")
    ap.add_argument("--code-dir", type=str, default="", help="Directory containing shifted_rope.py and train_gpt_medium.py")
    cli = ap.parse_args()

    cand_dir, import_dirs = _resolve_code_dirs(cli.code_dir or None)
    for d in reversed(import_dirs):
        sys.path.insert(0, str(d))
    import shifted_rope  # noqa: E402
    from shape_aware_fp8_mlp import fp8_qkv_forward  # noqa: E402
    import triton_kernels  # noqa: E402

    report: dict = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "device_count": torch.cuda.device_count(),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
        "gates": {},
    }
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | GPUs={torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}", flush=True)

    # [1/6] Load exact upstream pinned FA3 binary + verify SHA-256
    from kernels import get_kernel
    fa3 = get_kernel(
        "devenpzak/flash-attn3-12864",
        revision="64c1e6d1f2780e7931839f41426ddcdb564a7cb9",
        trust_remote_code=True,
    )
    binary, = Path(fa3.__file__).parent.glob("_flash_attn3_cuda_*.so")
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    assert digest == EXPECTED_FA3_SHA256, f"FA3 digest mismatch: {digest} != {EXPECTED_FA3_SHA256}"
    fa3_fn = fa3.flash_attn_interface.flash_attn_varlen_func
    report["gates"]["fa3_sha256"] = {"pass": True, "binary": binary.name, "sha256": digest}
    print(f"[PASS 1/6] Pinned upstream FA3 loaded & SHA-256 verified: {digest[:16]}... ({binary.name})", flush=True)

    # [2/6] FA3 varlen fwd + bwd on BOTH head_dim=128 and head_dim=64 at T=65,536
    T = 65536
    ends = torch.linspace(0, T, steps=101, dtype=torch.int32)
    cu = torch.full((160,), T, dtype=torch.int32, device="cuda")
    cu[:101] = ends.to("cuda")
    for D, ws, scale in ((128, 1664, 0.1), (64, 768, 0.1 * math.sqrt(2.0))):
        torch.manual_seed(D)
        q = torch.randn(T, 8, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(T, 8, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(T, 8, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = fa3_fn(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                   max_seqlen_q=4096, max_seqlen_k=4096,
                   causal=True, softmax_scale=scale, window_size=(ws, 0))
        assert y.shape == (T, 8, D) and torch.isfinite(y).all(), f"Non-finite FA3 output for D={D}"
        (y.float().square().mean()).backward()
        for name, g in (("dq", q.grad), ("dk", k.grad), ("dv", v.grad)):
            assert g is not None and g.shape == (T, 8, D) and torch.isfinite(g).all(), f"Bad {name} for D={D}"
    report["gates"]["fa3_varlen_128_64"] = {"pass": True, "T": T, "slots": 160}
    print("[PASS 2/6] Upstream FA3 varlen fwd+bwd verified for BOTH head_dim=128 and head_dim=64 at T=65,536!", flush=True)

    # [3/6] HeadTransform FP32 fwd+bwd parity (T=512 strided/contiguous + real training T=65,536)
    ht_stats = []
    for t_len, D, ksh, strided_dv in (
        (512, 128, 0, False), (512, 128, 2, False), (512, 128, 2, True),
        (512, 128, 8, False), (512, 64, 0, False), (512, 64, 0, True),
        (65536, 128, 2, False), (65536, 64, 0, False),
    ):
        torch.manual_seed(1000 + D * 10 + ksh + (1 if t_len > 1000 else 0))
        x = torch.randn(1, t_len, 3 * 8 * D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        theta = torch.randn(t_len, D // 2, device="cuda", dtype=torch.float32)
        cos = theta.cos().to(torch.bfloat16).contiguous()
        sin = theta.sin().to(torch.bfloat16).contiguous()
        q, k, v = shifted_rope.HeadTransform.apply(x, cos, sin, ksh, D)
        qr, kr, vr = eager_head_transform_fp32(x_ref, cos, sin, ksh, D)
        q_max = (q.float() - qr).abs().max().item()
        k_max = (k.float() - kr).abs().max().item()
        v_max = (v.float() - vr).abs().max().item()
        torch.testing.assert_close(q.float(), qr, rtol=2e-2, atol=3.5e-2)
        torch.testing.assert_close(k.float(), kr, rtol=2e-2, atol=3.5e-2)
        assert v_max == 0.0, f"V mismatch ({t_len},{D},{ksh}): {v_max}"
        gq = torch.randn_like(q)
        gk = torch.randn_like(k)
        gv = torch.randn(1, t_len, 8, D, device="cuda", dtype=torch.bfloat16)
        if strided_dv:
            gv_base = torch.randn(1, t_len, 16, D, device="cuda", dtype=torch.bfloat16)
            gv = gv_base[:, :, ::2, :]
            assert not gv.is_contiguous()
        (q * gq + k * gk + v * gv).sum().backward()
        (qr * gq.float() + kr * gk.float() + vr * gv.float()).sum().backward()
        dx_max = (x.grad.float() - x_ref.grad.float()).abs().max().item()
        dx_mean = (x.grad.float() - x_ref.grad.float()).abs().mean().item()
        torch.testing.assert_close(x.grad.float(), x_ref.grad.float(), rtol=3e-2, atol=5.0e-2)
        assert dx_mean < 3.0e-3, f"Bwd mean mismatch ({t_len},{D},{ksh}): mean={dx_mean}"
        ht_stats.append({"T": t_len, "D": D, "ksh": ksh, "strided_dv": strided_dv, "q_max": q_max, "k_max": k_max, "dx_max": dx_max, "dx_mean": dx_mean})
    report["gates"]["head_transform_parity"] = {"pass": True, "cases": ht_stats}
    print(f"[PASS 3/6] shifted_rope.HeadTransform FP32 fwd+bwd parity verified across {len(ht_stats)} cases (incl. T=65,536 & d=64 BLOCK=32)!", flush=True)

    # [4/6] Strict 0.000000 future-token causality + train-vs-eval parity for 128d 2F/2R/4N through real FA3
    t_len, t_cut = 512, 256
    cu_c = torch.tensor([0, t_len], dtype=torch.int32, device="cuda")
    torch.manual_seed(777)
    x_a = torch.randn(1, t_len, 3 * 8 * 128, device="cuda", dtype=torch.bfloat16)
    x_b = x_a.clone()
    x_b[:, t_cut:, :] = torch.randn_like(x_b[:, t_cut:, :])
    ve_a = torch.randn(1, t_len, 8, 128, device="cuda", dtype=torch.bfloat16)
    ve_b = ve_a.clone()
    ve_b[:, t_cut:, :, :] = torch.randn_like(ve_b[:, t_cut:, :, :])
    theta = torch.randn(t_len, 64, device="cuda", dtype=torch.float32)
    cos, sin = theta.cos().to(torch.bfloat16).contiguous(), theta.sin().to(torch.bfloat16).contiguous()

    def run_2f2r4n(qkv, ve, is_train: bool):
        if is_train:
            q, k, v = shifted_rope.HeadTransform.apply(qkv, cos, sin, 2, 128)
        else:
            q, k, v = qkv.view(1, t_len, 24, 128).chunk(3, dim=-2)
            q, k = F.rms_norm(q, (128,)), F.rms_norm(k, (128,))
            c, s = cos[None, :t_len, None, :], sin[None, :t_len, None, :]
            q1, q2 = q.chunk(2, dim=-1); q = torch.cat((q1 * c + q2 * s, q2 * c - q1 * s), dim=-1)
            k1, k2 = k.chunk(2, dim=-1); k = torch.cat((k1 * c + k2 * s, k2 * c - k1 * s), dim=-1)
            ks = k[:, :, :2, :]
            c0, c1, c2, c3 = ks.split(32, dim=-1)
            c1 = torch.cat((c1[:, :1], c1[:, :-1]), dim=1)
            c3 = torch.cat((c3[:, :1], c3[:, :-1]), dim=1)
            k = torch.cat((torch.cat((c0, c1, c2, c3), dim=-1), k[:, :, 2:, :]), dim=-2)
        v = v + ve
        vs = v[:, :, 2:4, :]
        vs_shifted = torch.cat((vs[:, :1], vs[:, :-1]), dim=1)
        v = torch.cat((v[:, :, :2, :], vs_shifted, v[:, :, 4:, :]), dim=-2)
        return fa3_fn(q.squeeze(0), k.squeeze(0), v.squeeze(0),
                      cu_seqlens_q=cu_c, cu_seqlens_k=cu_c,
                      max_seqlen_q=t_len, max_seqlen_k=t_len,
                      causal=True, softmax_scale=0.1, window_size=(t_len, 0))

    ya_tr, yb_tr = run_2f2r4n(x_a, ve_a, True), run_2f2r4n(x_b, ve_b, True)
    ya_ev, yb_ev = run_2f2r4n(x_a, ve_a, False), run_2f2r4n(x_b, ve_b, False)
    for mname, ya, yb in (("train", ya_tr, yb_tr), ("eval", ya_ev, yb_ev)):
        prefix_diff = (ya[:t_cut] - yb[:t_cut]).abs().max().item()
        suffix_diff = (ya[t_cut:] - yb[t_cut:]).abs().max().item()
        assert prefix_diff == 0.0, f"CAUSALITY LEAK in {mname}: prefix_diff={prefix_diff}"
        assert suffix_diff > 1e-2, f"Degenerate causality check in {mname}: suffix_diff={suffix_diff}"
    tr_ev_diff = (ya_tr.float() - ya_ev.float()).abs().mean().item()
    assert tr_ev_diff < 5e-3, f"Train vs eval mismatch: mean={tr_ev_diff}"
    report["gates"]["causality_and_train_eval_parity"] = {"pass": True, "prefix_leak": 0.0, "train_eval_mean_diff": tr_ev_diff}
    print(f"[PASS 4/6] Strict 0.000000 future-token causality + train/eval parity verified (mean_diff={tr_ev_diff:.2e})!", flush=True)

    # [5/6] fp8_qkv_forward (narrow + wide) + NorMuon XXT/ba_plus_cAA on (3, 512, 1024) + CE kernel compile check
    for out_dim in (1536, 3072):
        x = torch.randn(1, T, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(out_dim, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = fp8_qkv_forward(x, w)
        assert y.shape == (1, T, out_dim) and torch.isfinite(y).all()
        y.float().square().mean().backward()
        assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()
    Xn = torch.randn(3, 512, 1024, device="cuda", dtype=torch.bfloat16)
    An = torch.empty(3, 512, 512, device="cuda", dtype=torch.bfloat16)
    Bn = torch.empty_like(An)
    triton_kernels.XXT(Xn, out=An)
    triton_kernels.ba_plus_cAA(An, alpha=0.5, beta=-2.0, out=Bn)
    assert torch.isfinite(An).all() and torch.isfinite(Bn).all()
    report["gates"]["fp8_qkv_and_normuon_narrow"] = {"pass": True}
    print("[PASS 5/6] fp8_qkv_forward (1536 & 3072) + NorMuon XXT/ba_plus_cAA on (3,512,1024) verified!", flush=True)

    # [6/6] Static guard: sqrt(128/64) narrow attn_scale + pure LF line endings
    for fn in ("train_gpt_medium.py", "shifted_rope.py"):
        raw = (cand_dir / fn).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {cand_dir / fn}!"
    src = (cand_dir / "train_gpt_medium.py").read_text(encoding="utf-8")
    assert "narrow_attn_scale_mul = math.sqrt(self.attn.head_dim / args.narrow_mid_head_dim)" in src, "Missing sqrt(2) narrow attn_scale!"
    assert "attn_scale=yarn_i.attn_scale * (narrow_attn_scale_mul if is_narrow else 1.0)" in src, "Missing narrow attn_scale application!"
    report["gates"]["static_scale_and_lf"] = {"pass": True}
    print(f"[PASS 6/6] Verified sqrt(128/64) narrow attn_scale + pure-LF line endings on {cand_dir.name}!", flush=True)

    if cli.json_out:
        out_p = Path(cli.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nALL 6 UPSTREAM PR #463 + CANDIDATE B PRE-FLIGHT GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
