"""Track 3 experiment based on PR #420 by zhangguanwei and the local EmbedEig port.
Full architecture and token budgets. All steps refer to optimizer updates.
At each refresh the head first moment follows the basis rotation. When
rank_memory is enabled, its variance follows the ordered spectral index.
Independent trials must start from zero. A restart is diagnostic only.
"""
import json
import hashlib
import argparse
import math
import os
import sys
import time
import types
from pathlib import Path

with open(sys.argv[0]) as f:
    code = f.read()

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW

torch.backends.cuda.enable_cudnn_sdp(False)

_ap = argparse.ArgumentParser()
_ap.add_argument("--seed", type=int, default=0)
_ap.add_argument("--stop-step", type=int, default=2290)
_ap.add_argument("--train-steps", type=int, default=2578)
_ap.add_argument("--mbs", type=int, default=0, help="0 = auto by VRAM (8 for <=28GB, 32 for <=48GB, 64 for >48GB)")
_ap.add_argument("--val-every", type=int, default=125)
_ap.add_argument("--val-batches", type=int, default=0, help="0 = full official 10,485,760 val tokens")
_ap.add_argument("--save-ckpt-at", type=str, default="", help="Comma-separated steps to save full resumable checkpoint")
_ap.add_argument("--resume-ckpt", type=str, default="", help="Path to checkpoint to resume from")
_ap.add_argument("--ckpt-dir", type=str, default="checkpoints")
_ap.add_argument("--log-dir", type=str, default="logs")
_ap.add_argument("--run-name", type=str, default="")
_ap.add_argument("--no-compile", action="store_true")
args = _ap.parse_args()

########################################
#           Hyperparameters            #
########################################

train_steps = args.train_steps
stop_step = args.stop_step
SCHEDULE_STOP = 2290
RECIPE = "headmd_lookahead2290"
SCRIPT_HASH = hashlib.sha256(code.encode()).hexdigest()
if stop_step != 2290 or train_steps != 2578 or args.val_every != 125 or args.val_batches != 0:
    raise ValueError("This recipe fixes its stopping time, schedule and full validation")
if args.mbs < 0 or args.seed < 0:
    raise ValueError("Negative seed or microbatch")
if int(os.environ.get('WORLD_SIZE', '1')) > 1 and (args.save_ckpt_at or args.resume_ckpt):
    raise ValueError("Only single GPU runs support checkpoints")

LR = 0.03
WARMUP = int(0.02 * train_steps)
ELR_ETA, ELR_TAU, ELR_ALPHA, ELR_END, ELR_LEN = 0.084, 39.68455844, 0.5, 2548.37012987, 2632
ELR_DEPTH = 0.3
MU = 0.95
BMX_FAST, BMX_SLOW, BMX_W, BMX_LR_RATIO = 0.82, 0.98, 0.45, 0.55
KLS_START, KLS_BETA, KLS_DAMPING = 45, 0.9, 1e-6
SOAP_BETA, SOAP_BETA2, SOAP_EPS, SOAP_REFRESH = 0.9, 0.95, 1e-4, 10
KFAC_STRIDE, KFAC_SOAP_ALPHA, KFAC_KLS_ALPHA, KFAC_START = 4, 0.70, 0.25, 1200
COOL_CURV_BETA, SOAP_EIGH_EVERY = 0.95, 4
HEAD_MD_START, HEAD_MD_GLR_R, HEAD_MD_GLR_C = 1200, 0.020, 0.055
HEAD_KFAC_ALPHA, HEAD_POLAR_ALPHA, HEAD_EIG_EVERY_MD = 0.70, 0.75, 2
ANNEAL, ANNEAL_START, ANNEAL_FLOOR, ANNEAL_CLIP = 0.15, WARMUP, 0.3, 2.0
PRE_TAN, POST_SR, SLOW_TAN = 0.05, 0.05, 0.04
TAN_DEPTH = -0.3
TAN_COOL = 448
CAUT_TAN = 2.0
ROWFLOOR = 0.9
RADIAL = 0.5
NEU_SPLIT = 0.65
CWD = 0.035477
GLR, GAIN_BETAS = 0.055, (0.9, 0.95)
AUX_BETAS = (0.8, 0.984)
EMBED_LR, HEAD_LR, SCALAR_LR = 0.910, 0.0064 * 1.5, 0.0195 * 1.5
FP32_EMBED_FROM, HEAD_EIG_FROM = 996, 996
EMAN_LOOK, EMAN_EMA, EMAN_PREFILL, EMAN_END = 0.3, 0.99, 299, 1840
ANCHOR, ANCHOR_TAU, ANCHOR_EMA_START, ANCHOR_RAMP = 0.45, 100.0, 1780, (1840, 1940)
TAIL_START, TAIL_TAU, TAIL_MOD, TAIL_EMBED = 2060, 65.0, (0.8, 0.55, 1.0, 0.5), 0.5
REFX_STEP, REFX_GAMMA = 2110, -0.08

########################################
#        Distributed Helpers           #
########################################

USE_DDP = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
if USE_DDP:
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
    WORLD_SIZE = dist.get_world_size()
    RANK = dist.get_rank()
    assert 8 % WORLD_SIZE == 0
else:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    WORLD_SIZE = 1
    RANK = 0


def maybe_barrier():
    if USE_DDP:
        dist.barrier()


def maybe_all_reduce_sum(t: Tensor):
    if USE_DDP:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)


def maybe_all_gather(tensor_list, tensor):
    if USE_DDP:
        dist.all_gather(tensor_list, tensor)


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens


def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024, skip_steps: int = 0):
    root = os.environ.get("FINEWEB_ROOT", "")
    files = sorted(Path(root).glob(Path(filename_pattern).name)) if root else sorted(Path.cwd().glob(filename_pattern))
    assert len(files) > 0, f"no FineWeb shards matched {filename_pattern!r}"
    assert batch_size % WORLD_SIZE == 0
    local_batch_size = batch_size // WORLD_SIZE
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    skipped = 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        if skipped < skip_steps:
            pos += batch_size
            skipped += 1
            continue
        buf = tokens[pos + RANK * local_batch_size :][: local_batch_size + 1]
        inputs = buf[:-1].to(device=device, dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device=device, dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


########################################
#             Architecture             #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))


class Linear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))


class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=0.12, is_causal=True
        ).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x


class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


########################################
#              Optimizer               #
########################################

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


_CANS_INV_SQRT_COEFFS = (
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
)
_SOFTPLUS_INV_ONE = math.log(math.expm1(1.0))


def _max_eig_upper_bound(s: Tensor) -> Tensor:
    d = s.shape[-1]
    mean = s.diagonal(dim1=-2, dim2=-1).sum(-1) / d
    spread = (s.square().sum((-2, -1)) / d - mean * mean).clamp_min(0.0).sqrt()
    return torch.minimum(mean + spread * math.sqrt(max(d - 1, 1)), s.abs().sum(-1).amax(-1))


def _kls_shift(s: Tensor, damping: float) -> Tensor:
    return damping * s.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True) + 1e-30


def inv_sqrt_cans(s: Tensor, damping: float) -> Tensor:
    s = s.float().clone()
    s.diagonal(dim1=-2, dim2=-1).add_(_kls_shift(s, damping))
    bound = (_max_eig_upper_bound(s) * 1.01).clamp_min(1e-30)
    y = s / bound[:, None, None]
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        a, b = _CANS_INV_SQRT_COEFFS[0]
        z = y * b
        z.diagonal(dim1=-2, dim2=-1).add_(a)
        y = torch.baddbmm(y, y, y, beta=a, alpha=b)
        last = len(_CANS_INV_SQRT_COEFFS) - 2
        for k, (a, b) in enumerate(_CANS_INV_SQRT_COEFFS[1:]):
            p = z @ y
            if k < last:
                y = torch.baddbmm(y, y, p, beta=a, alpha=b)
            z = torch.baddbmm(z, p, z, beta=a, alpha=b)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    return (z + z.mT).mul_(0.5 * bound.rsqrt()[:, None, None])


def inv_sqrt_eigh(s: Tensor, damping: float) -> Tensor:
    s = s.float()
    evals, evecs = torch.linalg.eigh(s)
    inv = (evals.clamp_min(0.0) + _kls_shift(s, damping)).rsqrt()
    return (evecs * inv[:, None, :]) @ evecs.mT


def kls_root_ok(roots: Tensor, s: Tensor, damping: float) -> Tensor:
    peak = roots.flatten(1).abs().amax(1)
    limit = 2.0 * _kls_shift(s.float(), damping).squeeze(1).rsqrt()
    return torch.isfinite(roots).flatten(1).all(1) & (peak <= limit)


_READER_KINDS = {"attn.q", "attn.k", "attn.v", "mlp.fc"}
_QK_KINDS = {"attn.q", "attn.k"}


def functional_neuron_dim(kind: str) -> int:
    return 1 if kind in _READER_KINDS else 0


def normuon(u: Tensor, axis: int, eps: float = 1e-10) -> Tensor:
    return u / (u.pow(2).mean(dim=axis, keepdim=True).sqrt() + eps)


def _head_fiber_coeff(x: Tensor, d: Tensor, eps: float = 1e-8):
    nh = x.size(0) // 128
    xv = x.view(nh, 128, -1)
    dv = d.view(nh, 128, -1)
    rdims = (1, 2)
    c = (xv * dv).sum(dim=rdims, keepdim=True) / (dv.square().sum(dim=rdims, keepdim=True) + eps)
    return c, xv, dv, rdims


def _cautious_scale(c: Tensor, alpha: float) -> Tensor:
    return torch.where(c < 0, min(0.95, alpha * CAUT_TAN), min(0.95, alpha * max(0.0, 2.0 - CAUT_TAN)))


def neu_rotate(x: Tensor, d: Tensor, d_neu: int, alpha: float, head_fibers: bool, eps: float = 1e-8) -> Tensor:
    if head_fibers:
        c, xv, dv, rdims = _head_fiber_coeff(x, d, eps)
        orig_n = xv.norm(p=2, dim=rdims, keepdim=True)
        yv = xv - _cautious_scale(c, alpha) * c * dv
        return (yv * (orig_n / yv.norm(p=2, dim=rdims, keepdim=True).clamp_min(eps))).reshape_as(x)
    orig_n = x.norm(p=2, dim=d_neu, keepdim=True)
    c = (x * d).sum(dim=d_neu, keepdim=True) / (d.square().sum(dim=d_neu, keepdim=True) + eps)
    y = x - _cautious_scale(c, alpha) * (c * d)
    return y * (orig_n / y.norm(p=2, dim=d_neu, keepdim=True).clamp_min(eps))


def _ratio408(t: float) -> float:
    t_end = 2840.0 if t >= 1400 else 2900.0
    return min(1.0, 3.3169534699576625e-06 / 0.0375 * max(0.0, t_end - t) ** 1.2)


class MuonHMDKLS(torch.optim.Optimizer):
    def __init__(self, params, lr, bmx_start, num_layers):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        super().__init__(params, dict(lr=lr, mu=MU))
        self.bmx_start = bmx_start
        self.num_layers = num_layers
        self.iteration = 0
        self.kind = {}
        self.depth = {}
        self.kfac_bufs = {}
        self.elr = [
            max(ELR_ETA * ((1.0 + t / ELR_TAU) ** (-ELR_ALPHA)) * max(1.0 - t / ELR_END, 0.0), 1e-6)
            for t in range(ELR_LEN)
        ]

    def _elr(self, p):
        depth_mult = math.exp(ELR_DEPTH * (self.depth[p] / (self.num_layers - 1) - 0.5))
        return self.elr[min(self.iteration, len(self.elr) - 1)] * depth_mult

    def _init_state(self, p: Tensor, state: dict) -> None:
        state["radius"] = p.detach().float().norm()
        state["momentum"] = torch.zeros_like(p, dtype=torch.float32)
        for side, n in (("r", p.size(0)), ("c", p.size(1))):
            state[f"g{side}_hat"] = torch.full((n,), _SOFTPLUS_INV_ONE, device=p.device)
            state[f"m{side}"] = torch.zeros(n, device=p.device)
            state[f"v{side}"] = torch.zeros(n, device=p.device)
        state["gain_step"] = 0

    def _gains(self, state):
        return F.softplus(state["gr_hat"]), F.softplus(state["gc_hat"])

    def _kls_observe(self, state: dict, g: Tensor, gr: Tensor = None, gc: Tensor = None, bufs=None) -> None:
        b = COOL_CURV_BETA if self.iteration >= KFAC_START else KLS_BETA
        m, n = g.shape
        if "sa" not in state:
            frob_sq = g.square().sum().clamp_min(1e-30)
            factors = []
            for gram, rows, cols in ((g @ g.T, m, n), (g.T @ g, n, m)):
                gram.mul_(torch.sqrt(rows / (cols * frob_sq)))
                gram.diagonal().add_(gram.norm() / math.sqrt(rows) + 1e-12)
                factors.append(gram)
            state["sa"], state["sb"] = factors
            state["pa"] = torch.zeros_like(factors[0])
            state["pb"] = torch.zeros_like(factors[1])
            return
        g_pb = g @ state["pb"]
        pa_g = state["pa"] @ g
        kfac_pair = (None, None)
        if bufs is not None:
            buf_a, buf_s = bufs
            kfac_pair = (gr[:, None] * buf_s * gr[None, :], gc[:, None] * buf_a * gc[None, :])
        for key, x, scale, kf in (("sa", g_pb, n, kfac_pair[0]), ("sb", pa_g.T, m, kfac_pair[1])):
            factor = state[key]
            obs = (x @ x.T).mul_(1.0 / scale)
            if kf is not None:
                o_tr = obs.diagonal().sum().clamp_min(1e-30)
                k_tr = kf.diagonal().sum()
                k_ok = torch.isfinite(kf).all() & (k_tr > 1e-30)
                obs = torch.where(k_ok, obs * (1.0 - KFAC_KLS_ALPHA) + kf * (KFAC_KLS_ALPHA * o_tr / k_tr.clamp_min(1e-30)), obs)
            new = factor * b + obs * (1.0 - b)
            new = (new + new.T).mul_(0.5)
            factor.copy_(torch.where(torch.isfinite(new).all(), new, factor))
        sa, sb = state["sa"], state["sb"]
        ratio = sb.diagonal().mean().double() / sa.diagonal().mean().double().clamp_min(1e-300)
        ok = (ratio > 0) & torch.isfinite(ratio)
        k = torch.where(ok, torch.round(torch.log2(ratio) / 4.0), 0.0).clamp(-63.0, 63.0)
        c = torch.pow(4.0, k).float()
        sa.mul_(c)
        sb.div_(c)

    def _kls_prepare(self, states) -> None:
        by_dim = {}
        for st in states:
            for s_key, p_key in (("sa", "pa"), ("sb", "pb")):
                by_dim.setdefault(st[s_key].shape[0], []).append((st, s_key, p_key))
        for items in by_dim.values():
            for at in range(0, len(items), 16):
                chunk = items[at : at + 16]
                s = torch.stack([st[s_key] for st, s_key, _ in chunk])
                roots = inv_sqrt_cans(s, KLS_DAMPING)
                ok = kls_root_ok(roots, s, KLS_DAMPING)
                if not bool(ok.all()):
                    bad = (~ok).nonzero().flatten()
                    roots[bad] = inv_sqrt_eigh(s[bad], KLS_DAMPING)
                    ok = torch.isfinite(roots).flatten(1).all(1)
                for k, (st, _, p_key) in enumerate(chunk):
                    st[p_key].copy_(torch.where(ok[k], roots[k], st[p_key]))

    @staticmethod
    def _soap_eigh(factor: Tensor) -> Tensor:
        sym = (factor + factor.T).mul_(0.5)
        reg = sym.diagonal().mean().clamp_min(1e-30) * 1e-6
        sym = sym.clone()
        sym.diagonal().add_(reg)
        try:
            _, evecs = torch.linalg.eigh(sym)
            if not bool(torch.isfinite(evecs).all()):
                raise RuntimeError("nonfinite eigh")
        except RuntimeError:
            _, evecs = torch.linalg.eigh(sym.double())
        return evecs.flip(-1).float().contiguous()

    def _soap_stats(self, state: dict, g: Tensor, gr: Tensor, gc: Tensor, bufs=None) -> None:
        b1 = COOL_CURV_BETA if self.iteration >= KFAC_START else SOAP_BETA
        b2 = SOAP_BETA2
        if "soap_l" not in state:
            m, n = g.shape
            state["soap_l"] = g.new_zeros(m, m)
            state["soap_r"] = g.new_zeros(n, n)
            state["soap_v"] = torch.zeros_like(g)
            state["soap_step"] = 0
        gl = g @ g.T
        gr_m = g.T @ g
        if bufs is not None:
            buf_a, buf_s = bufs
            sd = gr[:, None] * buf_s * gr[None, :]
            ad = gc[:, None] * buf_a * gc[None, :]
            g_tr = gl.diagonal().sum().clamp_min(1e-30)
            s_tr = sd.diagonal().sum()
            a_tr = ad.diagonal().sum()
            s_ok = torch.isfinite(sd).all() & (s_tr > 1e-30)
            a_ok = torch.isfinite(ad).all() & (a_tr > 1e-30)
            gl_kfac = gl * (1.0 - KFAC_SOAP_ALPHA) + sd * (KFAC_SOAP_ALPHA * g_tr / s_tr.clamp_min(1e-30))
            gr_kfac = gr_m * (1.0 - KFAC_SOAP_ALPHA) + ad * (KFAC_SOAP_ALPHA * g_tr / a_tr.clamp_min(1e-30))
            gl = torch.where(s_ok, (gl_kfac + gl_kfac.T).mul_(0.5), gl)
            gr_m = torch.where(a_ok, (gr_kfac + gr_kfac.T).mul_(0.5), gr_m)
        state["soap_l"].mul_(b1).add_(gl, alpha=1.0 - b1)
        state["soap_r"].mul_(b1).add_(gr_m, alpha=1.0 - b1)
        if "soap_ql" not in state:
            for factor_key, basis_key in (("soap_l", "soap_ql"), ("soap_r", "soap_qr")):
                _, evecs = torch.linalg.eigh(state[factor_key].double())
                state[basis_key] = evecs.flip(-1).float().contiguous()
        elif self.iteration >= KFAC_START and (self.iteration - KFAC_START) % SOAP_EIGH_EVERY == 0:
            ql_old, qr_old = state["soap_ql"], state["soap_qr"]
            ql_new = self._soap_eigh(state["soap_l"])
            qr_new = self._soap_eigh(state["soap_r"])
            rl2 = (ql_old.T @ ql_new).square_()
            rr2 = (qr_old.T @ qr_new).square_()
            state["soap_v"] = (rl2.T @ state["soap_v"] @ rr2).clamp_min_(0.0)
            state["soap_ql"] = ql_new
            state["soap_qr"] = qr_new
        elif self.iteration < KFAC_START and self.iteration % SOAP_REFRESH == 0:
            for factor_key, basis_key, dim in (("soap_l", "soap_ql", 0), ("soap_r", "soap_qr", 1)):
                factor, basis = state[factor_key], state[basis_key]
                order = torch.argsort((basis * (factor @ basis)).sum(0), descending=True)
                state["soap_v"] = state["soap_v"].index_select(dim, order)
                state[basis_key] = torch.linalg.qr(factor @ basis[:, order]).Q.contiguous()
        rotated = state["soap_ql"].T @ g @ state["soap_qr"]
        state["soap_v"].mul_(b2).addcmul_(rotated, rotated, value=1.0 - b2)
        state["soap_step"] += 1

    def _soap_apply(self, state: dict, x: Tensor) -> Tensor:
        ql, qr = state["soap_ql"], state["soap_qr"]
        bias = 1.0 - SOAP_BETA2 ** state["soap_step"]
        denom = (state["soap_v"] / bias).sqrt_()
        denom.add_(denom.square().mean().sqrt().clamp_min(1e-30), alpha=SOAP_EPS)
        return ql @ ((ql.T @ x.float() @ qr) / denom) @ qr.T

    def _anneal(self, state: dict, u: Tensor, lr_ratio: float) -> Tensor:
        ratio = min(max(lr_ratio, ANNEAL_FLOOR), 1.0)
        if ratio >= 1.0:
            return u
        ql, qr = state["soap_ql"], state["soap_qr"]
        logs = []
        for factor, basis in zip((state["soap_l"], state["soap_r"]), (ql, qr)):
            eig = (basis * (factor @ basis)).sum(0)
            logs.append(eig.clamp_min(eig.max().clamp_min(1e-30) * 1e-12).log())
        score = logs[0][:, None] + logs[1][None, :]
        score = (score - score.mean()) / score.std(unbiased=False).clamp_min(1e-12)
        score.clamp_(-ANNEAL_CLIP, ANNEAL_CLIP)
        scale = torch.exp(score * (ANNEAL * math.log(ratio)))
        annealed = ql @ ((ql.T @ u @ qr) * scale) @ qr.T
        return annealed * (u.norm() / annealed.norm().clamp_min(1e-30))

    def _momentum(self, state: dict, g: Tensor, mu: float, d: Tensor, d_neu: int, head_fibers: bool) -> Tensor:
        buf = state["momentum"]
        if self.iteration >= self.bmx_start:
            if "slow" not in state:
                buf.lerp_(g, 1 - mu)
                state["slow"] = buf.clone()
                return g.lerp(buf, mu)
            buf.lerp_(g, 1 - BMX_FAST)
            state["slow"].lerp_(g, 1 - BMX_SLOW)
            slow_vec = neu_rotate(state["slow"], d, d_neu, SLOW_TAN, head_fibers)
            mixed = torch.lerp(slow_vec, buf, BMX_W)
            return g.lerp(mixed, mu)
        buf.lerp_(g, 1 - mu)
        return g.lerp(buf, mu)

    def _gain_step(self, state, side, grad, lr):
        b1, b2 = GAIN_BETAS
        hat, m, v = state[f"g{side}_hat"], state[f"m{side}"], state[f"v{side}"]
        t = state["gain_step"]
        grad = grad * torch.sigmoid(hat)
        m.mul_(b1).add_(grad, alpha=1 - b1)
        v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
        hat.addcdiv_(m / (1 - b1**t), (v / (1 - b2**t)).sqrt().add_(1e-10), value=-lr)

    def _tan_mult(self, p) -> float:
        tan_dmult = max(0.0, 1.0 + TAN_DEPTH * (2.0 * self.depth[p] / max(1, self.num_layers - 1) - 1.0))
        cool_lo = max(1, SCHEDULE_STOP - TAN_COOL)
        prog = min(1.0, max(0.0, (self.iteration - cool_lo) / float(TAN_COOL)))
        return tan_dmult * (1.30 - 0.80 * prog)

    @torch.no_grad()
    def step(self, lr_ratio: float):
        if USE_DDP and self.kfac_bufs:
            for buf_a, buf_s in self.kfac_bufs.values():
                maybe_all_reduce_sum(buf_a)
                maybe_all_reduce_sum(buf_s)
        for group in self.param_groups:
            params = group["params"]
            owned = [p for i, p in enumerate(params) if i % WORLD_SIZE == RANK]
            work = []
            for p in owned:
                state = self.state[p]
                if len(state) == 0:
                    self._init_state(p, state)
                G = p.grad.float()
                gr, gc = self._gains(state)
                D = p.float() / gr[:, None] / gc[None, :]
                DG = D * G
                gain_grads = ((DG * gc[None, :]).sum(1), (DG * gr[:, None]).sum(0))
                G_dir = gr[:, None] * G * gc[None, :]
                kind = self.kind[p]
                d_neu = functional_neuron_dim(kind)
                head_fibers = kind in _QK_KINDS
                self._soap_stats(state, G_dir, gr, gc, self.kfac_bufs.get(p) if self.iteration >= KFAC_START else None)
                M = self._momentum(state, G_dir, group["mu"], D, d_neu, head_fibers)
                self._kls_observe(state, self._soap_apply(state, G_dir), gr, gc, self.kfac_bufs.get(p) if self.iteration >= KFAC_START else None)
                work.append((p, state, D, M, gain_grads, d_neu, head_fibers))
            if work:
                self._kls_prepare([w[1] for w in work])

            for p, state, D, M, gain_grads, d_neu, head_fibers in work:
                tan_mult = self._tan_mult(p)
                M_in = neu_rotate(M, D, d_neu, PRE_TAN * tan_mult, head_fibers)
                if self.iteration >= KLS_START:
                    pa = state["pa"] / state["pa"].norm().clamp_min(1e-30)
                    pb = state["pb"] / state["pb"].norm().clamp_min(1e-30)
                    u = pa @ self._soap_apply(state, M_in) @ pb
                    if not bool(torch.isfinite(u).all()):
                        u = zeropower_via_newtonschulz5(M_in).float()
                else:
                    u = zeropower_via_newtonschulz5(M_in).float()

                if self.iteration >= ANNEAL_START:
                    u = self._anneal(state, u, _ratio408(self.iteration * 2900 / len(self.elr)))
                u = normuon(u, axis=d_neu)
                u = neu_rotate(u, D, d_neu, POST_SR * tan_mult, head_fibers)
                r_row = D.norm(dim=d_neu, keepdim=True)
                s_row = u.norm(dim=d_neu, keepdim=True).clamp_min(1e-8)
                ratio = u.norm() / D.norm().clamp_min(1e-8)
                u = u * torch.clamp(ROWFLOOR * ratio * r_row / s_row, min=1.0)

                d_norm = D.norm().clamp_min(1e-8)
                coeff = (u * D).sum() / d_norm.square()
                brake = torch.where(coeff < 0, RADIAL, 1.0)
                ns = min(
                    0.95,
                    max(0.05, NEU_SPLIT * (1.0 + 0.5 * TAN_DEPTH * (2.0 * self.depth[p] / max(1, self.num_layers - 1) - 1.0))),
                )
                if head_fibers:
                    c_f, _, dv_f, _ = _head_fiber_coeff(u, D)
                    b_f = torch.where(c_f < 0, RADIAL, 1.0)
                    u_slice_raw = (c_f * dv_f).reshape_as(D)
                    u_slice_brk = (b_f * c_f * dv_f).reshape_as(D)
                else:
                    c_slice = (u * D).sum(dim=d_neu, keepdim=True) / (D.square().sum(dim=d_neu, keepdim=True) + 1e-8)
                    b_slice = torch.where(c_slice < 0, RADIAL, 1.0)
                    u_slice_raw = c_slice * D
                    u_slice_brk = b_slice * c_slice * D
                u_rad_raw = (1.0 - ns) * coeff * D + ns * u_slice_raw
                u_r = (1.0 - ns) * brake * coeff * D + ns * u_slice_brk
                u = u - u_rad_raw + u_r

                step_size = group["lr"] * d_norm / u.norm().clamp_min(1e-8)
                s_t = self._elr(p) * d_norm / u.norm().clamp_min(1e-8)
                coeff_eff = (u_r * D).sum() / d_norm.square()
                radius = (d_norm * (1.0 - step_size * coeff_eff)).clamp_min(1e-8)
                u = (u - u_r) * (s_t / step_size) + u_r
                shrinking = (u * D > 0).float()
                D.sub_(u * step_size)
                D.mul_(radius / D.norm().clamp_min(1e-8))
                D.mul_(1.0 - group["lr"] * CWD * shrinking)

                state["gain_step"] += 1
                glr = GLR * lr_ratio
                self._gain_step(state, "r", gain_grads[0], glr)
                self._gain_step(state, "c", gain_grads[1], glr)
                gr, gc = self._gains(state)
                p.copy_(gr[:, None] * D * gc[None, :])
            if USE_DDP:
                params_pad = params + [torch.empty_like(params[-1])] * (WORLD_SIZE - len(params) % WORLD_SIZE)
                for base_i in range(0, len(params), WORLD_SIZE):
                    maybe_all_gather(params_pad[base_i : base_i + WORLD_SIZE], params_pad[base_i + RANK])
        for buf_a, buf_s in self.kfac_bufs.values():
            buf_a.zero_()
            buf_s.zero_()
        self.iteration += 1


class AuxAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, betas, eps=1e-10, weight_decay=0.0):
        super().__init__(
            params,
            dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, master_from=None, eig_from=None, eig_every=8, eig_beta=0.95),
        )
        self.step_count = 0

    @staticmethod
    def _eigbasis(C: Tensor) -> Tensor:
        sym = (C + C.T).mul_(0.5)
        reg = sym.diagonal().mean().clamp_min(1e-30) * 1e-6
        sym = sym.clone()
        sym.diagonal().add_(reg)
        _, Q = torch.linalg.eigh(sym.double())
        return Q.flip(1).float().contiguous()

    @staticmethod
    def _right_polar_blend(u: Tensor, alpha: float) -> Tensor:
        if alpha <= 0.0:
            return u
        gram = (u.T @ u).double()
        gram = (gram + gram.T).mul_(0.5)
        evals, evecs = torch.linalg.eigh(gram)
        floor = evals.max().clamp_min(1e-30) * 1e-6
        inv_sqrt = (evecs * evals.clamp_min(floor).rsqrt()) @ evecs.T
        u_pol = u @ inv_sqrt.float()
        u_norm = u.norm().clamp_min(1e-30)
        p_norm = u_pol.norm().clamp_min(1e-30)
        if not bool(torch.isfinite(p_norm)):
            return u
        blended = u.mul(1.0 - alpha).add(u_pol, alpha=alpha * (u_norm / p_norm))
        return blended.mul_(u_norm / blended.norm().clamp_min(1e-30))

    @staticmethod
    def _gain_step(state: dict, side: str, grad: Tensor, lr: float) -> None:
        b1, b2 = GAIN_BETAS
        hat, m, v = state[f"g{side}_hat"], state[f"m{side}"], state[f"v{side}"]
        t = state["gain_step"]
        grad = grad * torch.sigmoid(hat)
        m.mul_(b1).add_(grad, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        hat.addcdiv_(m / (1.0 - b1**t), (v / (1.0 - b2**t)).sqrt().add_(1e-10), value=-lr)

    @torch.no_grad()
    def step(self):
        t = self.step_count
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            head_md_from = group.get("head_md_from")
            head_kfac_buf = group.get("head_kfac_buf")
            if head_kfac_buf is not None:
                maybe_all_reduce_sum(head_kfac_buf)
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                g = p.grad
                if group["master_from"] is not None and t >= group["master_from"] and "master" not in state:
                    state["master"] = p.detach().float().clone()
                    state["m"], state["v"] = state["m"].float(), state["v"].float()
                use_md = head_md_from is not None and t >= head_md_from
                if use_md:
                    if "gr_hat" not in state:
                        for side, n in (("r", p.size(0)), ("c", p.size(1))):
                            state[f"g{side}_hat"] = torch.full((n,), _SOFTPLUS_INV_ONE, device=p.device, dtype=torch.float32)
                            state[f"m{side}"] = torch.zeros(n, device=p.device, dtype=torch.float32)
                            state[f"v{side}"] = torch.zeros(n, device=p.device, dtype=torch.float32)
                        state["gain_step"] = 0
                    gr = F.softplus(state["gr_hat"])
                    gc = F.softplus(state["gc_hat"])
                    G_raw = g.float()
                    D = p.float() / gr[:, None] / gc[None, :]
                    DG = D * G_raw
                    gain_grads = ((DG * gc[None, :]).sum(1), (DG * gr[:, None]).sum(0))
                    g = gr[:, None] * G_raw * gc[None, :]
                    target = D
                elif "master" in state:
                    g = g.float()
                    target = state["master"]
                else:
                    target = p
                use_eig = group["eig_from"] is not None and t >= group["eig_from"]
                if use_eig:
                    g = g.float()
                    if group.get("row_norm_eig", False):
                        rn = g.norm(dim=1, keepdim=True)
                        act = rn > 1e-12
                        g_unit = torch.where(act, g / rn.clamp_min(1e-12), torch.zeros_like(g))
                        C_batch = (g_unit.T @ g_unit) / act.sum().float().clamp_min(1.0)
                    else:
                        C_batch = g.T @ g / g.size(0)
                        if use_md and head_kfac_buf is not None:
                            ad = gc[:, None] * head_kfac_buf * gc[None, :]
                            c_tr = C_batch.diagonal().sum().clamp_min(1e-30)
                            a_tr = ad.diagonal().sum()
                            a_ok = torch.isfinite(ad).all() & (a_tr > 1e-30)
                            c_blend = C_batch * (1.0 - HEAD_KFAC_ALPHA) + ad * (HEAD_KFAC_ALPHA * c_tr / a_tr.clamp_min(1e-30))
                            C_batch = torch.where(a_ok, (c_blend + c_blend.T).mul_(0.5), C_batch)
                    eig_every = HEAD_EIG_EVERY_MD if use_md else group["eig_every"]
                    if "C" not in state:
                        state["C"] = C_batch
                        state["Q"] = self._eigbasis(C_batch)
                        Q = state["Q"]
                        state["m"] = state["m"].float() @ Q
                        state["v"] = state["v"].float() @ (Q * Q)
                    else:
                        state["C"].lerp_(C_batch, 1 - group["eig_beta"])
                        if (t - group["eig_from"]) % eig_every == 0:
                            Q_new = self._eigbasis(state["C"])
                            R = state["Q"].T @ Q_new
                            state["m"] = state["m"] @ R
                            if not group.get("rank_memory", False):
                                state["v"] = (state["v"] @ (R * R)).clamp_min_(0)
                            state["Q"] = Q_new
                    g = g @ state["Q"]
                state["step"] += 1
                bc1 = 1 - beta1 ** state["step"]
                bc2 = 1 - beta2 ** state["step"]
                state["m"].lerp_(g, 1 - beta1)
                state["v"].mul_(beta2).addcmul_(g, g, value=1 - beta2)
                update = state["m"].float() / (state["v"].float().sqrt() / math.sqrt(bc2) + group["eps"]) / bc1
                if use_eig:
                    update = update @ state["Q"].T
                if use_md:
                    update = self._right_polar_blend(update, HEAD_POLAR_ALPHA)
                target.mul_(1 - group["lr"] * group["weight_decay"])
                target.add_(update.to(target.dtype), alpha=-group["lr"])
                if use_md:
                    state["gain_step"] += 1
                    aux_ratio = group["lr"] / max(group.get("initial_lr", group["lr"]), 1e-12)
                    self._gain_step(state, "r", gain_grads[0], HEAD_MD_GLR_R * aux_ratio)
                    self._gain_step(state, "c", gain_grads[1], HEAD_MD_GLR_C * aux_ratio)
                    gr, gc = F.softplus(state["gr_hat"]), F.softplus(state["gc_hat"])
                    p.copy_((gr[:, None] * target * gc[None, :]).to(p.dtype))
                elif target is not p:
                    p.copy_(target)
            if head_kfac_buf is not None:
                head_kfac_buf.zero_()
        self.step_count += 1


class EMANesterov:
    def __init__(self, params, lookahead, ema, prefill, end):
        self.params = list(params)
        self.lookahead, self.ema, self.prefill, self.end = lookahead, ema, prefill, end
        self.prev = [p.detach().clone() for p in self.params]
        self.buf = [torch.zeros_like(p) for p in self.params]
        self.it = 0

    def state_dict(self):
        return {"prev": [x.cpu() for x in self.prev], "buf": [x.cpu() for x in self.buf], "it": self.it}

    def load_state_dict(self, sd):
        self.prev = [x.to(device) for x in sd["prev"]]
        self.buf = [x.to(device) for x in sd["buf"]]
        self.it = sd["it"]

    @torch.no_grad()
    def before_forward(self, lr_ratio: float) -> None:
        if self.prefill < self.it + 1 and self.it < self.end:
            for p, b in zip(self.params, self.buf):
                p.add_(b, alpha=self.lookahead * lr_ratio)

    @torch.no_grad()
    def after_step(self) -> None:
        for p, prev, b in zip(self.params, self.prev, self.buf):
            b.lerp_(p - prev, 1 - self.ema)
            prev.copy_(p)
        self.it += 1


########################################
#                Setup                 #
########################################

seed = args.seed
run_name = args.run_name or f"{RECIPE}_s{seed}"
if RANK == 0:
    os.makedirs(args.log_dir, exist_ok=True)
    logfile = os.path.join(args.log_dir, f"{run_name}.txt")
    with open(logfile, "x"):
        pass
    print(logfile, flush=True)


def print0(s, console=False):
    if RANK == 0:
        if console:
            print(s, flush=True)
        with open(logfile, "a") as f:
            print(s, file=f)


vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
if args.mbs > 0:
    mbs = args.mbs
elif vram_gb <= 28.0:
    mbs = 8
elif vram_gb <= 48.0:
    mbs = 32
else:
    mbs = 64

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
assert (batch_size // WORLD_SIZE // 1024) % mbs == 0, f"mbs={mbs} must divide local sequences"

print0(code)
print0("=" * 100)
print0(
    f"PyTorch {torch.version.__version__} CUDA {torch.version.cuda} on {torch.cuda.get_device_name(device)} "
    f"({vram_gb:.1f}GB) world_size={WORLD_SIZE} mbs={mbs} seed={seed} stop_step={stop_step}",
    console=True,
)
print0("=" * 100)

val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
eval_val_tokens = val_tokens
if val_targets.numel() * WORLD_SIZE != val_tokens or len(val_inputs) % mbs:
    raise ValueError("Incomplete validation batch")
protocol = dict(recipe=RECIPE, seed=seed, mbs=mbs, world_size=WORLD_SIZE, val_tokens=eval_val_tokens,
                batch_size=batch_size, stop_step=stop_step, train_steps=train_steps, prefix=0,
                resume=bool(args.resume_ckpt), compiled=not args.no_compile, sha256=SCRIPT_HASH)
print0("[Protocol] " + json.dumps(protocol, sort_keys=True), console=True)

torch.manual_seed(seed)
class _TapBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, buf_s):
        ctx.buf_s = buf_s
        return y

    @staticmethod
    def backward(ctx, grad_out):
        g_sub = grad_out.detach().reshape(-1, grad_out.size(-1))[::KFAC_STRIDE].bfloat16()
        ctx.buf_s.add_(torch.matmul(g_sub.T, g_sub).float())
        return grad_out, None


def _kfac_linear_forward(self, x):
    if self.training and torch.is_grad_enabled():
        x_sub = x.detach().reshape(-1, x.size(-1))[::KFAC_STRIDE].bfloat16()
        self._kfac_a.add_(torch.matmul(x_sub.T, x_sub).float())
        y = F.linear(x, self.weight.type_as(x), self.bias.type_as(x))
        return _TapBackward.apply(y, self._kfac_s)
    return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))


def _head_kfac_forward(self, x):
    if self.training and torch.is_grad_enabled():
        x_sub = x.detach().reshape(-1, x.size(-1))[::KFAC_STRIDE].bfloat16()
        self._head_kfac_a.add_(torch.matmul(x_sub.T, x_sub).float())
    return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))


model = GPT(vocab_size=50304, num_layers=12, model_dim=768).to(device)
trunk_kfac_bufs = {}
for m in model.blocks.modules():
    if isinstance(m, Linear):
        m._kfac_a = torch.zeros((m.in_features, m.in_features), dtype=torch.float32, device=device)
        m._kfac_s = torch.zeros((m.out_features, m.out_features), dtype=torch.float32, device=device)
        m.forward = types.MethodType(_kfac_linear_forward, m)
        trunk_kfac_bufs[m.weight] = (m._kfac_a, m._kfac_s)
head_kfac_a = torch.zeros((768, 768), dtype=torch.float32, device=device)
model.proj._head_kfac_a = head_kfac_a
model.proj.forward = types.MethodType(_head_kfac_forward, model.proj)
if not args.no_compile:
    model.compile(dynamic=False)

for name, p in model.named_parameters():
    w = p.data
    if name.endswith("weight"):
        if "embed" in name:
            w.normal_()
        else:
            w.normal_(std=0.33**0.5 / w.size(-1) ** 0.5)
    elif name.endswith("bias"):
        w.zero_()
    elif name.endswith("gains"):
        w.normal_(mean=1, std=0)
    else:
        raise Exception(f"Uninitialized parameter: {name}")
    if name.endswith(".attn.proj.weight"):
        w.mul_(1.25)
    elif name.endswith(".mlp.proj.weight"):
        w.mul_(3.0)
    elif name.endswith(".mlp.fc.weight"):
        w.mul_(1.5)
with torch.no_grad():
    num_blocks = len(model.blocks)
    for l_idx, block in enumerate(model.blocks):
        block.mlp.fc.weight.mul_(1.0 - 0.30 * l_idx / (num_blocks - 1))
        s = torch.randint(0, 2, block.norm1.gains.shape, device=block.norm1.gains.device).float() * 2 - 1
        block.norm1.gains.copy_(1.0 - 0.125 * s)
        block.norm2.gains.copy_(1.0 + 0.125 * s)


def matrix_lr_ratio(step):
    if step < WARMUP:
        return (step + 1) / WARMUP
    return 1.0 - math.sqrt((step - WARMUP) / (train_steps - WARMUP))


def aux_lr_ratio(step):
    progress = step / train_steps
    return 1.0 if progress < 0.15 else (1 - progress) / 0.85


bmx_start = next(s for s in range(train_steps) if s > WARMUP and matrix_lr_ratio(s) <= BMX_LR_RATIO)

embed_group = dict(params=[model.embed.weight], lr=EMBED_LR, master_from=FP32_EMBED_FROM, eig_from=FP32_EMBED_FROM, row_norm_eig=True)
head_group = dict(params=[model.proj.weight], lr=HEAD_LR, eig_from=HEAD_EIG_FROM,
                  eig_every=8, betas=AUX_BETAS, rank_memory=False,
                  head_md_from=HEAD_MD_START, head_kfac_buf=head_kfac_a)
scalar_group = dict(params=[p for p in model.parameters() if p.ndim < 2], lr=SCALAR_LR)
optimizer1 = AuxAdamW([embed_group, head_group], lr=0.01, betas=AUX_BETAS, eps=1e-10, weight_decay=0.001)
optimizer3 = AdamW([scalar_group], betas=AUX_BETAS, eps=1e-10, weight_decay=0.001, fused=True)
aux_optimizers = [optimizer1, optimizer3]
optimizer2 = MuonHMDKLS([p for p in model.blocks.parameters() if p.ndim == 2], LR, bmx_start, len(model.blocks))
for name, p in model.blocks.named_parameters():
    if p.ndim == 2:
        optimizer2.kind[p] = name.split(".", 1)[1].rsplit(".", 1)[0]
        optimizer2.depth[p] = int(name.split(".", 1)[0])
optimizer2.kfac_bufs.update(trunk_kfac_bufs)
optimizers = aux_optimizers + [optimizer2]
for opt in optimizers:
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
eman = EMANesterov(model.parameters(), EMAN_LOOK, EMAN_EMA, EMAN_PREFILL, EMAN_END)


def set_hparams(step):
    aux_eta = aux_lr_ratio(step)
    for opt in aux_optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * aux_eta
    eta = matrix_lr_ratio(step)
    for group in optimizer2.param_groups:
        group["lr"] = group["initial_lr"] * eta
    return eta, aux_eta


@torch.no_grad()
def evaluate():
    val_loss = torch.zeros((), dtype=torch.float64, device=device)
    for i in range(len(val_inputs) // mbs):
        val_loss += model(val_inputs[i * mbs : (i + 1) * mbs], val_targets[i * mbs : (i + 1) * mbs]).double()
    maybe_all_reduce_sum(val_loss)
    return (val_loss / eval_val_tokens).item()


params = list(model.parameters())
block0 = set(model.blocks[0].parameters())


def tail_lambda(p):
    if p is model.embed.weight:
        return TAIL_EMBED
    if p is model.proj.weight:
        return TAIL_MOD[3]
    if p.ndim < 2:
        return TAIL_MOD[2]
    return TAIL_MOD[0] if p in block0 else TAIL_MOD[1]


def _param_fp32(p):
    st = optimizer1.state.get(p)
    if st is not None and "master" in st:
        return st["master"].detach()
    return p.detach().float()


@torch.no_grad()
def evaluate_readout(tail_ema, refx):
    stash = [p.detach().clone() for p in params]
    for p, e, r in zip(params, tail_ema, refx):
        base = _param_fp32(p)
        acc = base.clone()
        acc.add_(e - base, alpha=tail_lambda(p))
        if r is not None:
            acc.add_(r - base, alpha=-REFX_GAMMA)
        if p.ndim >= 2:
            acc.mul_(e.norm(dim=1, keepdim=True) / acc.norm(dim=1, keepdim=True).clamp_min(1e-12))
        p.copy_(acc.to(p.dtype))
    loss = evaluate()
    for p, s in zip(params, stash):
        p.copy_(s)
    return loss


tail_ema = None
anchor_ema = None
refx = None
start_step = 0
training_time = 0.0

def restore(opt, saved):
    # PyTorch's standard optimizer restore casts floating-point state to the
    # parameter dtype. Preserve FP32 eigenvectors and master embedding.
    if [g["params"] for g in opt.state_dict()["param_groups"]] != [g["params"] for g in saved["param_groups"]]:
        raise ValueError("Mismatched parameter groups")
    opt.load_state_dict(saved)
    for group, previous in zip(opt.param_groups, saved["param_groups"]):
        for p, index in zip(group["params"], previous["params"]):
            for k, v in saved["state"][index].items():
                if torch.is_tensor(v):
                    opt.state[p][k] = v.to(device=device)


if args.resume_ckpt:
    ckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=True)
    prior = ckpt["protocol"]
    if any(prior[k] != protocol[k] for k in protocol if k != "resume"):
        raise ValueError("Resume must use the same code, seed and device layout")
    t = ckpt["step"]
    if not 0 < t < stop_step or (t, t, t) != (ckpt["opt1_step"], ckpt["opt2_iter"], ckpt["eman"]["it"]):
        raise ValueError("Mismatched step counters")
    model.load_state_dict(ckpt["model"])
    restore(optimizer1, ckpt["opt1"])
    optimizer1.step_count = t
    restore(optimizer2, ckpt["opt2"])
    optimizer2.iteration = t
    optimizer3.load_state_dict(ckpt["opt3"])
    eman.load_state_dict(ckpt["eman"])
    tail_ema = [x.to(device) for x in ckpt["tail_ema"]] if ckpt["tail_ema"] is not None else None
    anchor_ema = [x.to(device) for x in ckpt["anchor_ema"]] if ckpt["anchor_ema"] is not None else None
    refx = [None if x is None else x.to(device) for x in ckpt["refx"]] if ckpt["refx"] is not None else None
    start_step = ckpt["step"]
    training_time = ckpt["training_time"]
    del ckpt
    print0(f"[Resume] Loaded checkpoint from {args.resume_ckpt} at step={start_step}", console=True)

save_steps = {int(s.strip()) for s in args.save_ckpt_at.split(",") if s.strip()}
if any(t <= start_step or t >= stop_step for t in save_steps):
    raise ValueError("Checkpoint must be strictly inside the training interval")
train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size, skip_steps=start_step)
if USE_DDP:
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
if start_step == 0:
    eman.prev = [p.detach().clone() for p in eman.params]

last_val_step = start_step
maybe_barrier()
t0 = time.perf_counter()

for step in range(start_step, train_steps + 1):
    if step in (start_step, stop_step) or step % 125 == 0 or (step >= 2245 and step % 5 == 0) or (step >= stop_step - 150 and step % 25 == 0):
        maybe_barrier()
        time_since_last_val = time.perf_counter() - t0
        step_avg = time_since_last_val / (step - last_val_step) if step > last_val_step else float("nan")
        last_val_step = step
        training_time += time_since_last_val
        model.eval()
        val_loss = evaluate()
        val_ema_loss = evaluate_readout(tail_ema, refx) if tail_ema is not None else val_loss
        print0(
            f"step:{step}/{train_steps} val_loss:{val_loss:.8f} val_ema_loss:{val_ema_loss:.8f}"
            + f" train_time:{training_time:.3f}s step_avg:{1000*step_avg:.2f}ms",
            console=True,
        )
        if not math.isfinite(val_loss) or not math.isfinite(val_ema_loss):
            raise FloatingPointError("Nonfinite validation")
        model.train()
        maybe_barrier()
        t0 = time.perf_counter()

    if step in save_steps and RANK == 0:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(args.ckpt_dir, f"{run_name}_step{step}.pt")
        if os.path.exists(ckpt_path):
            raise FileExistsError(ckpt_path)
        torch.save(
            {
                "step": step, "protocol": protocol,
                "training_time": training_time,
                "model": model.state_dict(),
                "opt1": optimizer1.state_dict(),
                "opt1_step": optimizer1.step_count,
                "opt2": optimizer2.state_dict(),
                "opt2_iter": optimizer2.iteration,
                "opt3": optimizer3.state_dict(),
                "eman": eman.state_dict(),
                "tail_ema": [x.cpu() for x in tail_ema] if tail_ema is not None else None,
                "anchor_ema": [x.cpu() for x in anchor_ema] if anchor_ema is not None else None,
                "refx": [None if x is None else x.cpu() for x in refx] if refx is not None else None,
            },
            ckpt_path,
        )
        print0(f"[Checkpoint] Saved {ckpt_path}", console=True)

    if step == train_steps or step == stop_step:
        break

    inputs, targets = next(train_loader)
    eta, aux_eta = set_hparams(step)
    eman.before_forward(aux_eta)
    anchor_stash = None
    if anchor_ema is not None and step >= ANCHOR_RAMP[0]:
        lo, hi = ANCHOR_RAMP
        g_t = ANCHOR * min(1.0, (step - lo) / max(hi - lo, 1))
        with torch.no_grad():
            anchor_stash = [p.detach().clone() for p in params]
            for p, e in zip(params, anchor_ema):
                base_p = _param_fp32(p)
                p.copy_((base_p + g_t * (base_p - e)).to(p.dtype))
    assert len(inputs) % mbs == 0
    for i in range(len(inputs) // mbs):
        model(inputs[i * mbs : (i + 1) * mbs], targets[i * mbs : (i + 1) * mbs]).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        maybe_all_reduce_sum(p.grad)
    if anchor_stash is not None:
        with torch.no_grad():
            for p, s in zip(params, anchor_stash):
                p.copy_(s)
    for opt in aux_optimizers:
        opt.step()
    optimizer2.step(eta)
    model.zero_grad(set_to_none=True)
    eman.after_step()
    with torch.no_grad():
        if step + 1 >= ANCHOR_EMA_START:
            if anchor_ema is None:
                anchor_ema = [_param_fp32(p).clone() for p in params]
            else:
                for p, e in zip(params, anchor_ema):
                    e.lerp_(_param_fp32(p), 1.0 / ANCHOR_TAU)
        if step + 1 >= TAIL_START:
            if tail_ema is None:
                tail_ema = [_param_fp32(p).clone() for p in params]
            else:
                for p, e in zip(params, tail_ema):
                    e.lerp_(_param_fp32(p), 1.0 / TAIL_TAU)
        if step + 1 == REFX_STEP:
            refx = [None if p is model.embed.weight else e.clone() for p, e in zip(params, anchor_ema)]

torch.cuda.synchronize()
maybe_barrier()
if USE_DDP:
    dist.destroy_process_group()
