"""
Track 3: Strictly-Online s40 Frequency-Weighted Procrustes Shifted-PPMI Embedding/Head Reset
built cleanly on PR #434 (train_gpt_v9_solo1.py, @fermionresearch).

Architecture (GPT(50304, 12, 768)), FineWeb10B dataloader, batch_size=524,288,
val_tokens=10,485,760, train_steps=2589, and single forward-backward per step are 100% untouched
from official Track 3 / PR #434 (all 7 GPT classes + AuxAdamW + MuonHMDKLS + EMANesterov 100%
AST-identical). Zero external data, zero future tokens, zero val-set feedback, track3_scorer ready.

Addition on top of PR #434:
  - During steps 0..39, accumulates symmetric w=5 harmonic token co-occurrence counts strictly
    from the 20.97M training tokens already fed to model.forward().
  - Once at the end of step 39 (step+1 == 40), reduces counts onto rank 0, computes Shifted-PPMI
    (k=1.0) + Halko-Martinsson-Tropp randomized SVD (D=768, p=0.5, local RNG seed=42), preserves
    all zero-count/dead rows via dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8), and aligns
    onto current embed and proj (lm_head) via sqrt(count)-weighted Orthogonal Procrustes (global
    RMS matched), then broadcasts weights, resets AuxAdamW (m, v, step) on embed/proj owner ranks,
    resyncs EMANesterov buffers, and applies a 10-step linear LR warm-in strictly on optimizer1.
  - Full swap compute (~1.59s on 8xH100) stays strictly inside train_time.

    torchrun --standalone --nproc_per_node=8 train_gpt_track3_pr.py --seed 0 --val_sparse
"""

import argparse
import os
import sys
with open(__file__) as f:
    code = f.read() # read the code of this file ASAP, for logging
import math
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
try:
    import track3_scorer  # the Track 3 scorer's hand-over, absent outside the scorer
except ImportError:
    track3_scorer = None

def _parse_args(argv=None):
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "0")))
    _ap.add_argument("--stop_step", type=int, default=int(os.environ.get("STOP_STEP", "2240")))
    _ap.add_argument("--val_grid_start", type=int, default=int(os.environ.get("VAL_GRID_START", "2215")))
    _ap.add_argument("--out_dir", type=str, default=os.environ.get("OUT_DIR", "logs/track3_online_ppmi_2240"))
    _ap.add_argument("--val_sparse", action="store_true")
    _ap.add_argument("--online_ppmi_step", type=int, default=int(os.environ.get("ONLINE_PPMI_STEP", "40")))
    _ap.add_argument("--online_ppmi_alpha", type=float, default=float(os.environ.get("ONLINE_PPMI_ALPHA", "1.0")))
    _ap.add_argument("--online_ppmi_weight", choices=["none", "sqrt_count", "top2048"], default=os.environ.get("ONLINE_PPMI_WEIGHT", "sqrt_count"))
    _ap.add_argument("--online_ppmi_scale", choices=["global", "row"], default=os.environ.get("ONLINE_PPMI_SCALE", "global"))
    _ap.add_argument("--online_ppmi_smet_warmup", type=int, default=int(os.environ.get("ONLINE_PPMI_SMET_WARMUP", "10")))
    _ap.add_argument("--online_ppmi_window", type=int, default=int(os.environ.get("ONLINE_PPMI_WINDOW", "5")))
    _ap.add_argument("--online_ppmi_shift", type=float, default=float(os.environ.get("ONLINE_PPMI_SHIFT", "1.0")))
    _ap.add_argument("--online_ppmi_power", type=float, default=float(os.environ.get("ONLINE_PPMI_POWER", "0.5")))
    return _ap.parse_args(argv)

args = _parse_args()

########################################
#           Hyperparameters            #
########################################

train_steps = 2589             # exact PR #424 / G3 schedule length (zero LR/readout compression!)
stop_step = args.stop_step     # evaluates dense grid val_grid_start..stop_step (every 5 steps)
TAN_COOL_STOP = 2290           # exact PR #424 TAN_COOL horizon (independent of stop_step)

# MS5 G3 (100% Optimizer-Pure): Early B-HeadMD@800 + RowNorm-EmbedEig@1000 + Cooldown X-KFAC(a=0.5, stride=2)
SOAP_EXACT_EIGH_START = 1200
SOAP_EXACT_EIGH_EVERY = 2
SOAP_BETA_COOL = 0.95
KLS_BETA_COOL = 0.95
KFAC_START = 1200
KFAC_STRIDE = 2
XKFAC_ALPHA = 0.5
XKFAC_CLIP = 5.0
XKFAC_HEAD_ALPHA = 0.5
HEAD_MD_TAU = 0.7
HEAD_MD_GAIN_WD = 0.05
KFAC_SOAP_BLEND = 0.70
KFAC_KLS_BLEND = 0.25
HEAD_POLAR_START = 1200
HEAD_POLAR_BLEND = 0.75
HEAD_EIG_COOL_EVERY = 1
HEAD_KFAC_BLEND = 0.70
HEAD_MD_START = 800
HEAD_MD_GLR_R = 0.020
HEAD_MD_GLR_C = 0.055
EMBED_EIG_START = 1000
EMBED_EIG_EVERY = 2
EMBED_POLAR_START = 1200
EMBED_POLAR_BLEND = 0.75

# matrix LR: linear warmup, then 1 - sqrt(progress); sets the radial step, gain LR, CWD, bi-Maxwell switch-on
LR = 0.03
WARMUP = int(0.02 * train_steps)
# rsqrtlin ELR, the tangential step: eta * (1 + t/tau)^-alpha * (1 - t/T), x exp(depth * (l/(L-1) - 1/2))
ELR_ETA, ELR_TAU, ELR_ALPHA, ELR_END, ELR_LEN = 0.084, 39.8571, 0.5, 2559.45, 2643
ELR_DEPTH = 0.3
MU = 0.95
BMX_FAST, BMX_SLOW, BMX_W, BMX_LR_RATIO = 0.82, 0.98, 0.45, 0.55
KLS_START, KLS_BETA, KLS_DAMPING = 45, 0.9, 1e-6
SOAP_BETA, SOAP_BETA2, SOAP_EPS, SOAP_REFRESH = 0.9, 0.95, 1e-4, 10
ANNEAL, ANNEAL_START, ANNEAL_FLOOR, ANNEAL_CLIP = 0.15, WARMUP, 0.3, 2.0
# Neu-TMuon: alpha on M (pre) and on the update (post), x depth tilt x late cool; slow branch fixed
PRE_TAN, POST_SR, SLOW_TAN = 0.05, 0.05, 0.04
TAN_DEPTH = -0.3
TAN_COOL = 450
CAUT_TAN = 2.0
ROWFLOOR = 0.9
RADIAL = 0.5
NEU_SPLIT = 0.65
CWD = 0.035477
GLR, GAIN_BETAS = 0.055, (0.9, 0.95)
# aux AdamW (#37 groups): linear cooldown over the last 85%
AUX_BETAS = (0.8, 0.984)
EMBED_LR, HEAD_LR, SCALAR_LR = 0.910, 0.0064 * 1.5, 0.0195 * 1.5
FP32_EMBED_FROM, HEAD_EIG_FROM = 1000, 800
# outer wrappers (100% untouched from PR #424 / G3)
EMAN_LOOK, EMAN_EMA, EMAN_PREFILL, EMAN_END = 0.3, 0.99, 300, 1741
ANCHOR, ANCHOR_TAU, ANCHOR_EMA_START, ANCHOR_RAMP = 0.45, 100.0, 1821, (1875, 1964)
# MS5 v9.0 Breakthrough 2A: Exact Function-Preserving MLP Cubic ReLU^2 Gradient-Balanced Teleportation
TP_MLP_START = 50
TP_MLP_END = 1800
TP_MLP_EVERY = 25
TP_MLP_ALPHA = 0.25
TP_GRAD_EMA_ALPHA = 0.05
# MS5 v9.0 Breakthrough 1: Curvature-Conditioned Eigen-SWA + Trajectory RMS-65 Row-Norm Readout
ESWA_START = 1750
ESWA_TAU = 120.0
ESWA_LAM_LO = -0.2
ESWA_LAM_HI = 1.0
ESWA_RMS_START = 2060
ESWA_RMS_TAU = 65.0

########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024):
    root = os.environ.get("FINEWEB_ROOT", "")
    files = sorted(Path(root).glob(Path(filename_pattern).name)) if root else sorted(Path.cwd().glob(filename_pattern))
    assert len(files) > 0, f"no FineWeb shards matched {filename_pattern!r}"
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + dist.get_rank() * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device="cuda", dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device="cuda", dtype=torch.int64, non_blocking=True)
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
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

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
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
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

import types

class _KFACLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, a_buf, s_buf, cnt_buf):
        ctx.save_for_backward(x, weight)
        ctx.a_buf, ctx.s_buf, ctx.cnt_buf = a_buf, s_buf, cnt_buf
        return F.linear(x, weight.type_as(x), bias.type_as(x))

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        with torch.no_grad():
            xs = x.detach().reshape(-1, x.size(-1))[::KFAC_STRIDE].float()
            gs = grad_out.detach().reshape(-1, grad_out.size(-1))[::KFAC_STRIDE].float()
            nx2 = xs.square().sum(dim=-1, keepdim=True)
            ng2 = gs.square().sum(dim=-1, keepdim=True)
            ax = (ng2 / ng2.mean().clamp_min(1e-30)).pow(XKFAC_ALPHA).clamp_max(XKFAC_CLIP).sqrt()
            as_ = (nx2 / nx2.mean().clamp_min(1e-30)).pow(XKFAC_ALPHA).clamp_max(XKFAC_CLIP).sqrt()
            xs_b, gs_b = (xs * ax).bfloat16(), (gs * as_).bfloat16()
            ctx.a_buf.add_(torch.matmul(xs_b.mT, xs_b).float())
            ctx.s_buf.add_(torch.matmul(gs_b.mT, gs_b).float())
            ctx.cnt_buf.add_(xs.size(0))
        grad_x = grad_out @ weight.type_as(grad_out)
        go2 = grad_out.reshape(-1, grad_out.size(-1))
        x2 = x.reshape(-1, x.size(-1))
        return grad_x, (go2.mT @ x2).to(weight.dtype), go2.sum(dim=0).to(weight.dtype), None, None, None

def _kfac_linear_forward(self, x):
    if self.training:
        return _KFACLinearFn.apply(x, self.weight, self.bias, self._kfac_a, self._kfac_s, self._kfac_cnt)
    return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

@torch.no_grad()
def _soap_eigh(mat: Tensor) -> Tensor:
    m = 0.5 * (mat + mat.mT)
    shift = 1e-6 * m.diagonal().mean().clamp_min(1e-20)
    m = m + shift * torch.eye(m.size(0), device=m.device, dtype=m.dtype)
    try:
        _, q = torch.linalg.eigh(m)
    except RuntimeError:
        _, q = torch.linalg.eigh(m.double())
        q = q.float()
    return q.flip(-1).contiguous()

@torch.no_grad()
def _right_polar_blend(upd_full: Tensor, blend: float) -> Tensor:
    gh = upd_full.mT @ upd_full
    gh.diagonal().add_(1e-6 * gh.diagonal().mean().clamp_min(1e-20))
    ev, evec = torch.linalg.eigh(gh)
    up_p = upd_full @ ((evec * ev.clamp_min(1e-20).rsqrt().unsqueeze(0)) @ evec.mT)
    un = upd_full.norm().clamp_min(1e-20)
    up_p.mul_(un / up_p.norm().clamp_min(1e-20))
    up_b = upd_full.lerp(up_p, blend)
    return up_b * (un / up_b.norm().clamp_min(1e-20))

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
        self.elr = [max(ELR_ETA * ((1.0 + t / ELR_TAU) ** (-ELR_ALPHA)) * max(1.0 - t / ELR_END, 0.0), 1e-6)
                    for t in range(ELR_LEN)]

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

    def _kls_observe(self, state: dict, g: Tensor, kfac_s=None, kfac_a=None) -> None:
        b = KLS_BETA_COOL if self.iteration >= KFAC_START else KLS_BETA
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
        for key, x, scale, kf in (("sa", g_pb, n, kfac_s), ("sb", pa_g.T, m, kfac_a)):
            factor = state[key]
            cov = (x @ x.T) / scale
            if kf is not None and KFAC_KLS_BLEND > 0.0 and bool(torch.isfinite(kf).all()):
                kf_s = 0.5 * (kf + kf.mT)
                cov = cov.lerp(kf_s * (cov.diagonal().sum().clamp_min(1e-20) / kf_s.diagonal().sum().clamp_min(1e-20)), KFAC_KLS_BLEND)
            new = factor * b + cov * (1.0 - b)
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
            for at in range(0, len(items), 32):
                chunk = items[at:at + 32]
                s = torch.stack([st[s_key] for st, s_key, _ in chunk])
                roots = inv_sqrt_cans(s, KLS_DAMPING)
                ok = kls_root_ok(roots, s, KLS_DAMPING)
                if not bool(ok.all()):
                    bad = (~ok).nonzero().flatten()
                    roots[bad] = inv_sqrt_eigh(s[bad], KLS_DAMPING)
                    ok = torch.isfinite(roots).flatten(1).all(1)
                for k, (st, _, p_key) in enumerate(chunk):
                    st[p_key].copy_(torch.where(ok[k], roots[k], st[p_key]))

    def _soap_stats(self, state: dict, g: Tensor, kfac_s=None, kfac_a=None) -> None:
        b1 = SOAP_BETA_COOL if self.iteration >= KFAC_START else SOAP_BETA
        b2 = SOAP_BETA2
        if "soap_l" not in state:
            m, n = g.shape
            state["soap_l"] = g.new_zeros(m, m)
            state["soap_r"] = g.new_zeros(n, n)
            state["soap_v"] = torch.zeros_like(g)
            state["soap_step"] = 0
        gg_l = g @ g.T
        gg_r = g.T @ g
        if kfac_s is not None and KFAC_SOAP_BLEND > 0.0 and bool(torch.isfinite(kfac_s).all()):
            ks = 0.5 * (kfac_s + kfac_s.mT)
            gg_l = gg_l.lerp(ks * (gg_l.diagonal().sum().clamp_min(1e-20) / ks.diagonal().sum().clamp_min(1e-20)), KFAC_SOAP_BLEND)
        if kfac_a is not None and KFAC_SOAP_BLEND > 0.0 and bool(torch.isfinite(kfac_a).all()):
            ka = 0.5 * (kfac_a + kfac_a.mT)
            gg_r = gg_r.lerp(ka * (gg_r.diagonal().sum().clamp_min(1e-20) / ka.diagonal().sum().clamp_min(1e-20)), KFAC_SOAP_BLEND)
        state["soap_l"].lerp_(gg_l, 1.0 - b1)
        state["soap_r"].lerp_(gg_r, 1.0 - b1)
        if "soap_ql" not in state:
            for factor_key, basis_key in (("soap_l", "soap_ql"), ("soap_r", "soap_qr")):
                _, evecs = torch.linalg.eigh(state[factor_key].double())
                state[basis_key] = evecs.flip(-1).float().contiguous()
        elif self.iteration >= SOAP_EXACT_EIGH_START:
            if self.iteration % SOAP_EXACT_EIGH_EVERY == 0:
                ql_new = _soap_eigh(state["soap_l"])
                qr_new = _soap_eigh(state["soap_r"])
                rl = state["soap_ql"].T @ ql_new
                rr = state["soap_qr"].T @ qr_new
                state["soap_v"] = ((rl * rl).T @ state["soap_v"] @ (rr * rr)).clamp_min_(0.0)
                state["soap_ql"], state["soap_qr"] = ql_new, qr_new
        elif self.iteration % SOAP_REFRESH == 0:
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
        cool_lo = max(1, TAN_COOL_STOP - TAN_COOL)
        prog = min(1.0, max(0.0, (self.iteration - cool_lo) / float(TAN_COOL)))
        return tan_dmult * (1.30 - 0.80 * prog)

    @torch.no_grad()
    def step(self, lr_ratio: float):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            owned = [p for i, p in enumerate(params) if i % world_size == rank]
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
                kfac_s = kfac_a = None
                if self.iteration >= KFAC_START and getattr(p, "_kfac_cnt", None) is not None:
                    cnt = p._kfac_cnt.clamp_min(1.0)
                    kfac_s = gr[:, None] * (p._kfac_s / cnt) * gr[None, :]
                    kfac_a = gc[:, None] * (p._kfac_a / cnt) * gc[None, :]
                self._soap_stats(state, G_dir, kfac_s=kfac_s, kfac_a=kfac_a)
                M = self._momentum(state, G_dir, group["mu"], D, d_neu, head_fibers)
                self._kls_observe(state, self._soap_apply(state, G_dir), kfac_s=kfac_s, kfac_a=kfac_a)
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
                ns = min(0.95, max(0.05, NEU_SPLIT * (1.0 + 0.5 * TAN_DEPTH * (2.0 * self.depth[p] / max(1, self.num_layers - 1) - 1.0))))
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
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])
        self.iteration += 1


class AuxAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, betas, eps=1e-10, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                      master_from=None, eig_from=None, eig_every=8, eig_beta=0.95,
                                      polar_from=None, polar_blend=0.0, eig_cool_every=None, owner_rank=None))
        self.step_count = 0

    @staticmethod
    def _eigbasis(C: Tensor) -> Tensor:
        _, Q = torch.linalg.eigh(C.double())
        return Q.flip(1).float()

    @torch.no_grad()
    def step_compute(self):
        t = self.step_count
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        do_shard = world_size > 1
        for g_idx, group in enumerate(self.param_groups):
            owner = (group["owner_rank"] if group.get("owner_rank") is not None else g_idx) % world_size
            if do_shard and rank != owner:
                if group["master_from"] is not None and t >= group["master_from"]:
                    for p in group["params"]:
                        state = self.state[p]
                        if "master" not in state:
                            state["master"] = torch.empty(p.shape, dtype=torch.float32, device=p.device)
                continue
            beta1, beta2 = group["betas"]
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
                if "master" in state:
                    g = g.float()
                    target = state["master"]
                else:
                    target = p
                use_head_md = (group.get("head_md_from") is not None and t >= group["head_md_from"])
                if use_head_md:
                    if "md_gr_hat" not in state:
                        state["md_gr_hat"] = torch.zeros(p.size(0), device=p.device)
                        state["md_gc_hat"] = torch.zeros(p.size(1), device=p.device)
                        state["md_mr"] = torch.zeros(p.size(0), device=p.device)
                        state["md_vr"] = torch.zeros(p.size(0), device=p.device)
                        state["md_mc"] = torch.zeros(p.size(1), device=p.device)
                        state["md_vc"] = torch.zeros(p.size(1), device=p.device)
                        state["md_step"] = 0
                    thr = torch.tanh(state["md_gr_hat"] / HEAD_MD_TAU)
                    thc = torch.tanh(state["md_gc_hat"] / HEAD_MD_TAU)
                    md_gr = torch.exp(HEAD_MD_TAU * thr)
                    md_gc = torch.exp(HEAD_MD_TAU * thc)
                    md_dgr = md_gr * (1.0 - thr * thr)
                    md_dgc = md_gc * (1.0 - thc * thc)
                    md_D = target.float() / md_gr[:, None] / md_gc[None, :]
                    md_G = g.float()
                    md_DG = md_D * md_G
                    md_grad_r = (md_DG * md_gc[None, :]).sum(1)
                    md_grad_c = (md_DG * md_gr[:, None]).sum(0)
                    g = md_gr[:, None] * md_G * md_gc[None, :]
                use_eig = group["eig_from"] is not None and t >= group["eig_from"]
                if use_eig:
                    g = g.float()
                    _rn = g.norm(dim=1, keepdim=True)
                    _act = _rn > 1e-12
                    _gu = torch.where(_act, g / _rn.clamp_min(1e-12), torch.zeros_like(g))
                    C_batch = (_gu.T @ _gu) / _act.sum().float().clamp_min(1.0)
                    if HEAD_KFAC_BLEND > 0.0 and getattr(p, "_head_kfac_cnt", None) is not None and p._head_kfac_cnt.item() > 0:
                        hk = p._head_kfac_a / p._head_kfac_cnt.clamp_min(1.0)
                        if use_head_md:
                            hk = md_gc[:, None] * hk * md_gc[None, :]
                        hk = 0.5 * (hk + hk.mT)
                        if bool(torch.isfinite(hk).all()):
                            C_batch = C_batch.lerp(hk * (C_batch.diagonal().sum().clamp_min(1e-20) / hk.diagonal().sum().clamp_min(1e-20)), HEAD_KFAC_BLEND)
                    if "C" not in state:
                        state["C"] = C_batch
                        state["Q"] = self._eigbasis(C_batch)
                        Q = state["Q"]
                        state["m"] = state["m"].float() @ Q
                        state["v"] = state["v"].float() @ (Q * Q)
                    else:
                        state["C"].lerp_(C_batch, 1 - group["eig_beta"])
                        eff_every = (group["eig_cool_every"] if (group["eig_cool_every"] is not None and group["polar_from"] is not None and t >= group["polar_from"]) else group["eig_every"])
                        if (t - group["eig_from"]) % eff_every == 0:
                            Q_new = self._eigbasis(state["C"])
                            R = state["Q"].T @ Q_new
                            state["m"] = state["m"] @ R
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
                if group["polar_from"] is not None and t >= group["polar_from"] and group["polar_blend"] > 0.0:
                    update = _right_polar_blend(update, group["polar_blend"])
                if use_head_md:
                    md_D.mul_(1 - group["lr"] * group["weight_decay"])
                    md_D.add_(update, alpha=-group["lr"])
                    state["md_step"] += 1
                    b1g, b2g = GAIN_BETAS
                    lr_rat_h = group["lr"] / group["initial_lr"]
                    for side, g_s, dg_s, glr_base in (("r", md_grad_r, md_dgr, HEAD_MD_GLR_R), ("c", md_grad_c, md_dgc, HEAD_MD_GLR_C)):
                        glr_h = glr_base * lr_rat_h
                        hat = state[f"md_g{side}_hat"]
                        ms, vs = state[f"md_m{side}"], state[f"md_v{side}"]
                        g_s = g_s * dg_s
                        ms.mul_(b1g).add_(g_s, alpha=1 - b1g)
                        vs.mul_(b2g).addcmul_(g_s, g_s, value=1 - b2g)
                        hat.mul_(1.0 - glr_h * HEAD_MD_GAIN_WD)
                        hat.addcdiv_(ms / (1 - b1g ** state["md_step"]), (vs / (1 - b2g ** state["md_step"])).sqrt().add_(1e-10), value=-glr_h)
                    state["md_gc_hat"].sub_(state["md_gc_hat"].mean())
                    md_gr = torch.exp(HEAD_MD_TAU * torch.tanh(state["md_gr_hat"] / HEAD_MD_TAU))
                    md_gc = torch.exp(HEAD_MD_TAU * torch.tanh(state["md_gc_hat"] / HEAD_MD_TAU))
                    target.copy_((md_gr[:, None] * md_D * md_gc[None, :]).to(target.dtype))
                else:
                    target.mul_(1 - group["lr"] * group["weight_decay"])
                    target.add_(update.to(target.dtype), alpha=-group["lr"])
                if target is not p:
                    p.copy_(target)
        self.step_count += 1

    @torch.no_grad()
    def step_sync(self):
        world_size = dist.get_world_size()
        if world_size <= 1:
            return
        rank = dist.get_rank()
        handles, master_copies = [], []
        for g_idx, group in enumerate(self.param_groups):
            owner = (group["owner_rank"] if group.get("owner_rank") is not None else g_idx) % world_size
            for p in group["params"]:
                state = self.state[p]
                if "master" in state:
                    handles.append(dist.broadcast(state["master"], src=owner, async_op=True))
                    if rank != owner:
                        master_copies.append((p, state["master"]))
                else:
                    handles.append(dist.broadcast(p.detach(), src=owner, async_op=True))
        for h in handles:
            h.wait()
        for p, master in master_copies:
            p.copy_(master)

    @torch.no_grad()
    def step(self):
        self.step_compute()
        self.step_sync()


class EMANesterov:
    def __init__(self, params, lookahead, ema, prefill, end):
        self.params = list(params)
        self.lookahead, self.ema, self.prefill, self.end = lookahead, ema, prefill, end
        self.prev = [p.detach().clone() for p in self.params]
        self.buf = [torch.zeros_like(p) for p in self.params]
        self.it = 0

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
#   Online Freq-Weighted Procrustes    #
#      PPMI (Pure PyTorch, DDP-Safe)   #
########################################

class OnlineProcrustesPPMI:
    """Strictly-online harmonic co-occurrence + Shifted-PPMI SVD + Frequency-Weighted Procrustes."""

    def __init__(self, vocab_size: int, window: int = 5, device: torch.device | str = "cpu") -> None:
        self.vocab_size = int(vocab_size)
        self.window = int(window)
        self.device = torch.device(device)
        self.C_flat: Tensor | None = torch.zeros(
            self.vocab_size * self.vocab_size, dtype=torch.float32, device=self.device
        )
        self.tokens_seen = 0
        self.steps_seen = 0

    @torch.no_grad()
    def accumulate_batch(self, token_ids: Tensor) -> None:
        assert self.C_flat is not None, "Accumulator already finalized/freed"
        seqs = token_ids.to(device=self.device, dtype=torch.int64)
        seqs = seqs.unsqueeze(0) if seqs.ndim == 1 else seqs.reshape(-1, seqs.size(-1))
        seq_len, V = int(seqs.size(1)), self.vocab_size
        for d in range(1, min(self.window + 1, seq_len)):
            a, b = seqs[:, :-d].reshape(-1), seqs[:, d:].reshape(-1)
            if a.numel() == 0:
                continue
            uniq, cnt = torch.unique(a * V + b, return_counts=True)
            self.C_flat.index_add_(0, uniq, cnt.to(torch.float32).mul_(1.0 / float(d)))
        self.tokens_seen += int(seqs.numel())
        self.steps_seen += 1

    @torch.no_grad()
    def reduce_ddp_to_rank0(self) -> None:
        if self.C_flat is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.reduce(self.C_flat, dst=0, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def free(self) -> None:
        self.C_flat = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def build_ppmi_unit_and_counts(
        self, *, dim: int, shift: float = 1.0, power: float = 0.5,
        oversampling: int = 32, n_iter: int = 4, seed: int = 42, block: int = 4096,
    ) -> tuple[Tensor, Tensor, Tensor, dict]:
        assert self.C_flat is not None, "Accumulator already freed"
        t0 = time.perf_counter()
        V = self.vocab_size
        C = self.C_flat.view(V, V)
        for i0 in range(0, V, block):
            i1 = min(V, i0 + block)
            diag = C[i0:i1, i0:i1]
            C[i0:i1, i0:i1] = diag + diag.T
            for j0 in range(i1, V, block):
                j1 = min(V, j0 + block)
                sym = C[i0:i1, j0:j1] + C[j0:j1, i0:i1].T
                C[i0:i1, j0:j1] = sym
                C[j0:j1, i0:i1] = sym.T

        row_sums = C.sum(dim=1, dtype=torch.float64)
        Z = float(row_sums.sum().item())
        if Z <= 0.0:
            raise RuntimeError("Online co-occurrence matrix is empty (Z=0)")
        nz_rows = int((row_sums > 0.0).sum().item())
        log_Z_minus_shift = float(math.log(Z) - math.log(shift))
        log_c = torch.where(row_sums > 0.0, torch.log(row_sums.clamp_min(1e-30)), torch.zeros_like(row_sums)).to(torch.float32)

        nnz_ppmi = 0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        for i0 in range(0, V, block):
            i1 = min(V, i0 + block)
            B = C[i0:i1]
            nz = B > 0.0
            vals = torch.where(nz, torch.log(B.clamp_min(1e-30)) + log_Z_minus_shift - log_c[i0:i1, None] - log_c[None, :], torch.zeros_like(B))
            vals.clamp_min_(0.0)
            C[i0:i1] = vals
            nnz_ppmi += int((vals > 0.0).sum().item())
        dt_ppmi = time.perf_counter() - t0

        t_svd = time.perf_counter()
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if self.device.type == "cuda" else False
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            r = min(V, dim + oversampling)
            gen = torch.Generator(device=self.device).manual_seed(seed)
            Omega = torch.randn((V, r), generator=gen, dtype=torch.float32, device=self.device)
            Q, _ = torch.linalg.qr(C @ Omega, mode="reduced")
            for _ in range(n_iter):
                Q, _ = torch.linalg.qr(C @ Q, mode="reduced")
                Q, _ = torch.linalg.qr(C @ Q, mode="reduced")
            Ub, S, _ = torch.linalg.svd((C @ Q).T, full_matrices=False)
            U = (Q @ Ub[:, :dim]).to(torch.float32)
            S = S[:dim].to(torch.float32)
        finally:
            if self.device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        dt_svd = time.perf_counter() - t_svd
        del C
        self.free()

        E = U * (S.unsqueeze(0) ** float(power))
        raw_norms = E.norm(dim=1)
        dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8)
        active = ~dead_mask
        E_unit = torch.zeros((V, dim), dtype=torch.float32, device=self.device)
        E_unit[active] = E[active] / raw_norms[active].unsqueeze(1).clamp_min(1e-12)
        meta = {
            "tokens_local_accum": self.tokens_seen, "steps_accum": self.steps_seen,
            "active_rows": nz_rows, "dead_rows": int(dead_mask.sum().item()), "nnz_ppmi": nnz_ppmi,
            "sv0": round(float(S[0].item()), 4), "sv_last": round(float(S[-1].item()), 4),
            "ppmi_time_s": round(dt_ppmi, 3), "svd_time_s": round(dt_svd, 3),
        }
        return E_unit, dead_mask, row_sums, meta

    @staticmethod
    @torch.no_grad()
    def procrustes_align_weight(
        E_unit: Tensor, W_curr: Tensor, dead_mask: Tensor, token_counts: Tensor,
        *, alpha: float = 1.0, weight_mode: str = "sqrt_count", scale_mode: str = "global",
    ) -> tuple[Tensor, dict]:
        W = W_curr.detach().float()
        V, D = W.shape
        active = ~dead_mask
        n_act = int(active.sum().item())
        rms_curr = float(W.double().square().mean().sqrt().item())
        E_scaled = torch.zeros_like(W)
        if scale_mode == "global":
            E_scaled[active] = E_unit[active] * (rms_curr * math.sqrt(float(D)))
        elif scale_mode == "row":
            E_scaled[active] = E_unit[active] * W[active].norm(dim=1, keepdim=True).clamp_min(1e-12)
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

        cnt_act = token_counts[active].double().clamp_min(0.0)
        mean_cnt = max(float(cnt_act.mean().item()), 1e-12)
        top_idx = torch.topk(cnt_act, k=min(2048, n_act)).indices
        top_mask = torch.zeros(n_act, dtype=torch.bool, device=W.device)
        top_mask[top_idx] = True
        if weight_mode == "none":
            w_act = torch.ones(n_act, dtype=torch.float64, device=W.device)
        elif weight_mode == "sqrt_count":
            w_act = torch.sqrt(cnt_act / mean_cnt)
        elif weight_mode == "top2048":
            w_act = top_mask.to(torch.float64)
        else:
            raise ValueError(f"Unknown weight_mode: {weight_mode!r}")

        U_p, _, Vh_p = torch.linalg.svd((E_scaled[active].double() * w_act.unsqueeze(1)).T @ (W[active].double() * w_act.unsqueeze(1)), full_matrices=False)
        R = (U_p @ Vh_p).float()
        E_aligned = W.clone()
        E_aligned[active] = E_scaled[active] @ R
        W_new = E_aligned if alpha >= 1.0 else ((1.0 - alpha) * W + alpha * E_aligned)
        rcos = (F.normalize(E_aligned[active], dim=1, eps=1e-12) * F.normalize(W[active], dim=1, eps=1e-12)).sum(dim=1)
        stats = {
            "weight_mode": weight_mode, "scale_mode": scale_mode, "alpha": float(alpha),
            "rms_curr": round(rms_curr, 6), "rms_new": round(float(W_new.double().square().mean().sqrt().item()), 6),
            "cos_all": round(float(rcos.mean().item()), 6), "cos_top2048": round(float(rcos[top_mask].mean().item()), 6),
            "dead_preserved": int(dead_mask.sum().item()),
        }
        return W_new.to(W_curr.dtype), stats


########################################
#                Setup                 #
########################################

device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
assert 8 % dist.get_world_size() == 0

rank = dist.get_rank()
world_size = dist.get_world_size()
seed = args.seed
_ppmi_tag = (
    f"_ppmi_s{args.online_ppmi_step}_{args.online_ppmi_weight}_{args.online_ppmi_scale}"
    if args.online_ppmi_step > 0 else "_baseline"
)
run_name = f"H100_V9_seed{seed}{_ppmi_tag}"
if rank == 0:
    os.makedirs(args.out_dir, exist_ok=True)
    logfile = os.path.join(args.out_dir, f"{run_name}.txt")
    print(logfile, flush=True)
dist.barrier()

def print0(s, console=False):
    if rank == 0:
        if console:
            print(s, flush=True)
        with open(logfile, "a") as f:
            print(s, file=f)

print0(code)
print0("=" * 100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
       + f" on {torch.cuda.get_device_name(device)} with world_size {world_size}")
print0(f"Run UTC timestamp={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
print0(f"Using seed={seed}")
print0("=" * 100)

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
mbs = 64
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

torch.manual_seed(seed)
model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)

########################################
#      Init, optimizers, schedules     #
########################################

for name, p in model.named_parameters():
    w = p.data
    if name.endswith("weight"):
        if "embed" in name:
            w.normal_()
        else:
            w.normal_(std=0.33**0.5 / w.size(-1)**0.5)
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

embed_group = dict(params=[model.embed.weight], lr=EMBED_LR, master_from=FP32_EMBED_FROM,
                   eig_from=EMBED_EIG_START, eig_every=EMBED_EIG_EVERY,
                   polar_from=EMBED_POLAR_START, polar_blend=EMBED_POLAR_BLEND, owner_rank=1)
head_group = dict(params=[model.proj.weight], lr=HEAD_LR, eig_from=HEAD_EIG_FROM,
                  polar_from=HEAD_POLAR_START, polar_blend=HEAD_POLAR_BLEND,
                  eig_cool_every=HEAD_EIG_COOL_EVERY, head_md_from=HEAD_MD_START, owner_rank=0)
scalar_group = dict(params=[p for p in model.parameters() if p.ndim < 2], lr=SCALAR_LR)
optimizer1 = AuxAdamW([embed_group, head_group], lr=0.01, betas=AUX_BETAS, eps=1e-10, weight_decay=0.001)
optimizer3 = AdamW([scalar_group], betas=AUX_BETAS, eps=1e-10, weight_decay=0.001, fused=True)
aux_optimizers = [optimizer1, optimizer3]
optimizer2 = MuonHMDKLS([p for p in model.blocks.parameters() if p.ndim == 2], LR, bmx_start, len(model.blocks))
_opt2_owner = {p: i % world_size for i, p in enumerate(optimizer2.param_groups[0]["params"])}
for name, p in model.blocks.named_parameters():
    if p.ndim == 2:
        optimizer2.kind[p] = name.split(".", 1)[1].rsplit(".", 1)[0]
        optimizer2.depth[p] = int(name.split(".", 1)[0])
optimizers = aux_optimizers + [optimizer2]
assert set(p for opt in optimizers for group in opt.param_groups
           for p in group["params"]) == set(model.parameters())
for opt in optimizers:
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
eman = EMANesterov(model.parameters(), EMAN_LOOK, EMAN_EMA, EMAN_PREFILL, EMAN_END)

def set_hparams(step):
    aux_eta = aux_lr_ratio(step)
    smet_mult = 1.0
    if args.online_ppmi_step > 0 and args.online_ppmi_smet_warmup > 0 and step >= args.online_ppmi_step:
        smet_mult = min(1.0, float((step - args.online_ppmi_step) + 1) / float(args.online_ppmi_smet_warmup))
    for opt in aux_optimizers:
        opt_mult = smet_mult if (opt is optimizer1) else 1.0
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * aux_eta * opt_mult
    eta = matrix_lr_ratio(step)
    for group in optimizer2.param_groups:
        group["lr"] = group["initial_lr"] * eta
    return eta, aux_eta

########################################
#   MLP Cubic Teleport & Eigen-SWA     #
########################################

@torch.no_grad()
def evaluate():
    val_loss = 0
    for i in range(len(val_inputs) // mbs):
        val_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
    dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
    return (val_loss / val_tokens).item()

params = list(model.parameters())
param_idx = {p: i for i, p in enumerate(params)}

def _src_fp32(p):
    if p is model.embed.weight:
        st = optimizer1.state.get(p)
        if st is not None and "master" in st:
            return st["master"]
    return p.detach().float()

@torch.no_grad()
def _refresh_soap_kls(p: Tensor, left: bool):
    st = optimizer2.state.get(p)
    if st is None:
        return
    if left:
        if "soap_l" in st and "soap_ql" in st:
            st["soap_l"].copy_(0.5 * (st["soap_l"] + st["soap_l"].mT))
            ql_new = _soap_eigh(st["soap_l"])
            rl = st["soap_ql"].T @ ql_new
            st["soap_v"] = ((rl * rl).T @ st["soap_v"]).clamp_min_(0.0)
            st["soap_ql"] = ql_new
        if "sa" in st and "pa" in st:
            st["sa"].copy_(0.5 * (st["sa"] + st["sa"].mT))
            st["pa"].copy_(inv_sqrt_eigh(st["sa"].unsqueeze(0), KLS_DAMPING)[0])
    else:
        if "soap_r" in st and "soap_qr" in st:
            st["soap_r"].copy_(0.5 * (st["soap_r"] + st["soap_r"].mT))
            qr_new = _soap_eigh(st["soap_r"])
            rr = st["soap_qr"].T @ qr_new
            st["soap_v"] = (st["soap_v"] @ (rr * rr)).clamp_min_(0.0)
            st["soap_qr"] = qr_new
        if "sb" in st and "pb" in st:
            st["sb"].copy_(0.5 * (st["sb"] + st["sb"].mT))
            st["pb"].copy_(inv_sqrt_eigh(st["sb"].unsqueeze(0), KLS_DAMPING)[0])

_tp_grad_ema_fc = {}
_tp_grad_ema_pr = {}

@torch.no_grad()
def apply_mlp_cubic_teleport(step_num: int):
    """Exact function-preserving MLP cubic ReLU^2 gradient-balanced gauge teleportation
    with covariant transport of ALL optimizer & outer-wrapper states."""
    if not (TP_MLP_START <= step_num <= TP_MLP_END and (step_num % TP_MLP_EVERY == 0)):
        return
    for l_idx, blk in enumerate(model.blocks):
        p_fcw, p_fcb, p_prw = blk.mlp.fc.weight, blk.mlp.fc.bias, blk.mlp.proj.weight
        ak = p_fcw.detach().float().norm(dim=1).clamp_min(1e-8)
        bk = p_prw.detach().float().norm(dim=0).clamp_min(1e-8)
        gfc = _tp_grad_ema_fc[l_idx].sqrt().clamp_min(1e-12)
        gpr = _tp_grad_ema_pr[l_idx].sqrt().clamp_min(1e-12)
        c_star = ((gfc / ak) / (gpr / bk)).pow(1.0 / 6.0)
        c_star = c_star / c_star.log().mean().exp()
        c = c_star.pow(TP_MLP_ALPHA).clamp(0.5, 2.0)
        c_inv = 1.0 / c
        c_inv2 = c_inv * c_inv
        c2 = c * c

        # Exact function-preserving weight & bias transform
        p_fcw.mul_(c[:, None])
        p_fcb.mul_(c)
        p_prw.mul_(c_inv2[None, :])

        # Covariant transport of outer wrappers
        i_fcw, i_fcb, i_prw = param_idx[p_fcw], param_idx[p_fcb], param_idx[p_prw]
        for lst in (eman.prev, eman.buf, anchor_ema, eswa_ema):
            if lst is None:
                continue
            if lst[i_fcw] is not None:
                lst[i_fcw].mul_(c[:, None].to(lst[i_fcw].dtype))
            if lst[i_fcb] is not None:
                lst[i_fcb].mul_(c.to(lst[i_fcb].dtype))
            if lst[i_prw] is not None:
                lst[i_prw].mul_(c_inv2[None, :].to(lst[i_prw].dtype))

        # Covariant transport of AdamW state for b_fc
        st_b = optimizer3.state.get(p_fcb)
        if st_b is not None and "exp_avg" in st_b:
            st_b["exp_avg"].mul_(c_inv)
            st_b["exp_avg_sq"].mul_(c_inv2)

        # Covariant transport of MuonHMDKLS state on owner ranks
        if _opt2_owner[p_fcw] == rank:
            st = optimizer2.state.get(p_fcw)
            if st is not None and "momentum" in st:
                st["momentum"].mul_(c_inv[:, None])
                if "slow" in st:
                    st["slow"].mul_(c_inv[:, None])
                if "soap_l" in st:
                    st["soap_l"].mul_(c_inv[:, None]).mul_(c_inv[None, :])
                if "sa" in st:
                    st["sa"].mul_(c_inv[:, None]).mul_(c_inv[None, :])
                _refresh_soap_kls(p_fcw, left=True)
        if _opt2_owner[p_prw] == rank:
            st = optimizer2.state.get(p_prw)
            if st is not None and "momentum" in st:
                st["momentum"].mul_(c2[None, :])
                if "slow" in st:
                    st["slow"].mul_(c2[None, :])
                if "soap_r" in st:
                    st["soap_r"].mul_(c2[:, None]).mul_(c2[None, :])
                if "sb" in st:
                    st["sb"].mul_(c2[:, None]).mul_(c2[None, :])
                _refresh_soap_kls(p_prw, left=False)

@torch.no_grad()
def evaluate_readout(eswa_ema, eswa_rms_sq):
    """Curvature-Conditioned Eigen-SWA + Trajectory RMS-65 Row-Norm Restoration."""
    stash = [p.detach().clone() for p in params]
    handles = []
    for i, p in enumerate(params):
        es = eswa_ema[i]
        if p.ndim < 2:
            p.copy_(es.to(p.dtype))
            continue
        ef = _src_fp32(p)
        if p in _opt2_owner:
            owner = _opt2_owner[p]
            if rank == owner:
                st = optimizer2.state[p]
                ql, qr = st["soap_ql"], st["soap_qr"]
                sv = st["soap_v"]
                sc = sv.clamp_min(sv.max().clamp_min(1e-30) * 1e-12).log()
                sc = (sc - sc.mean()) / sc.std(unbiased=False).clamp_min(1e-12)
                lam = ESWA_LAM_LO + (ESWA_LAM_HI - ESWA_LAM_LO) * torch.sigmoid(sc)
                acc = ef + ql @ (lam * (ql.T @ (es - ef) @ qr)) @ qr.T
                if eswa_rms_sq is not None:
                    acc.mul_(eswa_rms_sq[i].sqrt() / acc.norm(dim=1, keepdim=True).clamp_min(1e-12))
                p.copy_(acc.to(p.dtype))
            if world_size > 1:
                handles.append(dist.broadcast(p.detach(), src=owner, async_op=True))
        elif p is model.proj.weight or p is model.embed.weight:
            owner = (0 if p is model.proj.weight else 1) % world_size
            if rank == owner:
                st = optimizer1.state[p]
                Q = st["Q"]
                vr = st["v"].float()
                sc = vr.clamp_min(vr.max().clamp_min(1e-30) * 1e-12).log()
                sc = (sc - sc.mean()) / sc.std(unbiased=False).clamp_min(1e-12)
                lam = ESWA_LAM_LO + (ESWA_LAM_HI - ESWA_LAM_LO) * torch.sigmoid(sc)
                acc = ef + (lam * ((es - ef) @ Q)) @ Q.T
                if eswa_rms_sq is not None:
                    acc.mul_(eswa_rms_sq[i].sqrt() / acc.norm(dim=1, keepdim=True).clamp_min(1e-12))
                p.copy_(acc.to(p.dtype))
            if world_size > 1:
                handles.append(dist.broadcast(p.detach(), src=owner, async_op=True))
        else:
            acc = ef.lerp(es, 0.5 * (ESWA_LAM_LO + ESWA_LAM_HI))
            if eswa_rms_sq is not None:
                acc.mul_(eswa_rms_sq[i].sqrt() / acc.norm(dim=1, keepdim=True).clamp_min(1e-12))
            p.copy_(acc.to(p.dtype))
    for h in handles:
        h.wait()
    loss = evaluate()
    if track3_scorer is not None:
        track3_scorer.hand_over(step, model)
    for p, s in zip(params, stash):
        p.copy_(s)
    return loss

########################################
#        Training and Validation       #
########################################

_kfac_blocks = [m for m in model.blocks.modules() if isinstance(m, Linear)]
_kfac_enabled = False

@torch.no_grad()
def _enable_block_kfac(step):
    global _kfac_enabled
    if _kfac_enabled or step < KFAC_START:
        return
    for m in _kfac_blocks:
        m._kfac_a = torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device=device)
        m._kfac_s = torch.zeros(m.out_features, m.out_features, dtype=torch.float32, device=device)
        m._kfac_cnt = torch.zeros((), dtype=torch.float32, device=device)
        m.weight._kfac_a = m._kfac_a
        m.weight._kfac_s = m._kfac_s
        m.weight._kfac_cnt = m._kfac_cnt
        m.forward = types.MethodType(_kfac_linear_forward, m)
    if HEAD_KFAC_BLEND > 0.0:
        model.proj.weight._head_kfac_a = torch.zeros(model.proj.in_features, model.proj.in_features, dtype=torch.float32, device=device)
        model.proj.weight._head_kfac_cnt = torch.zeros((), dtype=torch.float32, device=device)
        class _HeadXKFACLinearFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight, bias, a_buf, cnt_buf):
                ctx.save_for_backward(x, weight)
                ctx.a_buf, ctx.cnt_buf = a_buf, cnt_buf
                return F.linear(x, weight.type_as(x), bias.type_as(x))
            @staticmethod
            def backward(ctx, grad_out):
                x, weight = ctx.saved_tensors
                with torch.no_grad():
                    xs = x.detach().reshape(-1, x.size(-1))[::KFAC_STRIDE].float()
                    gs = grad_out.detach().reshape(-1, grad_out.size(-1))[::KFAC_STRIDE]
                    ng2 = torch.cat([c.float().square().sum(dim=-1, keepdim=True) for c in gs.split(512, dim=0)], dim=0)
                    ax = (ng2 / ng2.mean().clamp_min(1e-30)).pow(XKFAC_HEAD_ALPHA).clamp_max(XKFAC_CLIP).sqrt()
                    xs_b = (xs * ax).bfloat16()
                    ctx.a_buf.add_(torch.matmul(xs_b.mT, xs_b).float())
                    ctx.cnt_buf.add_(xs.size(0))
                grad_x = grad_out @ weight.type_as(grad_out)
                go2, x2 = grad_out.reshape(-1, grad_out.size(-1)), x.reshape(-1, x.size(-1))
                return grad_x, (go2.mT @ x2).to(weight.dtype), go2.sum(dim=0).to(weight.dtype), None, None
        def _head_xkfac_forward(self, x):
            if self.training:
                return _HeadXKFACLinearFn.apply(x, self.weight, self.bias, self.weight._head_kfac_a, self.weight._head_kfac_cnt)
            return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))
        model.proj.forward = types.MethodType(_head_xkfac_forward, model.proj)
    _kfac_enabled = True
    torch.compiler.reset()

eswa_ema = None
eswa_rms_sq = None
anchor_ema = None

online_ppmi_acc = None
if args.online_ppmi_step > 0:
    online_ppmi_acc = OnlineProcrustesPPMI(vocab_size=50304, window=args.online_ppmi_window, device=device)
    print0(
        f"OnlineProcrustesPPMI armed: t_jump={args.online_ppmi_step} alpha={args.online_ppmi_alpha} "
        f"weight={args.online_ppmi_weight} scale={args.online_ppmi_scale} smet_warmup={args.online_ppmi_smet_warmup} "
        f"w={args.online_ppmi_window} k={args.online_ppmi_shift} p={args.online_ppmi_power}",
        console=True,
    )

train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
for p in model.parameters():
    dist.broadcast(p.detach(), 0)
eman.prev = [p.detach().clone() for p in eman.params]
extra_val_steps = set(range(args.val_grid_start, stop_step + 1, 5))
training_time = 0
last_val_step = 0
dist.barrier()
t0 = time.perf_counter()
for step in range(train_steps + 1):

    val_step_freq = (250 if step < 2200 else 25) if args.val_sparse else (125 if step / train_steps < 0.9 else 25)
    if step in (train_steps, stop_step, max(0, stop_step - 10)) or step in extra_val_steps or step % val_step_freq == 0:
        dist.barrier()
        time_since_last_val = time.perf_counter() - t0
        step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
        last_val_step = step
        training_time += time_since_last_val
        model.eval()
        assert len(val_inputs) % mbs == 0
        val_loss = evaluate()
        if eswa_ema is not None:
            val_ema_loss = evaluate_readout(eswa_ema, eswa_rms_sq)
        else:
            val_ema_loss = val_loss
            if track3_scorer is not None:
                track3_scorer.hand_over(step, model)
        print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} val_ema_loss:{val_ema_loss:.5f}"
               + f" train_time:{training_time:.3f}s step_avg:{1000*step_avg:.2f}ms", console=True)
        if not math.isfinite(val_loss):
            break
        model.train()
        dist.barrier()
        t0 = time.perf_counter()

    if step == train_steps or step == stop_step:
        break

    _enable_block_kfac(step)
    inputs, targets = next(train_loader)
    if online_ppmi_acc is not None and step < args.online_ppmi_step:
        online_ppmi_acc.accumulate_batch(inputs)
    eta, aux_eta = set_hparams(step)
    eman.before_forward(aux_eta)
    anchor_stash = None
    if anchor_ema is not None and step >= ANCHOR_RAMP[0]:
        lo, hi = ANCHOR_RAMP
        g_t = ANCHOR * min(1.0, (step - lo) / max(hi - lo, 1))
        with torch.no_grad():
            anchor_stash = [p.detach().clone() for p in params]
            for p, e in zip(params, anchor_ema):
                p.copy_((p.float() + g_t * (p.float() - e)).to(p.dtype))

    assert len(inputs) % mbs == 0
    for i in range(len(inputs) // mbs):
        model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()
    if world_size > 1:
        _handles = [dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=True) for p in model.parameters()]
        if _kfac_enabled:
            for _m in _kfac_blocks:
                _dst = _opt2_owner[_m.weight]
                _handles.append(dist.reduce(_m._kfac_a, dst=_dst, op=dist.ReduceOp.SUM, async_op=True))
                _handles.append(dist.reduce(_m._kfac_s, dst=_dst, op=dist.ReduceOp.SUM, async_op=True))
                _handles.append(dist.reduce(_m._kfac_cnt, dst=_dst, op=dist.ReduceOp.SUM, async_op=True))
            if HEAD_KFAC_BLEND > 0.0 and getattr(model.proj.weight, "_head_kfac_a", None) is not None:
                _handles.append(dist.reduce(model.proj.weight._head_kfac_a, dst=0, op=dist.ReduceOp.SUM, async_op=True))
                _handles.append(dist.reduce(model.proj.weight._head_kfac_cnt, dst=0, op=dist.ReduceOp.SUM, async_op=True))
        for _h in _handles:
            _h.wait()
    if step < TP_MLP_END:
        with torch.no_grad():
            for l_idx, blk in enumerate(model.blocks):
                gfc2 = blk.mlp.fc.weight.grad.detach().float().square().sum(1)
                gpr2 = blk.mlp.proj.weight.grad.detach().float().square().sum(0)
                if l_idx not in _tp_grad_ema_fc:
                    _tp_grad_ema_fc[l_idx] = gfc2.clone()
                    _tp_grad_ema_pr[l_idx] = gpr2.clone()
                else:
                    _tp_grad_ema_fc[l_idx].lerp_(gfc2, TP_GRAD_EMA_ALPHA)
                    _tp_grad_ema_pr[l_idx].lerp_(gpr2, TP_GRAD_EMA_ALPHA)
    if anchor_stash is not None:
        with torch.no_grad():
            for p, s in zip(params, anchor_stash):
                p.copy_(s)

    for opt in aux_optimizers:
        opt.step()
    optimizer2.step(eta)
    if _kfac_enabled:
        for _m in _kfac_blocks:
            _m._kfac_a.zero_()
            _m._kfac_s.zero_()
            _m._kfac_cnt.zero_()
        if HEAD_KFAC_BLEND > 0.0 and getattr(model.proj.weight, "_head_kfac_a", None) is not None:
            model.proj.weight._head_kfac_a.zero_()
            model.proj.weight._head_kfac_cnt.zero_()
    model.zero_grad(set_to_none=True)
    eman.after_step()
    with torch.no_grad():
        if step + 1 >= ANCHOR_EMA_START:
            if anchor_ema is None:
                anchor_ema = [_src_fp32(p).clone() for p in params]
            else:
                for p, e in zip(params, anchor_ema):
                    e.lerp_(_src_fp32(p), 1.0 / ANCHOR_TAU)
        if step + 1 >= ESWA_START:
            if eswa_ema is None:
                eswa_ema = [_src_fp32(p).clone() for p in params]
            else:
                a_e = 1.0 / ESWA_TAU
                for p, e in zip(params, eswa_ema):
                    e.lerp_(_src_fp32(p), a_e)
        if step + 1 >= ESWA_RMS_START:
            if eswa_rms_sq is None:
                eswa_rms_sq = [_src_fp32(p).square().sum(dim=1, keepdim=True) if p.ndim >= 2 else None for p in params]
            else:
                a_r = 1.0 / ESWA_RMS_TAU
                for p, r in zip(params, eswa_rms_sq):
                    if r is not None:
                        r.lerp_(_src_fp32(p).square().sum(dim=1, keepdim=True), a_r)
    apply_mlp_cubic_teleport(step + 1)
    if online_ppmi_acc is not None and (step + 1) == args.online_ppmi_step:
        dist.barrier()
        t_comp0 = time.perf_counter()
        online_ppmi_acc.reduce_ddp_to_rank0()
        if rank == 0:
            E_unit, dead_mask, tok_counts, build_meta = online_ppmi_acc.build_ppmi_unit_and_counts(
                dim=768, shift=args.online_ppmi_shift, power=args.online_ppmi_power, seed=42,
            )
            w_emb_new, emb_st = OnlineProcrustesPPMI.procrustes_align_weight(
                E_unit, model.embed.weight, dead_mask, tok_counts,
                alpha=args.online_ppmi_alpha, weight_mode=args.online_ppmi_weight, scale_mode=args.online_ppmi_scale,
            )
            w_head_new, head_st = OnlineProcrustesPPMI.procrustes_align_weight(
                E_unit, model.proj.weight, dead_mask, tok_counts,
                alpha=args.online_ppmi_alpha, weight_mode=args.online_ppmi_weight, scale_mode=args.online_ppmi_scale,
            )
            with torch.no_grad():
                model.embed.weight.copy_(w_emb_new)
                model.proj.weight.copy_(w_head_new)
            del E_unit, dead_mask, tok_counts, w_emb_new, w_head_new
            torch.cuda.empty_cache()
        else:
            online_ppmi_acc.free()
            build_meta, emb_st, head_st = {}, {}, {}
        online_ppmi_acc = None
        if world_size > 1:
            dist.broadcast(model.embed.weight.detach(), src=0)
            dist.broadcast(model.proj.weight.detach(), src=0)
        with torch.no_grad():
            if args.online_ppmi_alpha >= 1.0:
                for p_sw in (model.embed.weight, model.proj.weight):
                    st_sw = optimizer1.state.get(p_sw)
                    if st_sw is not None and "m" in st_sw:
                        st_sw["m"].zero_()
                        st_sw["v"].zero_()
                        st_sw["step"] = 0
            for p_sw in (model.embed.weight, model.proj.weight):
                idx_sw = param_idx[p_sw]
                eman.prev[idx_sw].copy_(p_sw.detach())
                eman.buf[idx_sw].zero_()
        dist.barrier()
        sw_compute_dt = time.perf_counter() - t_comp0
        print0(
            f"[ONLINE_PPMI_SWAP step={step + 1}] emb={emb_st} | head={head_st} | "
            f"build={build_meta} | compute={sw_compute_dt:.2f}s",
            console=True,
        )

torch.cuda.synchronize()
dist.barrier()
dist.destroy_process_group()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
