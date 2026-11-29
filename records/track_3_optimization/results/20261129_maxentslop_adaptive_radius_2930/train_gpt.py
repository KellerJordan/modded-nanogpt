"""Track 3 MaxEntSlop MuonH (#368) trainer.

Direction preparation is separate from the hyperball weight update.
"""

import os
import sys
import argparse
from dataclasses import dataclass

import numpy as np

with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import time
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist


def hyperball_step(W: Tensor, direction: Tensor, lr: float, eps: float = 1e-10) -> Tensor:
    """Take the ordinary H step; preserve the upstream scalar operation order."""
    p_norm = W.norm()
    u_norm = direction.norm()
    new_param = W - lr * direction * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(new_param.norm(), min=eps)
    return new_param / new_norm * p_norm

import argparse
import math
import os
import torch


def combined_frobenius_norm(matrices):
    return torch.stack([m.to(torch.float64 if m.dtype == torch.float64 else torch.float32).square().sum()
                        for m in matrices]).sum().sqrt()


def adaptive_radius_arguments(family):
    heavy = family == 'heavyball'
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden_optimizer', choices=['baseline', 'adaptive_radius'], default='baseline')
    parser.add_argument('--train_steps', type=int, default=None)
    parser.add_argument('--onset', type=int, default=716 if heavy else 0)
    parser.add_argument('--rho', type=float, default=.72 if heavy else .4406592755896758)
    parser.add_argument('--peak_lr', type=float, default=.018)
    parser.add_argument('--initial_radius', type=float, default=1.681792830507429 if heavy else 1.)
    parser.add_argument('--seed', type=int, default=None)
    if heavy:
        parser.add_argument('--beta', type=float, default=.95)
    args = parser.parse_args()
    if args.train_steps is None:
        args.train_steps = (3205 if heavy else 4760) if args.hidden_optimizer == 'adaptive_radius' else (3325 if heavy else 4875)
    if args.hidden_optimizer == 'adaptive_radius':
        if args.seed is None:
            args.seed = 151400 if heavy else 0
        configure_adaptive_radius_runtime(args, highest=not heavy)
    return args


def configure_adaptive_radius_runtime(args, *, highest=False):
    if not 0 <= args.onset < args.train_steps or not math.isfinite(args.initial_radius) or args.initial_radius <= 0:
        raise ValueError('Adaptive radius requires a valid onset and positive initial radius')
    if torch.cuda.is_initialized():
        raise RuntimeError('Configure adaptive-radius runtime before CUDA initialization')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8') != ':4096:8':
        raise RuntimeError('Adaptive radius requires CUBLAS_WORKSPACE_CONFIG=:4096:8')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['TORCHINDUCTOR_DETERMINISTIC'] = '1'
    import torch._inductor.config as inductor
    inductor.deterministic = True
    inductor.max_autotune = False
    inductor.max_autotune_gemm = False
    inductor.coordinate_descent_tuning = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.set_float32_matmul_precision('highest' if highest else 'high')
    torch.use_deterministic_algorithms(True)


class AdaptiveRadiusHyperball:
    """Use AdamH/MuonH directions to adapt radii and apply the hyperball update.

    Providers expose prepare_directions(), which advances optimizer history
    without moving weights. Their step() is never called by this wrapper.
    """
    def __init__(self, direction_optimizers, named_weights, rho, onset):
        if not math.isfinite(rho) or rho < 0 or type(onset) is not int or onset < 0:
            raise ValueError('rho/onset must be finite and nonnegative')
        self.direction_optimizers = list(direction_optimizers)
        self.named_weights = dict(named_weights)
        self.param_groups = [g for opt in self.direction_optimizers for g in opt.param_groups]
        if set(self.named_weights.values()) != {p for g in self.param_groups for p in g['params']}:
            raise ValueError('Name exactly the hidden matrices across all optimizers')
        self.rho, self.onset, self.updates = rho, onset, 0

    @torch.no_grad()
    def step(self):
        weights = list(self.named_weights.values())
        gradients = {w: w.grad.detach() for w in weights}
        directions = self._prepare_directions_once()
        learning_rates = {w: g['lr'] for g in self.param_groups for w in g['params']}
        ordinary_displacement_norm = combined_frobenius_norm([
            hyperball_step(w, directions[w], learning_rates[w]) - w for w in weights])
        active_rho = self.rho if self.updates >= self.onset else 0.
        radii, new_radii, radius_change_norm = self._compute_new_radii(
            weights, gradients, ordinary_displacement_norm, active_rho)
        self._apply_radius_and_hyperball_step(radii, new_radii, directions, learning_rates, active_rho)
        self.updates += 1
        self.metrics = dict(radius_change_norm=radius_change_norm,
                            base_displacement_norm=ordinary_displacement_norm.item(),
                            ordinary_updates=self.updates)

    def _prepare_directions_once(self):
        directions = {}
        for optimizer in self.direction_optimizers:
            directions.update(optimizer.prepare_directions())
        return directions

    def _compute_new_radii(self, weights, gradients, ordinary_displacement_norm, rho):
        """Radius SGD, normalized jointly across all hidden matrices; no weight edits."""
        radii = {w: w.norm() for w in weights}
        if not torch.stack([torch.isfinite(r) & (r > 0) for r in radii.values()]).all():
            raise FloatingPointError('Invalid incoming radius')
        # dL/dr = <W / ||W||, dL/dW>, evaluated before either weight update.
        radius_gradients = {w: ((w / radii[w]) * gradients[w]).sum() for w in weights}
        radius_gradient_norm = combined_frobenius_norm(radius_gradients.values())
        gradient_floor = max(1e-20, 1e-6 * combined_frobenius_norm(gradients.values()).item())
        if not torch.isfinite(radius_gradient_norm) or not torch.isfinite(ordinary_displacement_norm):
            raise FloatingPointError('Nonfinite radial gradient or ordinary displacement')
        step_scale = torch.where(radius_gradient_norm > gradient_floor,
                                rho * ordinary_displacement_norm / radius_gradient_norm.clamp_min(gradient_floor), 0.)
        changes = {w: -step_scale * q for w, q in radius_gradients.items()}
        new_radii = {w: radii[w] + changes[w] for w in weights}
        if not torch.stack([torch.isfinite(r) & (r > 0) for r in new_radii.values()]).all():
            raise FloatingPointError('Updated radius must be finite and positive; no clamp')
        return radii, new_radii, combined_frobenius_norm(changes.values()).item()

    def _apply_radius_and_hyperball_step(self, radii, new_radii, directions, learning_rates, rho):
        for w in radii:
            if rho:
                w.mul_(new_radii[w] / radii[w])
            w.copy_(hyperball_step(w, directions[w], learning_rates[w]))

    def zero_grad(self, set_to_none=True):
        for optimizer in self.direction_optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return dict(mode='adaptive_radius', names=list(self.named_weights), rho=self.rho, onset=self.onset,
                    updates=self.updates, optimizers=[o.state_dict() for o in self.direction_optimizers],
                    optimizer_steps=[getattr(o, '_step', None) for o in self.direction_optimizers])

    def load_state_dict(self, saved):
        if (saved['mode'], saved['names'], saved['rho'], saved['onset']) != ('adaptive_radius', list(self.named_weights), self.rho, self.onset):
            raise ValueError('Adaptive radius checkpoint protocol differs')
        if len(saved['optimizers']) != len(self.direction_optimizers):
            raise ValueError('Optimizer grouping differs')
        for optimizer, state, clock in zip(self.direction_optimizers, saved['optimizers'], saved['optimizer_steps']):
            for current, restored in zip(optimizer.param_groups, state['param_groups']):
                if any(current.get(k) != restored.get(k) for k in ('kernel_start', 'kernel_end')):
                    raise ValueError('Fixed momentum kernels differ')
            optimizer.load_state_dict(state)
            if clock is not None:
                optimizer._step = clock
        self.param_groups = [g for o in self.direction_optimizers for g in o.param_groups]
        self.updates = saved['updates']


# Parse arguments (must handle torchrun's extra args)
parser = argparse.ArgumentParser()
parser.add_argument("--warmup_end", type=int, default=100,
                    help="End of the linear warmup phase (Phase 1). LR ramps 0 -> peak_lr on [0, warmup_end).")
parser.add_argument("--plateau_end", type=int, default=200,
                    help="End of an optional constant plateau at peak_lr (Phase 2). If set (>warmup_end), LR is held at peak_lr on [warmup_end, plateau_end), then the fast-decay phase runs on [plateau_end, fast_decay_end). Default = warmup_end (no plateau).")
parser.add_argument("--fast_decay_end", type=int, default=1750,
                    help="End of the fast-decay phase (Phase 3); tune together with floor_lr.")
parser.add_argument("--peak_lr", type=float, default=0.030,
                    help="MuonH LR at the top of the schedule (end of warmup / on the plateau).")
parser.add_argument("--floor_lr", type=float, default=0.006,
                    help="MuonH LR at the end of the fast-decay phase (start of the slow-decay phase).")
parser.add_argument("--min_lr", type=float, default=None,
                    help="MuonH LR at the very end of training (end of the slow-decay phase).")
parser.add_argument("--slow_decay_schedule", type=str, default="linear",
                    choices=["linear", "cosine", "minus_sqrt"],
                    help="Decay shape used in the slow-decay phase (Phase 4): floor_lr -> min_lr.")
parser.add_argument("--train_steps", type=int, default=None, help="Total training steps (adaptive radius: 2930; baseline: 3125)")
parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility (None = unseeded)")
parser.add_argument("--fast_decay_exponent", type=float, default=0.6,
                    help="Power exponent used in the fast-decay phase (peak_lr -> floor_lr). 1.0 = linear, <1.0 = concave (fast drop then slow), >1.0 = convex.")
parser.add_argument("--hidden_optimizer", choices=["baseline", "adaptive_radius"], default="baseline")
parser.add_argument("--beta", type=float, default=.95)
parser.add_argument("--initial_radius", type=float, default=1.)
parser.add_argument("--onset", type=int, default=650)
parser.add_argument("--rho", type=float, default=.72)
parser.add_argument("--kernel_start", type=float, nargs=4, default=[90., 3.7153849427, .07235, .03235])
parser.add_argument("--kernel_end", type=float, nargs=4, default=[24.05, 2.3411333904, .137, .087])
args, _ = parser.parse_known_args()
if args.train_steps is None:
    args.train_steps = 2930 if args.hidden_optimizer == 'adaptive_radius' else 3125
if args.min_lr is None:
    args.min_lr = .0005018182 if args.hidden_optimizer == 'adaptive_radius' else 0.
if args.hidden_optimizer == 'adaptive_radius':
    if args.seed is None:
        args.seed = 0
    configure_adaptive_radius_runtime(args)

WARMUP_END = args.warmup_end
PLATEAU_END = args.plateau_end if args.plateau_end is not None else args.warmup_end
FAST_DECAY_END = args.fast_decay_end
PEAK_LR = args.peak_lr
FLOOR_LR = args.floor_lr
MIN_LR = args.min_lr
SLOW_DECAY_SCHEDULE = args.slow_decay_schedule
TRAIN_STEPS = args.train_steps
SEED = args.seed
FAST_DECAY_EXPONENT = args.fast_decay_exponent

MAXENTSLOP_START = 750                      # first step that uses a momentum kernel; before it, ordinary Nesterov momentum
MAXENTSLOP_ANNEAL_STEPS = TRAIN_STEPS - MAXENTSLOP_START
MAXENTSLOP_HISTORY_LENGTH = 256             # how many past gradients each parameter keeps = the length of a momentum kernel
RADIAL_TO_TANGENT_RATIO = 0.044             # retained signed radial length / tangent Frobenius norm

# I call a "momentum kernel" the weights that we assign to lagged gradients.
# At lag t (t = 0 is the current gradient), EMA momentum has kernel weight (1 - beta) * beta**t.
# To calculate momentum, we just do np.dot(momentum_kernel, gradient_history).
MomentumKernel = torch.Tensor      # 1-D float32, length MAXENTSLOP_HISTORY_LENGTH, entry t = weight of the lag-t gradient

@dataclass(frozen=True)
class MomentumDesiderata:
    """We numerically solve for momentum kernels that have certain properties. Just a bookkeeping class to track the desiderata.

    mean_lag:             sum_k k * kernel[k], the mean age in steps of the gradients the direction averages over.
    log_moment:           sum_k log(1 + k) * kernel[k], the mean log-age; together with mean_lag it fixes how
                          the weight is spread between recent and old gradients.
    newest_weight:        kernel[0], the weight of the current gradient.
    second_newest_weight: kernel[1], the weight of the previous gradient.
    length:               number of kernel entries (ages 0 .. length-1).
    Always also imposed: the weights sum to 1, and sum_k (-1)**k * kernel[k] = 0, so a gradient that flips sign
    every step (a period-2 oscillation) contributes nothing to the direction.
    """
    mean_lag: float
    log_moment: float
    newest_weight: float
    second_newest_weight: float
    length: int = MAXENTSLOP_HISTORY_LENGTH

def solve_for_momentum_kernel_given_desiderata(d: MomentumDesiderata) -> MomentumKernel:
    """Maximum-entropy momentum kernel meeting the desiderata exactly.

    kernel[0] and kernel[1] are set to the two requested weights. Entries for ages k >= 2 maximise the entropy
    -sum(w log w) subject to the four equalities (sum, zero period-2 response, mean_lag, log_moment). The maximiser
    has the exponential-family form w[k] = exp(a + b*(-1)**k + c*k + d*log(1+k)); its four multipliers are found by
    Newton's method on the convex dual with a backtracking line search, to machine precision in a few dozen steps.
    """
    k = np.arange(2, d.length, dtype=float)
    feats = np.vstack([(-1.0) ** k, k, np.log1p(k)])                       # 3 x (length - 2)
    w0, w1 = d.newest_weight, d.second_newest_weight
    mass = 1.0 - w0 - w1                                                     # weight left for ages >= 2
    target = np.array([-(w0 - w1), d.mean_lag - w1, d.log_moment - w1 * np.log(2.0)]) / mass
    scale = np.ptp(feats, axis=1)                                            # condition the features
    F_, t = feats / scale[:, None], target / scale
    def dual(lam):
        z = F_.T @ lam
        return z.max() + np.log(np.exp(z - z.max()).sum()) - lam @ t
    lam = np.zeros(3)
    for _ in range(500):
        z = F_.T @ lam
        p = np.exp(z - z.max()); p /= p.sum()                                # tail weights, normalised to 1
        grad = F_ @ p - t
        if np.max(np.abs(grad)) < 1e-14:
            break
        hess = (F_ * p) @ F_.T - np.outer(F_ @ p, F_ @ p)
        step = -np.linalg.solve(hess, grad)
        f0, a = dual(lam), 1.0
        while dual(lam + a * step) > f0 + 1e-4 * a * (grad @ step) and a > 1e-10:
            a *= 0.5
        lam = lam + a * step
    z = F_.T @ lam
    p = np.exp(z - z.max()); p /= p.sum()
    w = np.concatenate([[w0, w1], mass * p])
    ages = np.arange(d.length)
    check = np.array([w.sum(), ((-1.0) ** ages) @ w, ages @ w, np.log1p(ages) @ w])
    assert np.allclose(check, [1.0, 0.0, d.mean_lag, d.log_moment], rtol=0.0, atol=1e-9), check
    assert w.min() > 0.0 and len(w) == d.length, (w.min(), len(w))
    return torch.as_tensor(w, dtype=torch.float32)

# I tuned the desiderata for an early momentum kernel and the ending momentum kernel. We solve for each.
# For checkpoints in the middle, we linearly interpolate.
# (The solve reproduces the kernels the n=8 runs used, stored as literals in the submitted logs' script, to 5e-12.)
EARLY_MOMENTUM_DESIDERATA = MomentumDesiderata(mean_lag=90.0, log_moment=3.7153849427, newest_weight=0.07235, second_newest_weight=0.02235)
LATE_MOMENTUM_DESIDERATA = MomentumDesiderata(mean_lag=24.05, log_moment=2.3786333904, newest_weight=0.137, second_newest_weight=0.087)
early_momentum_kernel = solve_for_momentum_kernel_given_desiderata(EARLY_MOMENTUM_DESIDERATA)
late_momentum_kernel = solve_for_momentum_kernel_given_desiderata(LATE_MOMENTUM_DESIDERATA)

def momentum_anneal_fraction(step: int) -> float:
    """Position of `step` in the anneal: 0 at MAXENTSLOP_START (early kernel), 1 at step TRAIN_STEPS. The last executed
    update is step TRAIN_STEPS - 1, so the late kernel is approached over the fixed clock and not quite reached."""
    return min(1.0, max(0.0, (step - MAXENTSLOP_START) / MAXENTSLOP_ANNEAL_STEPS))

def interpolate_momentum_kernels(early_momentum_kernel: MomentumKernel, late_momentum_kernel: MomentumKernel,
                                 fraction: float) -> MomentumKernel:
    """The kernel in force at a step: the entrywise linear interpolation (1 - fraction) * early + fraction * late."""
    return early_momentum_kernel.lerp(late_momentum_kernel, fraction)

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
    files = sorted(Path.cwd().glob(filename_pattern))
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

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations, not optimizing for wallclock speed
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

class RawGradientHistory:
    """The last `length` raw gradients of one parameter, oldest overwritten first.

    `buffer` is a (length, numel) float32 tensor, one flattened gradient per row. Rows are written cyclically:
    the gradient of step s lives in row s % length, so `newest_row` holds the age-0 gradient, the row before it
    the age-1 gradient, and so on, wrapping around. Rows not yet written (the first `length` steps) are zero.
    """
    def __init__(self, length: int, numel: int, device: torch.device):
        self.length = length
        self.buffer = torch.zeros(length, numel, dtype=torch.float32, device=device)
        self.newest_row = length - 1          # so the first push lands in row 0

    def push(self, grad: Tensor) -> None:
        """Record this step's gradient as the age-0 entry."""
        self.newest_row = (self.newest_row + 1) % self.length
        self.buffer[self.newest_row].copy_(grad.flatten().float())

@torch.compile
def _weighted_sum_over_history(momentum_kernel: MomentumKernel, buffer: Tensor, newest_row: int) -> Tensor:
    length = buffer.size(0)
    row_ages = (newest_row - torch.arange(length, device=buffer.device)) % length   # age of the gradient in each row
    return momentum_kernel[row_ages] @ buffer

def apply_momentum_kernel_to_raw_gradient_history(momentum_kernel: MomentumKernel,
                                                  raw_gradient_history: RawGradientHistory) -> Tensor:
    """The momentum direction: sum over ages k of momentum_kernel[k] * (the gradient k steps old). Shape (numel,)."""
    return _weighted_sum_over_history(momentum_kernel, raw_gradient_history.buffer, raw_gradient_history.newest_row)

@torch.compile
def muon_update_maxentslop(grad: Tensor, momentum_direction: Tensor) -> Tensor:
    """MuonH's update from a momentum direction: Newton-Schulz orthogonalisation and the aspect-ratio scale, as in muon_update."""
    update = zeropower_via_newtonschulz5(momentum_direction.view_as(grad))
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

class MuonH(torch.optim.Optimizer):
    """MuonH: same Newton-Schulz orthogonalised direction as Muon, applied via a Frobenius-
    norm-preserving hyperball projection. Used here for ALL hidden 2D weight matrices —
    q, k, v, mlp.fc, attn.proj, mlp.proj — under non-zero (Kaiming-derived) init."""
    def __init__(self, params, lr=0.014, mu=0.95, kernel_start=None, kernel_end=None):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu, kernel_start=kernel_start, kernel_end=kernel_end)
        super().__init__(params, defaults)
        self._step = 0
        self.early_momentum_kernel = early_momentum_kernel
        self.late_momentum_kernel = late_momentum_kernel
        if kernel_start is not None:
            self.early_momentum_kernel = solve_for_momentum_kernel_given_desiderata(MomentumDesiderata(*kernel_start))
        if kernel_end is not None:
            self.late_momentum_kernel = solve_for_momentum_kernel_given_desiderata(MomentumDesiderata(*kernel_end))
        self.history_length = MAXENTSLOP_HISTORY_LENGTH

    @torch.no_grad()
    def prepare_directions(self):
        """Advance owned history once; broadcast directions, not updated weights."""
        directions = {}
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            for i, p in enumerate(params):
                if i % world_size == rank:
                    state = self.state[p]
                    if "momentum" not in state:
                        state["momentum"] = torch.zeros_like(p)
                        state["history"] = RawGradientHistory(self.history_length, p.numel(), p.device)
                    state["history"].push(p.grad)
                    if self._step >= MAXENTSLOP_START:
                        if "early_kernel_gpu" not in state:
                            state["early_kernel_gpu"] = self.early_momentum_kernel.to(device=p.device)
                            state["late_kernel_gpu"] = self.late_momentum_kernel.to(device=p.device)
                        momentum_kernel = interpolate_momentum_kernels(
                            state["early_kernel_gpu"], state["late_kernel_gpu"], momentum_anneal_fraction(self._step))
                        momentum_direction = apply_momentum_kernel_to_raw_gradient_history(momentum_kernel, state["history"])
                        momentum_sum = momentum_direction.view_as(p).float()
                        parameter = p.float()
                        parameter_norm_squared = parameter.square().sum()
                        radial_coefficient = (momentum_sum * parameter).sum() / parameter_norm_squared
                        tangent = momentum_sum - radial_coefficient * parameter
                        target_coefficient = (RADIAL_TO_TANGENT_RATIO * torch.sign(radial_coefficient)
                                              * tangent.norm() / parameter_norm_squared.sqrt())
                        momentum_direction = (tangent + target_coefficient * parameter).flatten()
                        update = muon_update_maxentslop(p.grad, momentum_direction)
                    else:
                        update = muon_update(p.grad.clone(), state["momentum"], mu=group["mu"])
                else:
                    update = torch.empty_like(p, dtype=torch.bfloat16)
                dist.broadcast(update, src=i % world_size)
                directions[p] = update
        self._step += 1

        return directions

    @torch.no_grad()
    def step(self):
        directions = self.prepare_directions()
        for group in self.param_groups:
            for W in group["params"]:
                if W in directions:
                    W.copy_(hyperball_step(W, directions[W], group["lr"]))


########################################
#     Fast-Slow-Decay LR Schedule      #
########################################

def fast_slow_decay_lr(step: int,
                       max_iters: int,
                       warmup_end: int,
                       fast_decay_end: int,
                       peak_lr: float,
                       floor_lr: float,
                       min_lr: float,
                       slow_decay_schedule: str = "linear",
                       fast_decay_exponent: float = 1.0,
                       plateau_end: int = None) -> float:
    """Fast-slow-decay MuonH learning-rate schedule (four phases).

    Phase 1 Warmup      [0, warmup_end):
        linear from 0 to peak_lr
    Phase 2 Plateau     [warmup_end, plateau_end):
        hold at peak_lr (only if plateau_end > warmup_end)
    Phase 3 Fast decay  [plateau_end, fast_decay_end):
        peak_lr -> floor_lr along y = peak_lr + (floor_lr - peak_lr) * progress**fast_decay_exponent.
        With fast_decay_exponent < 1.0 this is *concave*: LR drops fast at the
        start of the phase, then flattens toward floor_lr -- the "fast" half of
        the fast-slow decay.
    Phase 4 Slow decay  [fast_decay_end, max_iters]:
        floor_lr -> min_lr along `slow_decay_schedule` (linear / cosine / minus_sqrt).
        Long and gentle -- the "slow" half.
    """
    if plateau_end is None or plateau_end < warmup_end:
        plateau_end = warmup_end
    if step < warmup_end:
        # Phase 1: linear warmup from 0 to peak_lr
        return peak_lr * (step + 1) / warmup_end
    elif step < plateau_end:
        # Phase 2: constant plateau at peak_lr
        return peak_lr
    elif step < fast_decay_end:
        # Phase 3: fast-decay (power) descent from peak_lr to floor_lr
        progress = (step - plateau_end) / (fast_decay_end - plateau_end)
        if fast_decay_exponent == 1.0:
            frac = progress
        elif progress <= 0.0:
            frac = 0.0
        else:
            frac = progress ** fast_decay_exponent
        return peak_lr + (floor_lr - peak_lr) * frac
    else:
        # Phase 4: slow-decay from floor_lr to min_lr
        total_slow = max_iters - fast_decay_end
        progress = (step - fast_decay_end) / total_slow  # 0 -> 1
        progress = min(max(progress, 0.0), 1.0)
        if slow_decay_schedule == "linear":
            coeff = 1.0 - progress
        elif slow_decay_schedule == "cosine":
            coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        elif slow_decay_schedule == "minus_sqrt":
            coeff = 1.0 - math.sqrt(progress)
        else:
            raise ValueError(f"Unknown slow_decay_schedule: {slow_decay_schedule}")
        return min_lr + coeff * (floor_lr - min_lr)


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

if args.hidden_optimizer == 'adaptive_radius':
    muon_update = torch.compile(muon_update._torchdynamo_orig_callable, fullgraph=True, dynamic=False)
    muon_update_maxentslop = torch.compile(muon_update_maxentslop._torchdynamo_orig_callable, fullgraph=True, dynamic=False)

# Optional deterministic seeding (per-rank offset so ranks see different data / init dropout, but
# runs with the same --seed produce the same result end-to-end).
if SEED is not None:
    import random as _py_random
    _rank = dist.get_rank()
    _rank_seed = SEED if args.hidden_optimizer == 'adaptive_radius' else SEED + _rank
    _py_random.seed(_rank_seed)
    try:
        import numpy as _np
        _np.random.seed(_rank_seed)
    except Exception:
        pass
    torch.manual_seed(_rank_seed)
    torch.cuda.manual_seed_all(_rank_seed)

# logging setup
if dist.get_rank() == 0:
    os.makedirs("logs", exist_ok=True)
    _seed_tag = f"_seed{SEED}" if SEED is not None else ""
    _steps_tag = f"_steps{TRAIN_STEPS}" if TRAIN_STEPS != 3100 else ""
    _exp_tag = f"_exp{FAST_DECAY_EXPONENT}" if FAST_DECAY_EXPONENT != 1.0 else ""
    _plateau_tag = f"_plateauEnd{PLATEAU_END}" if PLATEAU_END != WARMUP_END else ""
    logfile = (f"logs/muonh_fsd_maxentslop_warm{WARMUP_END}{_plateau_tag}_peak{PEAK_LR}"
               f"_fastEnd{FAST_DECAY_END}_floor{FLOOR_LR}_slow{SLOW_DECAY_SCHEDULE}"
               f"{_exp_tag}{_steps_tag}{_seed_tag}.txt")
    print(logfile)
def print0(s, console=False, log=True):
    if dist.get_rank() == 0:
        if console:
            print(s)
        if log:
            with open(logfile, "a") as f:
                print(s, file=f)

# we begin by logging this file itself
print0(code)
print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
       + f" on {torch.cuda.get_device_name(device)} with world_size {dist.get_world_size()}")
print0(f"Config: warmup_end={WARMUP_END}, plateau_end={PLATEAU_END}, peak_lr={PEAK_LR},"
       f" fast_decay_end={FAST_DECAY_END}, floor_lr={FLOOR_LR},"
       f" min_lr={MIN_LR}, slow_decay_schedule={SLOW_DECAY_SCHEDULE},"
       f" fast_decay_exponent={FAST_DECAY_EXPONENT},"
       f" train_steps={TRAIN_STEPS}, seed={SEED}")
print0(f"MaxEntSlop: history_length={MAXENTSLOP_HISTORY_LENGTH}, start={MAXENTSLOP_START}, "
       f"early kernel {EARLY_MOMENTUM_DESIDERATA}, late kernel {LATE_MOMENTUM_DESIDERATA}")
print0("="*100)

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
mbs = 64
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)

########################################
#       Init & Optim Hyperparams       #
########################################

# we want to minimize this while still reaching 3.28 val loss
train_steps = TRAIN_STEPS
assert WARMUP_END <= PLATEAU_END < FAST_DECAY_END < train_steps, \
    f"Require warmup_end <= plateau_end < fast_decay_end < train_steps; got {WARMUP_END}, {PLATEAU_END}, {FAST_DECAY_END}, {train_steps}"

# initialize model parameters (same as #37)
for name, p in model.named_parameters():
    w = p.data
    if name.endswith("weight"):
        if "embed" in name:
            w.normal_()  # default torch init
        else:
            w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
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
    if args.hidden_optimizer == "adaptive_radius" and name.startswith("blocks.") and p.ndim == 2:
        w.mul_(args.initial_radius)

# create the optimizer(s)
# AdamW (aux) is FIXED at #37 baseline settings
optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.910),
                    dict(params=[model.proj.weight], lr=0.0064),
                    dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.0195)],
                   betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
# MuonH: base lr set to 1.0 so the fast-slow-decay schedule returns absolute LRs.
muonh_params = [p for p in model.blocks.parameters() if p.ndim == 2]
if args.hidden_optimizer == 'adaptive_radius':
    optimizer2 = MuonH(muonh_params, lr=1., mu=args.beta,
                      kernel_start=args.kernel_start, kernel_end=args.kernel_end)
    hidden_optimizer = AdaptiveRadiusHyperball(
        [optimizer2], {name: W for name, W in model.blocks.named_parameters() if W.ndim == 2},
        rho=args.rho, onset=args.onset)
else:
    optimizer2 = MuonH(muonh_params, lr=1.0)
    hidden_optimizer = optimizer2
optimizers = [optimizer1, hidden_optimizer]
assert set(p for opt in optimizers for group in opt.param_groups
           for p in group["params"]) == set(model.parameters())
for opt in optimizers:
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]

# LR schedule:
#   - AdamW (aux): FIXED at #37 baseline (cooldown_frac=0.85, linear decay)
#   - MuonH: four-phase fast-slow-decay schedule
#       Phase 1 Warmup      [0, warmup_end):        linear 0 -> peak_lr
#       Phase 2 Plateau     [warmup_end, plateau_end):  hold at peak_lr
#       Phase 3 Fast decay  [plateau_end, fast_decay_end): power decay peak_lr -> floor_lr
#       Phase 4 Slow decay  [fast_decay_end, train_steps]: slow_decay_schedule floor_lr -> min_lr
def set_hparams(step):
    progress = step / train_steps
    assert 0 <= progress < 1

    # --- AdamW schedule: fixed baseline (cooldown_frac=0.85) ---
    aux_cooldown_frac = 0.85
    for group in optimizer1.param_groups:
        if progress < 1 - aux_cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / aux_cooldown_frac
        group["lr"] = group["initial_lr"] * eta

    # --- MuonH schedule: four-phase fast-slow-decay ---
    muon_lr = fast_slow_decay_lr(step, train_steps,
                                 warmup_end=WARMUP_END,
                                 fast_decay_end=FAST_DECAY_END,
                                 peak_lr=PEAK_LR,
                                 floor_lr=FLOOR_LR,
                                 min_lr=MIN_LR,
                                 slow_decay_schedule=SLOW_DECAY_SCHEDULE,
                                 fast_decay_exponent=FAST_DECAY_EXPONENT,
                                 plateau_end=PLATEAU_END)
    for group in optimizer2.param_groups:
        # initial_lr is 1.0, so this is exactly muon_lr
        group["lr"] = group["initial_lr"] * muon_lr

########################################
#        Training and Validation       #
########################################

train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
for p in model.parameters():
    dist.broadcast(p.detach(), 0)
# start the clock
training_time = 0
last_val_step = 0
dist.barrier()
t0 = time.perf_counter()
for step in range(train_steps + 1):

    # --------------- VALIDATION SECTION -----------------
    dense = 3000 <= step <= train_steps and step % 5 == 0
    if step == train_steps or step % 125 == 0 or dense:
        # stop the clock
        dist.barrier()
        time_since_last_val = time.perf_counter() - t0
        step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
        last_val_step = step
        training_time += time_since_last_val
        model.eval()
        val_loss = 0
        with torch.no_grad():
            assert len(val_inputs) % mbs == 0
            for i in range(len(val_inputs) // mbs):
                val_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
        dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
        val_loss /= val_tokens
        print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
               + f" step_avg:{1000*step_avg:.2f}ms", console=True)
        if args.hidden_optimizer == 'adaptive_radius' and step == train_steps:
            print0(f'final_val_loss:{val_loss.item():.17g}', console=True)
        model.train()
        # start the clock again
        dist.barrier()
        t0 = time.perf_counter()

    if step == train_steps:
        break

    # --------------- TRAINING SECTION -----------------
    inputs, targets = next(train_loader)
    # accumulate across microbatches in case we are running with fewer than 8 gpus
    assert len(inputs) % mbs == 0
    for i in range(len(inputs) // mbs):
        model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, name
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

    # set optimization hyperparameters and take a step
    set_hparams(step)
    for opt in optimizers:
        opt.step()
    model.zero_grad(set_to_none=True)
    approx_training_time = training_time + (time.perf_counter() - t0)
    print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
           + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
