import argparse
import math
import os
import torch
from hyperball import hyperball_step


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
