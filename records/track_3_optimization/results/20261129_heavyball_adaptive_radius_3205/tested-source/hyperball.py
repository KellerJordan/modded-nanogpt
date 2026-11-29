"""The literal norm-preserving weight map, separate from optimizer history."""
import torch
from torch import Tensor


def hyperball_step(W: Tensor, direction: Tensor, lr: float, eps: float = 1e-10) -> Tensor:
    """Take the ordinary H step; preserve the upstream scalar operation order."""
    p_norm = W.norm()
    u_norm = direction.norm()
    new_param = W - lr * direction * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(new_param.norm(), min=eps)
    return new_param / new_norm * p_norm
