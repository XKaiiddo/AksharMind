"""Muon optimizer for 2-D weight matrices (Jordan et al. 2024).

Muon orthogonalises the momentum update with a Newton-Schulz iteration,
so every singular value of the update becomes ~1:

    G = grad;  B = momentum buffer;  O = NewtonSchulz(B)
    W -= lr * sqrt(max(1, rows/cols)) * O      (aspect-ratio scaling)

Use Muon for hidden 2-D matrices and AdamW for embeddings, norms and the
LM head -- the standard hybrid recipe. Embeddings trained with Muon tend
to underperform, hence the split.
"""

from __future__ import annotations

import torch


def newton_schulz_orthogonalize(matrix: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal polar factor UV^T of a 2-D matrix."""
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2-D")
    a, b, c = 3.4445, -4.7750, 2.0315  # tuned quintic coefficients
    x = matrix.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    return x.T if transposed else x


class Muon(torch.optim.Optimizer):
    """Muon for 2-D parameters only; pair with AdamW for the rest."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 weight_decay: float = 0.0, nesterov: bool = True) -> None:
        defaults = dict(lr=lr, momentum=momentum,
                        weight_decay=weight_decay, nesterov=nesterov)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError("Muon only supports 2-D parameters; "
                                     "use AdamW for embeddings/norms/head")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - group["momentum"])
                update = p.grad.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                ortho = newton_schulz_orthogonalize(update)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(ortho.to(p.dtype), alpha=-group["lr"] * scale)
        return loss


def split_muon_adamw(model: torch.nn.Module) -> tuple[list, list]:
    """(muon_params, adamw_params): hidden 2-D matrices vs everything else."""
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
            muon.append(p)
        else:
            adamw.append(p)
    return muon, adamw
