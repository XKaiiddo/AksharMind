"""Training-stability tools: z-loss, logit softcapping, spike detection.

    z-loss (PaLM):  L_z = c * logsumexp(logits)**2,  c ~ 1e-4
                    keeps the softmax normaliser near 1, prevents drift.
    softcap (Gemma-2): logits' = cap * tanh(logits / cap)
    grad clipping:  scale grads by max_norm / ||g|| when ||g|| > max_norm
"""

from __future__ import annotations

import statistics

import torch


def z_loss(logits: torch.Tensor, coefficient: float = 1e-4) -> torch.Tensor:
    return coefficient * (torch.logsumexp(logits.float(), dim=-1) ** 2).mean()


def logit_softcap(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    return cap * torch.tanh(logits / cap)


def clip_grad_norm_(parameters, max_norm: float = 1.0) -> float:
    """Clip by global norm; returns the pre-clip norm."""
    params = [p for p in parameters if p.grad is not None]
    total = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params))
    norm = float(total)
    if norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        for p in params:
            p.grad.mul_(scale)
    return norm


class LossSpikeDetector:
    """Flag a loss that jumps far above its recent rolling median."""

    def __init__(self, window: int = 50, factor: float = 1.5,
                 min_history: int = 10) -> None:
        self.window = window
        self.factor = factor
        self.min_history = min_history
        self.history: list[float] = []

    def update(self, loss: float) -> bool:
        """Record a loss; return True if it looks like a spike."""
        spike = False
        if len(self.history) >= self.min_history:
            median = statistics.median(self.history[-self.window:])
            spike = loss > median * self.factor
        self.history.append(loss)
        return spike


def wsd_learning_rate(step: int, total_steps: int, peak_lr: float,
                      warmup_steps: int, decay_fraction: float = 0.1,
                      min_lr_ratio: float = 0.0) -> float:
    """Warmup-Stable-Decay schedule (MiniCPM): linear warmup, constant,
    then linear decay over the last ``decay_fraction`` of steps."""
    if step < warmup_steps:
        return peak_lr * step / max(1, warmup_steps)
    decay_start = int(total_steps * (1 - decay_fraction))
    if step < decay_start:
        return peak_lr
    progress = (step - decay_start) / max(1, total_steps - decay_start)
    return peak_lr * (1 - progress * (1 - min_lr_ratio))
