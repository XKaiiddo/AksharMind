"""LoRA (Low-Rank Adaptation) from scratch.

Freeze the base model; train only a low-rank update ``ΔW = (alpha/r) * B @ A``
beside selected linear layers. A is random, B starts at zero, so training
begins exactly at the base model's behaviour. Afterwards the update can be
merged back into the base weight for zero-extra-cost inference.

Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models"
(arXiv:2106.09685).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a trainable low-rank branch."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (x @ self.lora_a.T @ self.lora_b.T) * self.scaling
        return self.base(x) + update

    def merged_weight(self) -> torch.Tensor:
        """Base weight + LoRA update, as a single matrix."""
        return self.base.weight.data + self.scaling * (self.lora_b @ self.lora_a)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Fold the update into the base layer and return it (plain Linear)."""
        self.base.weight.data.copy_(self.merged_weight())
        self.lora_b.zero_()
        return self.base


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_names: tuple[str, ...] = ("q_proj", "v_proj"),
) -> int:
    """Replace named linear layers with LoRA versions. Returns count replaced.

    The LM head / embedding is never wrapped: with tied embeddings that would
    silently change the embedding table too.
    """
    # Freeze the entire base first; only LoRA matrices created below train.
    for param in model.parameters():
        param.requires_grad = False
    replaced = 0
    for module in model.modules():
        for name in target_names:
            child = getattr(module, name, None)
            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced += 1
    return replaced


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
