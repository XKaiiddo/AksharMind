"""Training utilities: LR schedule, optimiser groups, checkpoints.

Kept separate from the CLI scripts so every piece is unit-testable and so the
notebook, the pretraining script and the SFT script all share one recipe.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .config import ModelConfig
from .model import LanguageModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_at(
    step: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """Linear warmup, then cosine decay to ``min_lr``.

    The schedule must be planned against the *actual* token budget: a cosine
    that ends long after training stops leaves the model undertrained, and
    one that ends early wastes the remaining steps at the floor.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (peak_lr - min_lr)


def build_optimizer(
    model: LanguageModel,
    *,
    peak_lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    device: str | torch.device = "cpu",
) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only (not norms/embeddings rows
    of dimension < 2). Fused kernels are used on CUDA when available."""
    decay, no_decay = [], []
    seen: set[int] = set()
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue  # tied embedding appears once; never optimise it twice
        seen.add(id(param))
        (decay if param.dim() >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    use_fused = torch.device(device).type == "cuda"
    return torch.optim.AdamW(
        groups, lr=peak_lr, betas=betas, eps=1e-8, fused=use_fused
    )


def save_checkpoint(
    path: str | Path,
    *,
    model: LanguageModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    step: int = 0,
    tokens_seen: int = 0,
    extra: Optional[dict] = None,
) -> None:
    """Save atomically (write temp file, then rename) so a crash or a Colab
    disconnect mid-save can never corrupt the last good checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.config.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "tokens_seen": tokens_seen,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> tuple[LanguageModel, dict]:
    """Rebuild the model from the checkpoint's own config and load weights.

    The config travels inside the checkpoint, so a checkpoint can never be
    silently loaded into the wrong architecture.
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    config = ModelConfig.from_dict(payload["config"])
    model = LanguageModel(config)
    model.load_state_dict(payload["model"])
    model.to(device)
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    info = {
        "step": payload.get("step", 0),
        "tokens_seen": payload.get("tokens_seen", 0),
        "extra": payload.get("extra", {}),
    }
    return model, info
