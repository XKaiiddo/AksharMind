"""Fine-tuning strategies compared by OpenVLA (arXiv:2406.09246, Table 1).

Strategies on their 7B model (success / trainable params / VRAM @ batch 16):
    full fine-tuning      69.7%   7188.1M   163.3 GB (FSDP, 2 GPUs)
    last layer only       30.3%    465.1M    51.4 GB
    frozen vision encoder 47.0%   6760.4M   156.2 GB (FSDP, 2 GPUs)
    sandwich              62.1%    914.2M    64.0 GB
    LoRA rank 32          68.2%     97.6M    59.7 GB   <- best trade-off
    LoRA rank 64          68.2%    195.2M    60.5 GB

Lessons: freezing the vision encoder hurts badly for control (visual
features must adapt); LoRA rank 32 matched full FT training only 1.4% of
parameters; rank beyond 32 gave no gain. LoRA parameter formula per linear
layer of shape (out, in):  r * (in + out).
"""

from __future__ import annotations

import torch.nn as nn


def lora_parameter_count(in_features: int, out_features: int, rank: int) -> int:
    return rank * (in_features + out_features)


def freeze_by_prefix(model: nn.Module, prefixes: tuple[str, ...]) -> int:
    """Freeze every parameter whose name starts with any prefix. Returns
    the number of parameters frozen."""
    frozen = 0
    for name, param in model.named_parameters():
        if name.startswith(prefixes):
            param.requires_grad = False
            frozen += param.numel()
    return frozen


def trainable_report(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_fraction": trainable / total if total else 0.0,
    }


def apply_strategy(
    model: nn.Module,
    strategy: str,
    vision_prefixes: tuple[str, ...] = ("vision", "visual", "patch_embed"),
    embedding_prefixes: tuple[str, ...] = ("embed", "tok_emb", "wte"),
    last_layer_prefixes: tuple[str, ...] = ("blocks.-1", "layers.-1", "lm_head", "final_norm"),
) -> dict:
    """Apply a named freeze strategy in-place and report trainable counts.

    Strategies: "full" (train everything), "frozen_vision",
    "last_layer_only", "sandwich" (vision + embeddings + last layer train,
    middle frozen). LoRA is applied separately via ``lora.apply_lora``.
    """
    for param in model.parameters():
        param.requires_grad = True
    names = [n for n, _ in model.named_parameters()]

    def is_last(name: str) -> bool:
        # Resolve "blocks.-1" style markers against actual layer indices.
        for marker in last_layer_prefixes:
            if ".-1" in marker:
                stem = marker.split(".-1")[0]
                indices = []
                for n in names:
                    if n.startswith(stem + "."):
                        part = n[len(stem) + 1:].split(".")[0]
                        if part.isdigit():
                            indices.append(int(part))
                if indices and name.startswith(f"{stem}.{max(indices)}."):
                    return True
            elif name.startswith(marker):
                return True
        return False

    if strategy == "full":
        pass
    elif strategy == "frozen_vision":
        freeze_by_prefix(model, vision_prefixes)
    elif strategy == "last_layer_only":
        for name, param in model.named_parameters():
            param.requires_grad = is_last(name) or name.startswith(embedding_prefixes)
    elif strategy == "sandwich":
        for name, param in model.named_parameters():
            param.requires_grad = (
                name.startswith(vision_prefixes)
                or name.startswith(embedding_prefixes)
                or is_last(name)
            )
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    return {"strategy": strategy, **trainable_report(model)}
