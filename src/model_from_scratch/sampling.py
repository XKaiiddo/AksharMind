"""Decoding / sampling strategies, as pure logit transforms.

    temperature:  p_i proportional to exp(logit_i / T)
    top-k:        keep the k highest-probability tokens
    top-p:        keep the smallest set whose cumulative prob >= p
    min-p:        keep tokens with p_i >= min_p * max_j p_j
    repetition penalty (CTRL): divide positive logits of seen tokens by
                  theta, multiply negative ones by theta.
"""

from __future__ import annotations

import torch


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be > 0 (use greedy for argmax)")
    return logits / temperature


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= logits.size(-1):
        return logits
    threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return torch.where(logits < threshold, torch.full_like(logits, -float("inf")), logits)


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    if not 0.0 < p < 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits.float(), dim=-1)
    cumulative = probs.cumsum(dim=-1)
    remove_sorted = (cumulative - probs) > p
    remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_idx, remove_sorted)
    return torch.where(remove, torch.full_like(logits, -float("inf")), logits)


def min_p_filter(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    if min_p <= 0:
        return logits
    probs = torch.softmax(logits.float(), dim=-1)
    threshold = min_p * probs.max(dim=-1, keepdim=True).values
    return torch.where(probs < threshold, torch.full_like(logits, -float("inf")), logits)


def repetition_penalty(
    logits: torch.Tensor, seen_ids: torch.Tensor, penalty: float = 1.2
) -> torch.Tensor:
    """CTRL-style penalty applied in-place on a copy, last dim = vocab."""
    out = logits.clone()
    seen = torch.unique(seen_ids)
    vals = out[..., seen]
    out[..., seen] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return out


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one token id per row. temperature<=0 means greedy argmax."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    x = apply_temperature(logits.float(), temperature)
    x = top_k_filter(x, top_k)
    x = top_p_filter(x, top_p)
    x = min_p_filter(x, min_p)
    probs = torch.softmax(x, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def entropy_bits(logits: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of the next-token distribution, in bits."""
    probs = torch.softmax(logits.float(), dim=-1)
    return -(probs * torch.log2(probs.clamp(min=1e-12))).sum(dim=-1)
