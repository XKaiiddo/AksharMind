"""Attention variants: sliding window, ALiBi, MLA-style KV compression.

    Sliding-window attention: token i attends to [i-W+1, i]; stacked layers
    give an effective receptive field of L*W (Mistral).
    ALiBi: add bias  -m * |i - j|  to attention scores, slopes m geometric.
    MLA (DeepSeek-V2): cache a low-rank latent c = W_down h (dim d_c << 
    heads*head_dim) instead of full K/V; reconstruct on the fly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sliding_window_mask(seq_len: int, window: int,
                        device: torch.device | None = None) -> torch.Tensor:
    """Boolean (seq, seq) mask, True where attention is allowed."""
    i = torch.arange(seq_len, device=device).unsqueeze(1)
    j = torch.arange(seq_len, device=device).unsqueeze(0)
    return (j <= i) & (i - j < window)


def alibi_slopes(num_heads: int) -> torch.Tensor:
    """Geometric slope sequence; handles non-power-of-2 head counts."""
    def slopes_for_power_of_two(n: int) -> list[float]:
        start = 2 ** (-8 / n)
        return [start ** (i + 1) for i in range(n)]

    if math.log2(num_heads).is_integer():
        return torch.tensor(slopes_for_power_of_two(num_heads))
    closest = 2 ** math.floor(math.log2(num_heads))
    base = slopes_for_power_of_two(closest)
    extra = slopes_for_power_of_two(2 * closest)[0::2][: num_heads - closest]
    return torch.tensor(base + extra)


def alibi_bias(num_heads: int, seq_len: int) -> torch.Tensor:
    """Additive attention bias, shape (heads, seq, seq)."""
    slopes = alibi_slopes(num_heads).view(-1, 1, 1)
    positions = torch.arange(seq_len)
    distance = (positions.unsqueeze(1) - positions.unsqueeze(0)).abs().float()
    return -slopes * distance.unsqueeze(0)


class MLACompression(nn.Module):
    """Multi-head Latent Attention KV compression (simplified, no RoPE part).

    Cache stores only the latent ``c`` of dim ``latent_dim`` per token
    instead of K and V of dim ``num_heads * head_dim`` each.
    Compression ratio = 2 * heads * head_dim / latent_dim.
    """

    def __init__(self, hidden_dim: int, num_heads: int, head_dim: int,
                 latent_dim: int) -> None:
        super().__init__()
        self.num_heads, self.head_dim, self.latent_dim = num_heads, head_dim, latent_dim
        self.down = nn.Linear(hidden_dim, latent_dim, bias=False)
        self.up_k = nn.Linear(latent_dim, num_heads * head_dim, bias=False)
        self.up_v = nn.Linear(latent_dim, num_heads * head_dim, bias=False)

    def compress(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)

    def expand(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, _ = latent.shape
        k = self.up_k(latent).view(batch, seq, self.num_heads, self.head_dim)
        v = self.up_v(latent).view(batch, seq, self.num_heads, self.head_dim)
        return k.transpose(1, 2), v.transpose(1, 2)

    @property
    def cache_compression_ratio(self) -> float:
        return 2 * self.num_heads * self.head_dim / self.latent_dim
