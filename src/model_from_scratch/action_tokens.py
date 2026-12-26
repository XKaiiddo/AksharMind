"""Continuous actions as language-model tokens (the OpenVLA recipe).

OpenVLA (Kim et al., arXiv:2406.09246) turns robot control into next-token
prediction: every continuous action dimension is discretised into 256 bins
that uniformly divide the interval between the 1st and 99th percentile of
that dimension in the training data. Using quantiles instead of min/max
keeps outliers from stretching the interval and destroying granularity.

Formulas (per dimension d, bins B=256, quantiles q_lo, q_hi):

    bin_width  w = (q_hi - q_lo) / (B - 1)
    bin(a)       = clamp(round((a - q_lo) / w), 0, B - 1)
    value(b)     = q_lo + b * w          (bin centre reconstruction)

The 256 bin ids are then mapped onto the last 256 vocabulary ids of the
language model (the least-used tokens), so no tokenizer change is needed.
Training loss is cross-entropy on the action tokens only; the image and
instruction tokens are masked out (label = -100).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ActionTokenizer:
    """Per-dimension quantile binning for continuous action vectors."""

    q_lo: torch.Tensor  # (action_dim,)
    q_hi: torch.Tensor  # (action_dim,)
    num_bins: int = 256

    @classmethod
    def fit(
        cls,
        actions: torch.Tensor,
        num_bins: int = 256,
        lo_quantile: float = 0.01,
        hi_quantile: float = 0.99,
    ) -> "ActionTokenizer":
        """Fit bin edges from data. ``actions`` shape: (n_samples, action_dim)."""
        if actions.ndim != 2:
            raise ValueError("actions must be 2-D (n_samples, action_dim)")
        q_lo = torch.quantile(actions.float(), lo_quantile, dim=0)
        q_hi = torch.quantile(actions.float(), hi_quantile, dim=0)
        # Degenerate dimension (constant): widen so width is never zero.
        span = q_hi - q_lo
        q_hi = torch.where(span <= 0, q_lo + 1.0, q_hi)
        return cls(q_lo=q_lo, q_hi=q_hi, num_bins=num_bins)

    @property
    def action_dim(self) -> int:
        return int(self.q_lo.shape[0])

    @property
    def bin_width(self) -> torch.Tensor:
        return (self.q_hi - self.q_lo) / (self.num_bins - 1)

    def encode(self, actions: torch.Tensor) -> torch.Tensor:
        """Continuous actions (..., action_dim) -> bin ids in [0, num_bins)."""
        bins = torch.round((actions.float() - self.q_lo) / self.bin_width)
        return bins.clamp(0, self.num_bins - 1).long()

    def decode(self, bins: torch.Tensor) -> torch.Tensor:
        """Bin ids -> reconstructed continuous actions (bin centres)."""
        return self.q_lo + bins.float() * self.bin_width

    def max_roundtrip_error(self) -> torch.Tensor:
        """Worst-case |a - decode(encode(a))| inside [q_lo, q_hi]: half a bin."""
        return self.bin_width / 2

    def to_vocab_ids(self, bins: torch.Tensor, vocab_size: int) -> torch.Tensor:
        """Map bin ids onto the last ``num_bins`` ids of the LM vocabulary."""
        if vocab_size < self.num_bins:
            raise ValueError("vocab_size smaller than num_bins")
        return bins + (vocab_size - self.num_bins)

    def from_vocab_ids(self, ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
        return (ids - (vocab_size - self.num_bins)).clamp(0, self.num_bins - 1)


def action_only_loss(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """Cross-entropy evaluated only where ``labels != ignore_index``.

    This is how OpenVLA trains: image + instruction positions carry label
    -100, only the action-token positions contribute to the loss.
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


def action_token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of labelled positions where argmax(logits) == label.

    OpenVLA reports robot performance keeps improving until this passes
    roughly 95% on the training mixture (27 epochs in their final run).
    """
    mask = labels != -100
    if mask.sum() == 0:
        return 0.0
    pred = logits.argmax(dim=-1)
    return float((pred[mask] == labels[mask]).float().mean())
