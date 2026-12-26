"""Weight quantization: int8 / int4 groupwise affine, from scratch.

OpenVLA (arXiv:2406.09246, Section 5.4) serves its 7B model in bfloat16
(16.8 GB VRAM), int8 (10.2 GB) and int4 (7.0 GB). Int4 matched bfloat16
task success (71.9% vs 71.3%) at less than half the memory. The same math
applies to any LLM here.

Groupwise affine quantization, per group of g weights sharing (scale, zero):

    scale = (max - min) / (2**bits - 1)
    q     = clamp(round((w - min) / scale), 0, 2**bits - 1)
    w_hat = q * scale + min

Memory formula:  bytes = params * bits / 8  (+ tiny scale overhead).
"""

from __future__ import annotations

import math

import torch


def quantize_groupwise(
    weight: torch.Tensor, bits: int = 4, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight matrix row-wise in groups along columns.

    Returns (q, scales, mins): q is uint8 codes with the same shape as the
    (padded) weight, scales/mins have shape (rows, num_groups).
    """
    if weight.ndim != 2:
        raise ValueError("weight must be 2-D")
    rows, cols = weight.shape
    pad = (-cols) % group_size
    w = torch.nn.functional.pad(weight.float(), (0, pad)) if pad else weight.float()
    groups = w.view(rows, -1, group_size)
    mins = groups.amin(dim=-1)
    maxs = groups.amax(dim=-1)
    levels = 2**bits - 1
    scales = ((maxs - mins) / levels).clamp(min=1e-12)
    q = torch.round((groups - mins.unsqueeze(-1)) / scales.unsqueeze(-1))
    q = q.clamp(0, levels).to(torch.uint8)
    return q.view(rows, -1), scales, mins


def dequantize_groupwise(
    q: torch.Tensor,
    scales: torch.Tensor,
    mins: torch.Tensor,
    group_size: int = 128,
    original_cols: int | None = None,
) -> torch.Tensor:
    rows, padded_cols = q.shape
    groups = q.float().view(rows, -1, group_size)
    w = groups * scales.unsqueeze(-1) + mins.unsqueeze(-1)
    w = w.view(rows, padded_cols)
    if original_cols is not None:
        w = w[:, :original_cols]
    return w


def quantization_error(weight: torch.Tensor, bits: int = 4,
                       group_size: int = 128) -> dict:
    """Round-trip a weight matrix and report error statistics."""
    q, scales, mins = quantize_groupwise(weight, bits, group_size)
    restored = dequantize_groupwise(q, scales, mins, group_size, weight.shape[1])
    err = (restored - weight.float()).abs()
    return {
        "bits": bits,
        "max_abs_error": float(err.max()),
        "mean_abs_error": float(err.mean()),
        "relative_error": float(err.mean() / weight.float().abs().mean().clamp(min=1e-12)),
    }


def model_memory_bytes(parameters: int, bits_per_weight: float) -> float:
    """Weight memory only: params * bits / 8."""
    return parameters * bits_per_weight / 8


def training_memory_bytes(parameters: int) -> dict:
    """Rough mixed-precision AdamW training memory (bytes).

    bf16 weights (2) + fp32 master weights (4) + fp32 grads (4)
    + Adam m and v in fp32 (4 + 4) = 18 bytes/parameter, before activations.
    Pure fp32 AdamW is 16 bytes/parameter (4+4+4+4).
    """
    return {
        "bf16_weights": parameters * 2,
        "fp32_master": parameters * 4,
        "fp32_grads": parameters * 4,
        "adam_m": parameters * 4,
        "adam_v": parameters * 4,
        "total_mixed_precision": parameters * 18,
        "total_fp32": parameters * 16,
    }


def bytes_to_gb(n: float) -> float:
    return n / 1e9


def compression_ratio(from_bits: float, to_bits: float) -> float:
    if to_bits <= 0:
        raise ValueError("to_bits must be positive")
    return from_bits / to_bits


def perplexity_delta_ok(baseline_ppl: float, quantized_ppl: float,
                        tolerance: float = 0.01) -> bool:
    """True if quantized perplexity is within ``tolerance`` (relative)."""
    return math.isfinite(quantized_ppl) and quantized_ppl <= baseline_ppl * (1 + tolerance)
