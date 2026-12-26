"""Distributed-training memory and communication formulas.

ZeRO (Rajbhandari et al. 2020) shards training state across N GPUs.
With mixed precision (fp16/bf16 params+grads, fp32 Adam states + master):
    baseline per GPU : 2P + 2P + 12P = 16P bytes... (params, grads, optim)
    ZeRO-1 (shard optimiser)      : 2P + 2P + 12P/N
    ZeRO-2 (+ shard gradients)    : 2P + 14P/N
    ZeRO-3 / FSDP (+ shard params): 16P/N
OpenVLA trains with FSDP + FlashAttention + AMP on 64 A100s
(arXiv:2406.09246, Sections 3.5 and 4).

Pipeline parallelism bubble fraction with p stages and m micro-batches:
    bubble = (p - 1) / (m + p - 1)
"""

from __future__ import annotations


def zero_memory_per_gpu(parameters: int, num_gpus: int, stage: int) -> float:
    """Bytes of model state per GPU under ZeRO stage 0..3 (mixed precision,
    2-byte params/grads, 12-byte fp32 optimiser+master per parameter)."""
    if num_gpus < 1:
        raise ValueError("num_gpus must be >= 1")
    p = float(parameters)
    if stage == 0:
        return 16 * p
    if stage == 1:
        return 4 * p + 12 * p / num_gpus
    if stage == 2:
        return 2 * p + 14 * p / num_gpus
    if stage == 3:
        return 16 * p / num_gpus
    raise ValueError("stage must be 0, 1, 2 or 3")


def ddp_allreduce_bytes(parameters: int, num_gpus: int,
                        bytes_per_grad: int = 2) -> float:
    """Ring all-reduce traffic per GPU per step: 2*(N-1)/N * grad_bytes."""
    if num_gpus < 1:
        raise ValueError("num_gpus must be >= 1")
    return 2 * (num_gpus - 1) / num_gpus * parameters * bytes_per_grad


def pipeline_bubble_fraction(stages: int, micro_batches: int) -> float:
    if stages < 1 or micro_batches < 1:
        raise ValueError("stages and micro_batches must be >= 1")
    return (stages - 1) / (micro_batches + stages - 1)


def gradient_accumulation_steps(effective_batch: int, micro_batch: int,
                                num_gpus: int = 1) -> int:
    """Accumulation steps so micro_batch * gpus * steps = effective_batch."""
    per_step = micro_batch * num_gpus
    if effective_batch % per_step != 0:
        raise ValueError("effective_batch not divisible by micro_batch*gpus")
    return effective_batch // per_step


def tokens_per_step(batch_size: int, seq_len: int) -> int:
    return batch_size * seq_len


def steps_for_tokens(total_tokens: int, batch_size: int, seq_len: int) -> float:
    return total_tokens / tokens_per_step(batch_size, seq_len)
