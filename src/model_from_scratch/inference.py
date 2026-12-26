"""Inference economics: KV-cache size, speculative decoding, batching.

KV-cache bytes = 2 (K and V) * layers * kv_heads * head_dim * seq_len
                 * batch * bytes_per_element.
GQA/MQA shrink kv_heads, which is exactly why modern models use them.

Speculative decoding: a cheap draft model proposes gamma tokens, the big
model verifies them in one pass. With per-token acceptance probability a,
expected tokens per round = (1 - a**(gamma+1)) / (1 - a). OpenVLA lists
speculative decoding and action chunking as future work for reaching
50 Hz control (arXiv:2406.09246, Section 6).
"""

from __future__ import annotations

import torch


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, seq_len: int,
                   batch: int = 1, bytes_per_element: int = 2) -> int:
    return 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per_element


def expected_speculative_tokens(acceptance: float, gamma: int) -> float:
    """Expected accepted+bonus tokens per verification round."""
    if not 0.0 <= acceptance <= 1.0:
        raise ValueError("acceptance must be in [0, 1]")
    if acceptance == 1.0:
        return float(gamma + 1)
    return (1 - acceptance ** (gamma + 1)) / (1 - acceptance)


def speculative_speedup(acceptance: float, gamma: int,
                        draft_cost_ratio: float) -> float:
    """Speedup vs plain decoding. draft_cost_ratio = draft time / target
    time for one token. One round costs 1 + gamma * ratio target-passes."""
    tokens = expected_speculative_tokens(acceptance, gamma)
    cost = 1.0 + gamma * draft_cost_ratio
    return tokens / cost


def verify_draft_token(draft_prob: torch.Tensor, target_prob: torch.Tensor,
                       draft_token: int, uniform: float) -> tuple[bool, int]:
    """One speculative-decoding accept/reject step (Leviathan et al. 2023).

    Accept draft token x with probability min(1, p(x)/q(x)). On rejection,
    resample from norm(max(0, p - q)). This keeps the output distribution
    exactly equal to the target model's. Returns (accepted, token).
    """
    q = float(draft_prob[draft_token])
    p = float(target_prob[draft_token])
    if q > 0 and uniform < min(1.0, p / q):
        return True, draft_token
    residual = (target_prob - draft_prob).clamp(min=0)
    total = residual.sum()
    if float(total) <= 0:
        return False, int(torch.argmax(target_prob))
    residual = residual / total
    # Deterministic inverse-CDF using the same uniform for testability.
    cdf = torch.cumsum(residual, dim=0)
    token = int(torch.searchsorted(cdf, torch.tensor(uniform)).clamp(max=len(cdf) - 1))
    return False, token


class ContinuousBatcher:
    """Toy continuous-batching scheduler: requests join/leave every step
    instead of waiting for a whole static batch to finish."""

    def __init__(self, max_batch: int) -> None:
        self.max_batch = max_batch
        self.running: dict[int, int] = {}   # request_id -> tokens remaining
        self.waiting: list[tuple[int, int]] = []

    def submit(self, request_id: int, max_new_tokens: int) -> None:
        self.waiting.append((request_id, max_new_tokens))

    def step(self) -> list[int]:
        """Advance one decode step; return ids finished this step."""
        while self.waiting and len(self.running) < self.max_batch:
            rid, tokens = self.waiting.pop(0)
            self.running[rid] = tokens
        finished = []
        for rid in list(self.running):
            self.running[rid] -= 1
            if self.running[rid] <= 0:
                finished.append(rid)
                del self.running[rid]
        return finished

    @property
    def active(self) -> int:
        return len(self.running)
