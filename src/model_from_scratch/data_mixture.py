"""Data-mixture weighting and demonstration cleaning.

OpenVLA (arXiv:2406.09246, Section 3.3 + Appendix A) trains on 27 robot
datasets with heuristic mixture weights: diverse datasets are up-weighted,
narrow ones down-weighted (largest shares ~13%, smallest <0.1%), and a
dataset whose token accuracy stayed low (DROID at 10%) was removed for the
final third of training. Appendix E adds two cleaning rules that mattered:
drop no-op actions (near-zero motion, unchanged gripper) or the policy
learns to freeze, and replay-filter demonstrations that fail the task.

Mixture math: sampling probability p_i = w_i / sum(w). Temperature
smoothing p_i proportional to w_i**(1/T) flattens (T>1) or sharpens (T<1)
the mixture. Expected repeats of dataset i over S steps of batch B:
    repeats_i = S * B * p_i / size_i
"""

from __future__ import annotations

import torch


def mixture_probabilities(weights: dict[str, float],
                          temperature: float = 1.0) -> dict[str, float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative")
    powered = {k: w ** (1.0 / temperature) for k, w in weights.items()}
    total = sum(powered.values())
    if total <= 0:
        raise ValueError("at least one weight must be positive")
    return {k: v / total for k, v in powered.items()}


def expected_repeats(
    sizes: dict[str, int], probabilities: dict[str, float],
    steps: int, batch_size: int,
) -> dict[str, float]:
    """Expected epochs over each dataset during a training run."""
    total_samples = steps * batch_size
    return {
        name: total_samples * probabilities[name] / size
        for name, size in sizes.items()
    }


def effective_dataset_size(sizes: dict[str, int],
                           probabilities: dict[str, float]) -> float:
    """Samples seen before the first dataset repeats (min over i of
    size_i / p_i). Beyond this, some data is being repeated."""
    return min(sizes[name] / probabilities[name] for name in sizes
               if probabilities[name] > 0)


def drop_noop_actions(
    actions: torch.Tensor,
    gripper_index: int = -1,
    threshold: float = 1e-4,
) -> torch.Tensor:
    """Boolean keep-mask removing no-op steps (OpenVLA Appendix E rule).

    A step is a no-op when every non-gripper dimension is near zero AND the
    gripper value equals the previous step's. ``actions``: (steps, dim).
    """
    if actions.ndim != 2:
        raise ValueError("actions must be 2-D (steps, dim)")
    dim = actions.shape[1]
    g = gripper_index % dim
    motion = actions.clone()
    motion[:, g] = 0.0
    still = motion.abs().max(dim=-1).values < threshold
    gripper = actions[:, g]
    gripper_unchanged = torch.ones_like(still)
    gripper_unchanged[1:] = gripper[1:] == gripper[:-1]
    return ~(still & gripper_unchanged)


def filter_failed_demonstrations(
    demonstrations: list, succeeded: list[bool]
) -> tuple[list, int]:
    """Keep only demonstrations verified to succeed (replay filtering)."""
    if len(demonstrations) != len(succeeded):
        raise ValueError("length mismatch")
    kept = [d for d, ok in zip(demonstrations, succeeded) if ok]
    return kept, len(demonstrations) - len(kept)
