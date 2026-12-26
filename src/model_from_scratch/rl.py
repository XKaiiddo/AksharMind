"""Preference and RL objectives beyond DPO: IPO, KTO, PPO clip, GRPO.

    DPO : -log sigmoid(beta * ((lp_w - lp_ref_w) - (lp_l - lp_ref_l)))
    IPO : (log-ratio margin - 1/(2*beta))**2     (identity mapping)
    KTO : prospect-theory loss on desirable/undesirable single examples,
          using a KL reference point z0 estimated from mismatched pairs.
    PPO : clipped surrogate  min(r*A, clip(r, 1-eps, 1+eps)*A),
          r = pi(a|s) / pi_old(a|s)
    GRPO: advantage per sample in a group of G rollouts for one prompt:
          A_i = (r_i - mean(r)) / (std(r) + eps)   (no value network)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ipo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor,
             ref_chosen: torch.Tensor, ref_rejected: torch.Tensor,
             beta: float = 0.1) -> torch.Tensor:
    margin = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
    return ((margin - 1.0 / (2 * beta)) ** 2).mean()


def kto_loss(policy_logps: torch.Tensor, ref_logps: torch.Tensor,
             desirable: torch.Tensor, kl_estimate: float,
             beta: float = 0.1) -> torch.Tensor:
    """KTO loss. ``desirable`` is a boolean tensor per example."""
    log_ratio = policy_logps - ref_logps
    desirable_loss = 1 - torch.sigmoid(beta * (log_ratio - kl_estimate))
    undesirable_loss = 1 - torch.sigmoid(beta * (kl_estimate - log_ratio))
    losses = torch.where(desirable, desirable_loss, undesirable_loss)
    return losses.mean()


def ppo_clipped_objective(logprobs: torch.Tensor, old_logprobs: torch.Tensor,
                          advantages: torch.Tensor,
                          clip_eps: float = 0.2) -> torch.Tensor:
    """Negative PPO surrogate (minimise this)."""
    ratio = torch.exp(logprobs - old_logprobs)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages
    return -torch.min(unclipped, clipped).mean()


def grpo_advantages(rewards: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Group-relative advantages for rewards of one prompt's rollouts."""
    if rewards.numel() < 2:
        raise ValueError("GRPO needs a group of at least 2 rollouts")
    return (rewards - rewards.mean()) / (rewards.std() + eps)


def reward_margin_accuracy(chosen_rewards: torch.Tensor,
                           rejected_rewards: torch.Tensor) -> float:
    return float((chosen_rewards > rejected_rewards).float().mean())
