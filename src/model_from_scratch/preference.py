"""Preference optimisation: DPO loss from scratch.

Direct Preference Optimization (Rafailov et al., arXiv:2305.18290) trains on
(chosen, rejected) response pairs without a separate reward model:

    loss = -log sigmoid( beta * [ (logp_policy(chosen) - logp_ref(chosen))
                                 - (logp_policy(rejected) - logp_ref(rejected)) ] )

The reference model is the frozen SFT model; beta controls how far the
policy may drift from it. This module provides the loss and sequence
log-probability helper; ``scripts/train_dpo.py`` wires them into training.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sequence_logprob(model, idx: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Sum log-probability of tokens after ``prompt_len`` (the response)."""
    if idx.dim() != 2 or idx.shape[0] != 1:
        raise ValueError("idx must have shape (1, seq)")
    if not 0 < prompt_len < idx.shape[1]:
        raise ValueError("prompt_len must leave at least one response token")
    logits, _, _ = model(idx)
    log_probs = F.log_softmax(logits[0, :-1].float(), dim=-1)
    targets = idx[0, 1:]
    token_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    # token_log_probs[i] scores token i+1; response tokens start at prompt_len.
    return token_log_probs[prompt_len - 1 :].sum()


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    reference_chosen: torch.Tensor,
    reference_rejected: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (loss, chosen_reward, rejected_reward).

    Rewards are beta * (logp_policy - logp_reference), the implicit reward
    DPO optimises. When chosen == rejected everywhere, loss = log(2) ~ 0.693:
    the model has learned no preference yet.
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    chosen_reward = beta * (policy_chosen - reference_chosen)
    rejected_reward = beta * (policy_rejected - reference_rejected)
    loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()
    return loss, chosen_reward.detach(), rejected_reward.detach()
