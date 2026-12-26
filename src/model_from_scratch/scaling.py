"""Scaling laws and compute-optimal planning.

Chinchilla (Hoffmann et al., 2022) fit a parametric loss surface

    L(N, D) = E + A / N**alpha + B / D**beta

with (approach 3) E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28, where
N = non-embedding parameters and D = training tokens. Training compute is
approximately C = 6 * N * D FLOPs. For a fixed compute budget the optimal
split grows N and D in proportion (roughly 20 tokens per parameter).

These are planning estimates from one paper's fits, not guarantees for a
specific dataset or architecture.
"""

from __future__ import annotations

import math

# Hoffmann et al. 2022, Table 3 (approach 3).
E, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28


def chinchilla_loss(parameters: float, tokens: float) -> float:
    """Predicted final loss L(N, D)."""
    if parameters <= 0 or tokens <= 0:
        raise ValueError("parameters and tokens must be positive")
    return E + A / parameters**ALPHA + B / tokens**BETA


def training_flops_6nd(parameters: float, tokens: float) -> float:
    """C ~= 6 * N * D (forward 2ND + backward 4ND)."""
    return 6.0 * parameters * tokens


def compute_optimal(compute_flops: float) -> dict:
    """Optimal (N, D) for a FLOPs budget under the Chinchilla surface.

    Minimising L subject to 6ND = C gives N and D as power laws in C:
        N_opt = G * (C/6)**a,  D_opt = (C/6) / N_opt
    with a = beta/(alpha+beta) and G from the fitted constants.
    """
    if compute_flops <= 0:
        raise ValueError("compute_flops must be positive")
    a = BETA / (ALPHA + BETA)
    g = (ALPHA * A / (BETA * B)) ** (1.0 / (ALPHA + BETA))
    n_opt = g * (compute_flops / 6.0) ** a
    d_opt = (compute_flops / 6.0) / n_opt
    return {
        "parameters": n_opt,
        "tokens": d_opt,
        "tokens_per_parameter": d_opt / n_opt,
        "predicted_loss": chinchilla_loss(n_opt, d_opt),
        "compute_flops": compute_flops,
    }


def tokens_for_parameters(parameters: float, tokens_per_parameter: float = 20.0) -> float:
    return parameters * tokens_per_parameter


def epochs_for_budget(dataset_tokens: float, train_tokens: float) -> float:
    """How many passes over the dataset a token budget implies.

    OpenVLA is a useful counterexample to '1-2 epochs is enough': their VLA
    kept improving up to 27 epochs / >95% action-token accuracy.
    """
    if dataset_tokens <= 0:
        raise ValueError("dataset_tokens must be positive")
    return train_tokens / dataset_tokens


def model_flops_utilization(
    parameters: float, tokens: float, seconds: float, peak_flops: float,
    num_gpus: int = 1,
) -> float:
    """MFU = achieved FLOPs/s divided by hardware peak FLOPs/s."""
    if seconds <= 0 or peak_flops <= 0 or num_gpus <= 0:
        raise ValueError("seconds, peak_flops, num_gpus must be positive")
    achieved = training_flops_6nd(parameters, tokens) / seconds
    return achieved / (peak_flops * num_gpus)


def gpu_hours(parameters: float, tokens: float, tokens_per_second_per_gpu: float) -> float:
    if tokens_per_second_per_gpu <= 0:
        raise ValueError("throughput must be positive")
    return tokens / tokens_per_second_per_gpu / 3600.0


def kaplan_loss(parameters: float) -> float:
    """Kaplan et al. (2020) loss vs non-embedding params: L = (Nc/N)**alpha_c
    with Nc = 8.8e13, alpha_c = 0.076 (early-training fit, for contrast)."""
    return (8.8e13 / parameters) ** 0.076


def doubling_gain(parameters: float, tokens: float) -> dict:
    """Predicted loss drop from doubling N vs doubling D (where to spend)."""
    base = chinchilla_loss(parameters, tokens)
    return {
        "base_loss": base,
        "double_parameters_gain": base - chinchilla_loss(2 * parameters, tokens),
        "double_tokens_gain": base - chinchilla_loss(parameters, 2 * tokens),
    }
