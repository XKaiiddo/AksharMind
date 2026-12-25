"""Compute planning: FLOPs, time and cost from measured throughput.

Training compute is approximately ``C = 6 * N * D`` FLOPs (N parameters,
D tokens). Time estimates must come from *your measured* tokens/second on
*your* hardware -- never from a vendor peak-FLOPs brochure.
"""

from __future__ import annotations


def training_flops(parameters: int, tokens: int) -> float:
    if parameters <= 0 or tokens <= 0:
        raise ValueError("parameters and tokens must be positive")
    return 6.0 * parameters * tokens


def estimate_hours(tokens: int, tokens_per_second: float) -> float:
    if tokens <= 0 or tokens_per_second <= 0:
        raise ValueError("tokens and tokens_per_second must be positive")
    return tokens / tokens_per_second / 3600.0


def estimate_cost(tokens: int, tokens_per_second: float, price_per_hour: float) -> float:
    if price_per_hour < 0:
        raise ValueError("price_per_hour must be >= 0")
    return estimate_hours(tokens, tokens_per_second) * price_per_hour


def chinchilla_tokens(parameters: int, tokens_per_parameter: float = 20.0) -> float:
    """Compute-optimal token count (~20/parameter). Small deployed models are
    usually overtrained far beyond this on purpose -- see docs/03-data.md."""
    if parameters <= 0:
        raise ValueError("parameters must be positive")
    return parameters * tokens_per_parameter
