"""Evaluation metrics: success-rate statistics, pass@k, calibration.

OpenVLA reports every result as mean success rate +/- standard error over
a stated number of rollouts, averaged across seeds where applicable
(arXiv:2406.09246). Copy that honesty: never report a bare percentage.

    stderr = sqrt(p * (1 - p) / n)          (binomial)
    pass@k = 1 - C(n-c, k) / C(n, k)        (HumanEval estimator)
    ECE    = sum_b (|B_b|/n) * |acc(B_b) - conf(B_b)|
"""

from __future__ import annotations

import math
import random


def success_rate(successes: int, trials: int) -> tuple[float, float]:
    """Return (rate, standard_error) for a binomial success count."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials > 0")
    p = successes / trials
    return p, math.sqrt(p * (1 - p) / trials)


def format_success(successes: int, trials: int) -> str:
    p, se = success_rate(successes, trials)
    return f"{100*p:.1f} ± {100*se:.1f}%  ({successes}/{trials})"


def pass_at_k(n_samples: int, n_correct: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021, HumanEval)."""
    if n_samples - n_correct < k:
        return 1.0
    return 1.0 - math.comb(n_samples - n_correct, k) / math.comb(n_samples, k)


def expected_calibration_error(confidences: list[float], correct: list[bool],
                               num_bins: int = 10) -> float:
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("confidences/correct must be non-empty and aligned")
    n = len(confidences)
    ece = 0.0
    for b in range(num_bins):
        lo, hi = b / num_bins, (b + 1) / num_bins
        idx = [i for i, c in enumerate(confidences) if lo <= c < hi or (b == num_bins - 1 and c == 1.0)]
        if not idx:
            continue
        acc = sum(correct[i] for i in idx) / len(idx)
        conf = sum(confidences[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - conf)
    return ece


def bootstrap_ci(values: list[float], num_resamples: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean."""
    if not values:
        raise ValueError("values must be non-empty")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(num_resamples)
    )
    lo = means[int((alpha / 2) * num_resamples)]
    hi = means[min(num_resamples - 1, int((1 - alpha / 2) * num_resamples))]
    return lo, hi


def exact_match(prediction: str, reference: str) -> bool:
    return prediction.strip().lower() == reference.strip().lower()
