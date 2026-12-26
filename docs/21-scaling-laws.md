# 21 · Scaling laws and compute planning

## The three formulas that run every training budget

```
training FLOPs   C ≈ 6 · N · D          (N params, D tokens)
Chinchilla loss  L(N,D) = E + A/N^α + B/D^β
                 E=1.69  A=406.4  B=410.7  α=0.34  β=0.28  (Hoffmann 2022)
MFU              achieved FLOPs/s ÷ hardware peak FLOPs/s
```

Code: `scaling.py` (`chinchilla_loss`, `compute_optimal`,
`model_flops_utilization`, `doubling_gain`, `epochs_for_budget`).

## Compute-optimal split

For a fixed FLOPs budget, minimise L subject to 6ND = C. The optimum
grows both N and D; tokens-per-parameter at the optimum **rises with
scale** (the famous "20 tokens/param" is a mid-scale average, not a law):

| Budget | Optimal N | Optimal D | Tokens/param | Predicted L |
|---:|---:|---:|---:|---:|
| 1e18 FLOPs | 81M | 2.1B | ~26 | 3.54 |
| 1e19 | 228M | 7.3B | ~32 | 2.99 |
| 1e20 | 645M | 25.8B | ~40 | 2.60 |
| 1e21 | 1.82B | 91.4B | ~50 | 2.33 |

(Computed by `compute_optimal` in this repo; treat as planning estimates
from one fit, not promises. Modern models deliberately over-train smaller
models past Chinchilla-optimal because inference cost matters.)

## Worked example: AksharMind flagship

98,531,904 params. Chinchilla-style budget ≈ 20 × N ≈ **2.0B tokens**;
stronger run ≈ 100 × N ≈ 9.9B tokens. FLOPs for 2B tokens:
6 × 9.85e7 × 2e9 ≈ 1.2e18. At 10k tokens/s (free Colab T4 class) that is
~55 hours of pure training — plan checkpoint/resume accordingly.

## Where to spend next

`doubling_gain(N, D)` compares predicted loss drop from doubling params
vs doubling tokens. If one gain is much larger, your split is unbalanced.

## Caveats

- Fits come from specific data/architectures; data quality shifts curves.
- Kaplan (2020) `L = (8.8e13/N)^0.076` is included for contrast — it
  under-weighted data, which Chinchilla corrected.
- Repeated data has diminishing returns; epochs ≫ 4 on the same tokens
  need justification (OpenVLA's 27 epochs are the exception that proves
  the rule: narrow output space, demonstration data).
