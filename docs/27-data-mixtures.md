# 27 · Data mixtures, cleaning, and curation

The strongest empirical lesson in OpenVLA: **mixture diversity was worth
~30 success points; architecture tweaks ~5.** Treat the mixture as a
hyperparameter you design, not an accident of dataset sizes.

## Mixture math (code: `data_mixture.py`)

```
sampling probability   p_i = w_i / Σw
temperature smoothing  p_i ∝ w_i^(1/T)     T>1 flattens, T<1 sharpens
expected repeats       S·B·p_i / size_i    S steps, B batch
effective size         min_i(size_i / p_i) samples before first repeat
```

OpenVLA's 27-dataset mixture: largest shares ≈13% (Bridge, Fractal, Kuka),
long tail down to <0.1%. Heuristic: up-weight diverse data, down-weight
narrow/repetitive data — never sample proportional to raw size blindly.

## Curation pipeline

1. **Coherent space first:** keep only data matching your input/output
   spec (OpenVLA: 3rd-person camera + single-arm control only).
2. **Clean:** exact + near dedupe, quality filters (`data_clean.py`);
   for demonstrations, drop no-op steps and replay-filter failures
   (`data_mixture.drop_noop_actions`, `filter_failed_demonstrations`).
3. **Weight:** assign mixture weights by diversity/quality, not size.
4. **Monitor per-source metrics** during training (loss/accuracy per
   dataset). A source that is not learning gets down-weighted or removed
   mid-run — OpenVLA dropped DROID for the final third.
5. **Ablate:** train with/without a source at small scale before the big
   run. Their Bridge-only ablation (76.3% → 45.6%) is the template.

## Text-data translation of the same rules

- Web/code/books/math mixtures: weight by quality and diversity, cap any
  single source, dedupe aggressively, filter boilerplate/toxicity.
- Track validation loss **per domain**, not just global.
- Curriculum: general data first, high-quality anneal at the end
  (pairs with WSD schedule, `stability.wsd_learning_rate`).
