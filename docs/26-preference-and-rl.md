# 26 · Preference tuning and RL: DPO, IPO, KTO, PPO, GRPO

All objectives implemented and tested: `preference.py` (DPO),
`rl.py` (IPO, KTO, PPO clip, GRPO advantages).

## Formulas

```
DPO   L = −log σ( β·[(lp_w−lp_ref_w) − (lp_l−lp_ref_l)] )
IPO   L = ( margin − 1/(2β) )²            margin as in DPO brackets
KTO   desirable:   1 − σ(β·(log_ratio − z0))
      undesirable: 1 − σ(β·(z0 − log_ratio))     z0 = KL reference point
PPO   L = −min( r·A, clip(r, 1−ε, 1+ε)·A ),  r = π/π_old, ε≈0.2
GRPO  A_i = (r_i − mean(r_group)) / (std(r_group) + ε)
```

## Which one

| Method | Data needed | Extra models | Notes |
|---|---|---|---|
| DPO | chosen/rejected pairs | reference only | simplest, start here |
| IPO | pairs | reference | less overfitting than DPO |
| KTO | single good/bad examples | reference | no pairs needed |
| PPO (RLHF) | reward model + rollouts | reward + value | most moving parts |
| GRPO | verifiable reward, G rollouts/prompt | none (group baseline) | maths/code RL default |

## Practical rules

- β ≈ 0.1 for DPO/IPO/KTO; too small β → drift and degenerate text.
- Always keep a KL leash to the SFT model, explicitly or via β.
- Evaluate win-rate **and** length; preference tuning loves verbosity.
- GRPO group size G=8–16; reward must be verifiable or it gets hacked.
- SFT quality caps everything downstream. Fix SFT first (doc 06).
