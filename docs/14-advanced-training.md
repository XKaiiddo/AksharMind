# 14. Advanced Training: LoRA, DPO, Distillation, MoE, Long Context

Everything here is implemented in this repo and unit-tested. Order matters:
pretrain -> SFT -> preferences. Advanced methods polish a working model;
they cannot resurrect an undertrained base.

## LoRA: train 0.1-1% of parameters

Freeze base weights, train low-rank update `ΔW = (alpha/r) * B @ A` beside
attention projections (Hu et al., arXiv:2106.09685). B starts at zero, so
training starts exactly at base behaviour. Merge afterwards for free
inference.

```bash
python scripts/train_lora.py --checkpoint checkpoints/sft.pt \
  --data examples/sft_example.jsonl --tokenizer byte \
  --out checkpoints/lora-merged.pt --rank 8
```

Use for: style/persona adapters, domain tweaks, cheap experiments.
Not for: teaching a base model language from zero.

## DPO: preferences without a reward model

Train on (chosen, rejected) pairs against a frozen reference copy
(Rafailov et al., arXiv:2305.18290). Loss starts at log(2)=0.693 when the
model has no preference; watch the reward margin, not just the loss.

```bash
python scripts/train_dpo.py --checkpoint checkpoints/sft.pt \
  --data examples/preference_example.jsonl --tokenizer byte \
  --out checkpoints/dpo.pt
```

Good pairs: helpful vs evasive, correct vs confident-wrong, abstain vs
hallucinate, grammatical vs broken. Beta 0.1 default; lower LR than SFT
(5e-7 full-model here) because preference data is small and precious.
PPO/GRPO-style RL needs verifiable rewards (maths answers, code tests) and
far more infrastructure; do DPO first, RL only with a reward you can audit.

## Distillation: teacher distributions, honestly labelled

Train a small student on a teacher's softened next-token distributions
(KL divergence) plus hard labels. Powerful -- and the student is then
partly *derived* from the teacher. Label it distilled, check the teacher's
licence/terms, and never market it as pure from-scratch. This repo's core
path uses no teacher; distillation is documented so you can recognise the
trade-off, not smuggled in.

## MoE: more parameters, same compute per token

`configs/flagship-moe.json`: 4 experts, top-2 routing, 156,979,776 total /
98,587,200 active parameters. A router sends each token to 2 of 4 SwiGLU
experts; a Switch-style auxiliary loss (arXiv:2101.03961) prevents collapse
onto one expert. Our implementation loops over experts for readability;
production uses grouped GEMMs. MoE helps when you have data and memory but
limited compute per token; it hurts when data is scarce (experts starve).

## Long context: RoPE scaling is not magic

`rope_scaling_factor` implements position interpolation: positions are
divided by the factor so longer sequences fit the trained angle range.
YaRN (arXiv:2309.00071) refines this per-frequency and needs fine-tuning on
long data plus perplexity evaluation at the new length. Scaling the config
without long training data gives a model that *accepts* long input and
*ignores* most of it. Evaluate needle retrieval before claiming context.

## Compute planning

```bash
python scripts/compute_plan.py --config configs/flagship-100m.json \
  --tokens 10000000000 --tokens-per-second 25000 --price-per-hour 0.5
```

FLOPs ~ 6*N*D. Time from *measured* tok/s only. The flagship at 10B tokens
and 25k tok/s is ~111 hours -- that number, known in advance, is the
difference between a plan and a surprise.
