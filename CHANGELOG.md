# Changelog

## 0.3.0 — OpenVLA paper expansion

Studied OpenVLA (Kim et al., arXiv:2406.09246) end to end and implemented
every transferable recipe from scratch, plus a broad LLM-building
expansion. Tests: 35 → 56, all passing.

New modules (`src/model_from_scratch/`):
- `action_tokens.py` — quantile action binning (256 bins, q01–q99),
  tail-vocab mapping, action-only masked loss, token accuracy.
- `vision.py` — ViT patch embedding, dual-encoder channel fusion
  (SigLIP+DINOv2 style), 2-layer MLP projector, image-token splicing.
- `data_mixture.py` — mixture probabilities/temperature, expected
  repeats, no-op action filter, failed-demonstration filter.
- `finetune_strategies.py` — full / frozen-vision / sandwich /
  last-layer freeze policies with trainable-parameter reports.
- `quantization.py` — int8/int4 groupwise affine quantize/dequantize,
  error metrics, weight + training memory formulas.
- `scaling.py` — Chinchilla loss surface, compute-optimal (N, D),
  MFU, doubling-gain analysis, Kaplan contrast.
- `sampling.py` — temperature, top-k, top-p, min-p, repetition penalty.
- `rl.py` — IPO, KTO, PPO clipped objective, GRPO advantages.
- `inference.py` — KV-cache bytes, speculative decoding math +
  accept/reject step, continuous-batching scheduler.
- `distributed.py` — ZeRO stage memory, all-reduce traffic, pipeline
  bubble, gradient accumulation.
- `stability.py` — z-loss, logit softcap, grad clipping, loss-spike
  detector, WSD schedule.
- `metrics.py` — success rate ± stderr, pass@k, ECE, bootstrap CI.
- `optimizers.py` — Muon (Newton-Schulz orthogonalisation) + hybrid
  Muon/AdamW parameter split.
- `attention_variants.py` — sliding-window mask, ALiBi, MLA KV
  compression.

New docs: 19 (OpenVLA paper notes with all numbers/formulas), 20
(vision-language-action), 21 (scaling laws), 22 (quantization), 23
(inference/serving), 24 (distributed training), 25 (fine-tuning
strategies), 26 (preference/RL), 27 (data mixtures), 28 (formula
cheatsheet). New demo: `scripts/action_token_demo.py`.

## 0.2.0

Flagship 98,531,904-parameter config, MoE variant, LoRA, DPO, byte-BPE
tokenizer, data cleaning, next-token analysis, embeddings/analogy,
grammar evaluation, tools, stdlib OpenAI-compatible API, 18 docs,
35 tests.

## 0.1.0

Initial decoder-only Transformer (RMSNorm, RoPE, GQA, QK-norm, SwiGLU,
tied embeddings, KV cache), tokenizer, data pipeline, pretraining, SFT,
evaluation.
