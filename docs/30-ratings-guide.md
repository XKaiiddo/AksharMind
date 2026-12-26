# 30 · Ratings Guide: Recommended / Very Good / Good / Bad

Every rating below states its criteria. A rating without criteria is
marketing; with criteria it is engineering. Numbers come from
[29-calculations-and-predictions.md](29-calculations-and-predictions.md)
and `planning.py`. Sources: [CREDITS.md](../CREDITS.md).

**Legend:** ⭐⭐⭐ Recommended · ⭐⭐ Very Good · ⭐ Good · ✖ Bad

## Model size by use case

Criteria — *free Colab*: trains in <~12 h T4 sessions, fits 16 GB.
*Phone*: int4 weights + KV cache ≲ 2 GB. *Chatbot*: usable general
chat after SFT. *Research/learning*: teaches the full pipeline.

| Size | Free Colab | Phone | Chatbot | Research |
|---|---|---|---|---|
| 50M | ⭐⭐⭐ Recommended | ⭐⭐ Very Good | ✖ Bad | ⭐⭐⭐ Recommended |
| 100M | ⭐⭐⭐ Recommended | ⭐⭐ Very Good | ✖ Bad | ⭐⭐⭐ Recommended |
| 250M | ⭐ Good | ⭐⭐ Very Good | ✖ Bad | ⭐ Good |
| 500M | ⭐ Good | ⭐ Good | ⭐ Good | ⭐ Good |
| 1B | ✖ Bad | ⭐ Good | ⭐ Good | ⭐ Good |
| 3B | ✖ Bad | ⭐ Good | ⭐⭐ Very Good | ⭐ Good |
| 7B | ✖ Bad | ✖ Bad | ⭐⭐ Very Good | ⭐ Good |
| 10B | ✖ Bad | ✖ Bad | ⭐⭐ Very Good | ⭐ Good |

## Dataset size (tokens per parameter)

| Choice | Rating | Why (number) |
|---|---|---|
| < 5 tok/param | ✖ Bad | Model severely undertrained; you paid for params you never taught |
| 5–15 | ⭐ Good | Works, but predicted loss is visibly above optimal |
| 15–30 | ⭐⭐⭐ Recommended | Chinchilla compute-optimal zone (Hoffmann et al. 2022) |
| 30–200 | ⭐⭐ Very Good | Overtraining: best quality per inference rupee for ≤1B models |
| > 200 | ⭐ Good | Only with excellent, deduplicated data; diminishing returns |
| Same data > 4 epochs | ✖ Bad | Repeated data value collapses (Muennighoff et al. 2023) |
| Dirty web scrape, no dedupe | ✖ Bad | OpenVLA lesson: data diversity/quality moved results by ~30 points |

## Architecture choices

| Choice | Rating | Why |
|---|---|---|
| RMSNorm + pre-norm | ⭐⭐⭐ Recommended | Stable at depth; LLaMA-family standard (Zhang & Sennrich 2019) |
| RoPE | ⭐⭐⭐ Recommended | Relative positions, length extrapolation with scaling (Su et al. 2021) |
| Learned absolute positions | ✖ Bad | Hard context wall, worse extrapolation |
| GQA (kv_heads = heads/4) | ⭐⭐⭐ Recommended | KV cache ÷4, quality ≈ MHA (Ainslie et al. 2023) |
| MHA at 7B+ serving | ⭐ Good | Fine quality, 4× KV cache of GQA — you pay in memory |
| MQA | ⭐ Good | Smallest KV cache, small quality drop |
| SwiGLU FFN (ff ≈ 2.7×d) | ⭐⭐⭐ Recommended | Better loss/param than GELU MLP (Shazeer 2020) |
| Tied embeddings < 1B | ⭐⭐⭐ Recommended | Saves vocab·d params (100M flagship: 18.9M = 19% of model) |
| Tied embeddings ≥ 3B | ⭐ Good | Savings shrink; untied usually slightly better |
| QK-Norm | ⭐⭐ Very Good | Cheap training-stability insurance |
| Dropout in pretraining | ✖ Bad | Data seen ~once; dropout just slows learning |
| Vocab 32k @ 100M | ⭐⭐⭐ Recommended | Embedding = 19% of params; bigger vocab starves the body |
| Vocab 128k @ 100M | ✖ Bad | Embedding alone = 128k·576 = 74M of your 100M |
| Vocab 64k–128k @ 7B | ⭐⭐⭐ Recommended | Embedding share small; better compression, esp. Hindi/code |
| Context 2048 @ ≤500M | ⭐⭐⭐ Recommended | Attention cost ∝ ctx²; most data is short |
| Context 128k from scratch | ✖ Bad | Train short, extend with RoPE scaling (docs/14) |

## Training choices

| Choice | Rating | Why |
|---|---|---|
| AdamW (β 0.9/0.95, wd 0.1) | ⭐⭐⭐ Recommended | The proven default (Loshchilov & Hutter 2019) |
| Muon (hidden matrices) + AdamW (embeddings) | ⭐⭐ Very Good | Faster loss drop in recent reports; younger, test it (Jordan et al. 2024) |
| SGD for LLM pretraining | ✖ Bad | Much worse loss at same compute |
| bf16 mixed precision | ⭐⭐⭐ Recommended | fp32 range, half memory, no loss-scaling dance |
| fp16 without loss scaling | ✖ Bad | Overflow → NaN; bf16 exists, use it |
| Pure fp32 training | ⭐ Good | Correct but ~2× memory and slower; only for tiny models |
| Warmup 1–2% + cosine to 10% | ⭐⭐⭐ Recommended | Standard stable recipe |
| Constant LR, no warmup | ✖ Bad | Early loss spikes / divergence risk |
| Gradient checkpointing | ⭐⭐ Very Good | ~30% slower, activations ÷~layers — enables bigger batch/model |
| Gradient accumulation | ⭐⭐⭐ Recommended | Big effective batch on small GPU, near-free |
| Batch < 0.1M tokens @ 1B+ | ✖ Bad | Noisy gradients, poor GPU use (critical batch grows with size) |
| ZeRO-3 / FSDP @ 7B | ⭐⭐⭐ Recommended | 113 GB state → ~14 GB/GPU on 8 GPUs (Rajbhandari et al. 2020) |
| Single GPU @ 7B full FT | ✖ Bad | 113 GB state alone exceeds 80 GB A100/H100 |
| LoRA r=32 fine-tuning | ⭐⭐ Very Good | OpenVLA: 1.4% trainable params ≈ full FT quality (Hu et al. 2021) |

## Inference / serving choices

| Choice | Rating | Why |
|---|---|---|
| KV cache on | ⭐⭐⭐ Recommended | Without it decode is O(ctx) recompute per token |
| bf16 serving | ⭐⭐⭐ Recommended | Reference quality, 2 B/param |
| int8 quantization | ⭐⭐ Very Good | ~1 B/param, tiny quality loss |
| int4 quantization | ⭐⭐ Very Good | 0.5 B/param; OpenVLA measured ≈ bf16 quality at 7B |
| int2 / 1-bit | ✖ Bad | Quality falls off a cliff for general chat today |
| Temperature 0.7, top-p 0.9 (chat) | ⭐⭐⭐ Recommended | Balanced creativity/coherence starting point |
| Temperature 0 (greedy) for facts/code | ⭐⭐ Very Good | Deterministic, best for exact answers |
| Temperature > 1.2 | ✖ Bad | Rambling, incoherent output |
| Speculative decoding | ⭐⭐ Very Good | 2–3× decode speedup when draft model is good (Leviathan et al. 2023) |
| Batch-1 latency promises from peak TFLOPS | ✖ Bad | Decode is bandwidth-bound: tok/s ≤ bandwidth / weight_bytes |

## Post-training choices

| Choice | Rating | Why |
|---|---|---|
| SFT before anything else | ⭐⭐⭐ Recommended | Chat behaviour comes from SFT, not pretraining |
| DPO after SFT | ⭐⭐ Very Good | Simple, stable preference tuning (Rafailov et al. 2023) |
| PPO/RLHF first project | ⭐ Good | Powerful but complex/unstable; earn it after DPO works |
| GRPO for reasoning | ⭐⭐ Very Good | Strong recent results (Shao et al. 2024); needs verifiable rewards |
| Training on model outputs unchecked | ✖ Bad | Model collapse / error amplification |
| Claiming "GPT-level" for a 100M model | ✖ Bad | Dishonest; predicted PPL 34.9 vs frontier ~single digits |

## The honest summary

- **Best first serious model:** 100M, 32k vocab, 2B+ clean tokens
  (overtrain toward 10B if GPU time allows) — ⭐⭐⭐ Recommended.
- **Best small product model:** 500M–1B overtrained, int4 serving — ⭐⭐.
- **Best quality you can self-train:** 3B–7B with real budget — ⭐⭐,
  but ✖ Bad idea on free tiers.
- **Worst mistake:** big model + tiny dirty dataset. A 100M model on
  10B clean tokens beats a 1B model on 200M dirty tokens in real
  answers, at a fraction of the cost.
