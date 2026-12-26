# 29 · Calculations & Predictions: 50M → 10B

> Every number in this doc is computed by
> [`src/model_from_scratch/planning.py`](../src/model_from_scratch/planning.py)
> from the formulas below. Run it yourself:
> `python scripts/plan_model.py --ladder`
> Estimates are labelled with their assumptions. Full source credits:
> [CREDITS.md](../CREDITS.md).

![Size ladder](../assets/size-ladder.svg)

![Scaling curves](../assets/scaling-curves.svg)

## The one question: "itna parameter wala model, kitna dataset lagega?"

**Rule (Chinchilla, Hoffmann et al. 2022):**

```
optimal_tokens ≈ 20 × parameters
```

| Model | Optimal tokens | Raw text (~4 bytes/token) |
|---|---|---|
| 100M | ~2.0B tokens | ~8 GB |
| 500M | ~9.7B tokens | ~39 GB |
| 1B | ~19.3B tokens | ~77 GB |
| 7B | ~141.6B tokens | ~566 GB |
| 10B | ~202.7B tokens | ~811 GB |

But read the ratings — 20 is *compute-optimal*, not *best possible*:

| Tokens/parameter | Rating | Meaning |
|---|---|---|
| < 5 | **Bad** | Severely undertrained, model wastes its size |
| 5–15 | **Good** | Undertrained, loss left on the table |
| 15–30 | **Recommended** | Chinchilla compute-optimal zone |
| 30–200 | **Very Good** (small deployed models) | Overtrained on purpose — training paid once, inference forever |
| > 200 | **Good only with excellent data** | Diminishing returns |

Example: a 100M model trained on 10B tokens (100 tok/param) is *better*
than the same 100M on 2B tokens, it just cost 5× more training compute
for the same inference cost. That trade is **Very Good** for a model
you will serve, **Bad** economics for a one-off experiment.

## Every formula, written out

```
Parameters (exact, tied embeddings):
  P = vocab·d + L·[ 2d² + 2·d·kv_heads·head_dim + 3·d·ff + 2d ] + d
  (untied LM head adds another vocab·d)

Dataset:            tokens = tokens_per_parameter × P
                    text_GB ≈ tokens × 4 bytes / 1e9   (assumption)
                    token_ids_GB = tokens × 4 (uint32) or × 2 (uint16)

Training FLOPs:     C ≈ 6 · P · tokens        (attention quadratic ignored)
GPU-hours:          C / (peak_TFLOPS·1e12 × MFU × num_GPUs) / 3600
Cost:               GPU-hours × price_per_hour   (price = your provider)
MFU:                achieved_FLOPs_per_sec / peak_FLOPs_per_sec

Training memory (mixed-precision AdamW, before activations):
  16 bytes/param = bf16 weights 2 + bf16 grads 2 + fp32 master 4
                   + Adam m 4 + Adam v 4
  ZeRO-1 shards optimizer, ZeRO-2 also grads, ZeRO-3 also weights
  (divide the sharded parts by num_GPUs)

Inference memory:   fp32 4 B/param · bf16 2 · int8 1 · int4 0.5
KV cache:           2 · layers · kv_heads · head_dim · context · batch
                    × bytes_per_value
Decode speed bound: tok/s ≤ memory_bandwidth / weight_bytes  (batch 1)
                    real systems reach ~50–80% of this bound

Predicted loss (Chinchilla surface, Hoffmann et al. 2022, approach 3):
  L(N, D) = 1.69 + 406.4 / N^0.34 + 410.7 / D^0.28
  N = non-embedding parameters, D = training tokens
Perplexity:         PPL = exp(L)
Bits per byte:      BPB ≈ L / ln(2) / bytes_per_token

Heuristics (labelled, always sweep):
  peak_LR ≈ 6e-4 × (1e8 / P)^0.25
  batch_tokens ≈ min(8M, 0.5M × sqrt(P / 1e8))
  warmup ≈ 1–2% of steps, cosine decay to ~10% of peak
  steps = tokens / batch_tokens
```

GPU peaks used (NVIDIA spec sheets, dense bf16/fp16 tensor):
T4 = 65 TFLOPS / 16 GB / 320 GB/s · A100 = 312 / 80 GB / 1935 GB/s ·
H100 = 989 / 80 GB / 3350 GB/s. MFU assumption everywhere: **0.35**.

## The full ladder (computed, 20 tokens/parameter, A100 @ 35% MFU)

| Size | Exact params | Architecture | Data | Text | FLOPs | A100 hrs | Example cost* | Train mem | bf16/int4 | Pred. loss | PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50M | 50,608,128 | 12×512 h8/kv2 ff1408 v32768 ctx2048 | 1.01B | 4.0 GB | 3.07e+17 | 1 | $1 | 0.8 GB | 0.10/0.03 GB | 4.046 | 57.1 |
| 100M | 98,531,904 | 24×576 h9/kv3 ff1408 v32768 ctx2048 | 1.97B | 7.9 GB | 1.17e+18 | 3 | $4 | 1.6 GB | 0.20/0.05 GB | 3.552 | 34.9 |
| 250M | 236,494,080 | 18×1024 h16/kv4 ff2816 v32768 ctx2048 | 4.73B | 18.9 GB | 6.71e+18 | 17 | $26 | 3.8 GB | 0.47/0.12 GB | 3.101 | 22.2 |
| 500M | 484,521,472 | 36×1024 h16/kv4 ff3072 v49152 ctx2048 | 9.69B | 38.8 GB | 2.82e+19 | 72 | $107 | 7.8 GB | 0.97/0.24 GB | 2.817 | 16.7 |
| 1B | 967,428,096 | 36×1536 h24/kv6 ff4096 v49152 ctx4096 | 19.35B | 77.4 GB | 1.12e+20 | 286 | $429 | 15.5 GB | 1.93/0.48 GB | 2.599 | 13.5 |
| 3B | 2,836,590,720 | 36×2560 h32/kv8 ff6912 v65536 ctx4096 | 56.73B | 226.9 GB | 9.66e+20 | 2,456 | $3,684 | 45.4 GB | 5.67/1.42 GB | 2.350 | 10.5 |
| 7B | 7,080,242,688 | 30×4096 h32/kv8 ff14336 v65536 ctx8192 | 141.60B | 566.4 GB | 6.02e+21 | 15,302 | $22,953 | 113.3 GB | 14.16/3.54 GB | 2.187 | 8.9 |
| 10B | 10,133,814,272 | 44×4096 h32/kv8 ff14336 v65536 ctx8192 | 202.68B | 810.7 GB | 1.23e+22 | 31,347 | $47,021 | 162.1 GB | 20.27/5.07 GB | 2.134 | 8.5 |

\*Example cost uses an illustrative $1.50/A100-hour. Check your
provider's real price before budgeting. Train memory excludes
activations. Loss/PPL are Chinchilla-fit estimates on Chinchilla-like
data — your corpus quality moves real loss a lot, in both directions.

## Worked example 1 — flagship 100M (98,531,904 params)

```
tokens        = 20 × 98,531,904            = 1.97B tokens (~7.9 GB text)
FLOPs         = 6 × 98,531,904 × 1.97e9    = 1.17e18
A100 hours    = 1.17e18 / (312e12 × 0.35) / 3600 ≈ 3.0 hours
T4 hours      = 1.17e18 / (65e12 × 0.35) / 3600  ≈ 14.3 hours
train memory  = 98,531,904 × 16 bytes      = 1.6 GB (+ activations)
inference     = bf16 0.20 GB · int4 0.05 GB
KV cache      = 2·24·3·64·2048·2 bytes     = 0.038 GB at full context
predicted     = loss 3.55 nats, PPL 34.9 (Chinchilla estimate)
peak LR start ≈ 6.0e-4 · batch ≈ 0.52M tokens · steps ≈ 3,800
```

**Prediction — how will it respond?** Fluent short sentences and basic
facts if the data is clean; reasoning unreliable; it will sound
confident while being wrong. **Bad** as a general chatbot,
**Recommended** for learning and for a narrow domain. Overtrain it to
100 tok/param (9.9B tokens) and predicted loss drops to ~3.1 — same
inference cost, better answers. That is the single best upgrade at
this size.

## Worked example 2 — 1B (967,428,096 params)

```
tokens = 19.35B (~77 GB text) · FLOPs = 1.12e20
A100 ≈ 286 GPU-hours (~12 days on 1 GPU, ~1.5 days on 8)
train memory 15.5 GB (fits one A100-80GB with activations + checkpointing)
inference bf16 1.93 GB · int4 0.48 GB → phone/laptop class
predicted loss 2.60, PPL 13.5 · peak LR ≈ 3.4e-4 · batch ≈ 1.63M tokens
```

**Prediction:** good chat after SFT, summarisation, simple reasoning.
Smallest size that feels like a real assistant. **Good** chatbot,
**Bad** for free Colab (286 A100-hours is not a free-tier project).

## Worked example 3 — 7B (7,080,242,688 params)

```
tokens = 141.6B (~566 GB text) · FLOPs = 6.02e21
A100 ≈ 15,302 GPU-hours = 638 days on 1 GPU, ~10 days on 64 GPUs
train memory 113 GB no-ZeRO → ZeRO-3 on 8 GPUs ≈ 14 GB/GPU (+ activations)
inference bf16 14.16 GB · int4 3.54 GB · KV cache 1.01 GB @ 8k ctx batch 1
decode bound on A100 bf16: 1935 GB/s / 14.16 GB ≈ 137 tok/s (batch 1)
predicted loss 2.19, PPL 8.9 · peak LR ≈ 2.1e-4 · batch ≈ 4.4M tokens
```

**Prediction:** the classic open-model class — strong general chat,
code and reasoning *with* good data + SFT/DPO. **Very Good** chatbot,
**Bad** for free Colab and **Bad** for phone (int4 3.54 GB + KV cache
is too much for most phones). Honest warning: 7B done badly (dirty
data, no SFT) answers worse than 1B done well. Size is not quality;
size × data quality is.

## Prediction honesty box

- Loss/PPL predictions come from one paper's fit (Chinchilla). Real
  loss depends on your data mix, tokenizer fertility, and training
  stability. Treat ±0.2 nats as normal error.
- Capability descriptions are qualitative summaries of what models in
  each class demonstrably do (GPT-2/LLaMA/SmolLM-class evidence),
  not measurements of AksharMind checkpoints — this repo ships no
  pretrained weights.
- GPU-hours assume 35% MFU. Beginners often see 10–20% MFU; multiply
  hours by ~2 if your pipeline is unoptimised.
- Costs are illustrative. Electricity, storage, failed runs and your
  time are real costs too — budget 1.5–2× the GPU line.

Credits for every formula and number source: [CREDITS.md](../CREDITS.md).
Ratings for every other choice: [30-ratings-guide.md](30-ratings-guide.md).
