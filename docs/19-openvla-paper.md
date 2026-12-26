# 19 · Paper notes: OpenVLA (arXiv:2406.09246)

> Kim, Pertsch, Karamcheti et al., "OpenVLA: An Open-Source
> Vision-Language-Action Model", CoRL 2024.
> Paper: https://arxiv.org/abs/2406.09246 · Project: https://openvla.github.io
>
> These are our own study notes. Every recipe below is implemented from
> scratch in this repo; no paper text or code is copied.

OpenVLA is a 7B vision-language-action (VLA) model: a pretrained
vision-language model fine-tuned so that its *output tokens are robot
actions*. It beat the closed 55B RT-2-X by **+16.5% absolute success rate**
across 29 tasks with 7× fewer parameters, and fine-tuned OpenVLA beat
from-scratch Diffusion Policy by **+20.4%** on multi-object tasks.

## Architecture (Section 3.1)

Three parts, the standard VLM recipe:

1. **Visual encoder** — image → patch embeddings. OpenVLA's Prismatic
   backbone fuses **two** pretrained encoders: SigLIP (semantic features)
   and DINOv2 (spatial features), concatenated **channel-wise** per patch.
   Total vision encoder ≈ 600M params. Fused beat SigLIP-only by ~5%
   success (Appendix D.2: 45.6% → 40.6% when DINOv2 removed).
2. **Projector** — a small **2-layer MLP** mapping vision features into the
   LLM embedding space.
3. **LLM backbone** — Llama 2 7B. Image tokens + instruction tokens form
   one sequence; training is plain next-token prediction.

Code: `vision.py` (`PatchEmbed`, `DualEncoderFusion`, `VisionProjector`,
`splice_image_tokens`).

## Actions as tokens (Section 3.2) — the core trick

Each continuous action dimension is discretised into **256 bins** spanning
the **1st–99th percentile** of that dimension in the training data
(quantiles, not min/max, so outliers cannot stretch the interval):

```
bin_width w = (q99 - q01) / 255
bin(a)      = clamp(round((a - q01) / w), 0, 255)
value(b)    = q01 + b * w
max round-trip error inside [q01, q99] = w / 2
```

The 256 bin ids **overwrite the last 256 vocabulary tokens** (least used),
so the tokenizer needs no change. Loss is cross-entropy on **action tokens
only** — image/instruction labels are masked with `-100`.

Code: `action_tokens.py` (`ActionTokenizer`, `action_only_loss`,
`action_token_accuracy`). Demo: `scripts/action_token_demo.py`.

**General lesson for LLM builders:** any continuous output (actions,
coordinates, prices, audio codes) can become classification over bins and
reuse the whole LM training stack.

## Training recipe (Sections 3.3–3.5)

| Knob | OpenVLA choice | Why it matters |
|---|---|---|
| Data | 970k robot demos, 27 datasets (Open X-Embodiment) | diversity > volume |
| Mixture | heuristic weights, largest ≈13%, smallest <0.1% | down-weight narrow data |
| Weak dataset | DROID (10%) removed for final third | watch per-source accuracy |
| Image size | 224×224 (384 gave no gain, 3× slower) | tokens² cost |
| Vision encoder | **fine-tune it** (frozen: 46.7% vs 80.0%) | features must adapt |
| Epochs | **27** (LLMs usually 1–2) | until action accuracy >95% |
| Learning rate | fixed 2e-5, **no warmup** (swept) | same as VLM pretraining |
| Batch / hardware | 2048, 64× A100, 14 days, 21,500 A100-hours | scale reference |
| Stack | AMP + FlashAttention + FSDP | standard large-model kit |
| Inference | bf16 15–16.8 GB, ~6 Hz on RTX 4090 | serving budget |

Data curation rules: only datasets with a 3rd-person camera and single-arm
end-effector control (coherent input/output space); drop **no-op actions**
(near-zero motion + unchanged gripper) or the policy learns to freeze;
**replay-filter** demonstrations that fail the task (removed 46–121 of 500
per LIBERO suite). Code: `data_mixture.py`.

Ablation that should humble every data recipe: training on BridgeData V2
only instead of the full mixture dropped success **76.3% → 45.6%**
(Appendix D.1). Mixture diversity was worth ~30 points; the fancy dual
encoder was worth ~5.

## Fine-tuning strategies (Section 5.3, Table 1)

| Strategy | Success | Trainable | VRAM (batch 16) |
|---|---:|---:|---:|
| Full fine-tuning | 69.7% | 7188.1M | 163.3 GB (FSDP) |
| Last layer only | 30.3% | 465.1M | 51.4 GB |
| Frozen vision | 47.0% | 6760.4M | 156.2 GB (FSDP) |
| Sandwich (vision+embed+last) | 62.1% | 914.2M | 64.0 GB |
| **LoRA r=32** | **68.2%** | **97.6M (1.4%)** | **59.7 GB** |
| LoRA r=64 | 68.2% | 195.2M | 60.5 GB |

LoRA rank 32 matched full FT, 8× less compute (10–15 h on **one** A100 vs
8). Rank past 32 gave nothing. Code: `finetune_strategies.py` + `lora.py`.
LoRA params per linear layer: `r × (in + out)`.

## Quantized inference (Section 5.4, Table 2)

| Precision | Bridge success | VRAM |
|---|---:|---:|
| bfloat16 | 71.3% | 16.8 GB |
| int8 | 58.1% (slow: 1.2 Hz broke control timing) | 10.2 GB |
| **int4** | **71.9%** | **7.0 GB** |

Appendix D.4 disentangles it: with blocking control (speed equalised),
int8 = 74.4%, bf16 = 70.0%, int4 = 68.8% — overlapping error bars. The
int8 drop was **latency**, not accuracy. Lesson: measure speed and quality
together; a slower model can be a worse model in a closed loop.
Code: `quantization.py`. Memory rule: `bytes = params × bits / 8`.

## Evaluation honesty (throughout)

Every number is **mean ± standard error over a stated number of rollouts**
(80–170 per approach; LIBERO: 500 trials × 3 seeds = 1500 per statistic).
Categories separate visual / motion / physical / semantic generalisation
and language grounding. Code: `metrics.py` (`success_rate`,
`format_success`, `bootstrap_ci`).

## Limitations they state (Section 6)

Single image only (no history/proprioception); throughput too low for
50 Hz control — suggested fixes: **action chunking** and **speculative
decoding** (implemented in `inference.py`); success still <90%; open
questions: base-VLM size scaling, co-training with internet VLM data,
best visual features.

## What we took into AksharMind

| Paper idea | Module |
|---|---|
| Quantile action binning + tail-vocab mapping + masked loss | `action_tokens.py` |
| Dual-encoder fusion + 2-layer MLP projector | `vision.py` |
| Mixture weights, no-op filter, replay filter | `data_mixture.py` |
| Full / frozen / sandwich / last-layer / LoRA comparison | `finetune_strategies.py` |
| int4/int8 groupwise quantization + memory math | `quantization.py` |
| Mean ± stderr reporting | `metrics.py` |
| Speculative decoding (their future work) | `inference.py` |
