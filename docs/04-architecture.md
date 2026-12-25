# 04 · Architecture: a modern decoder, explained

![Architecture](../assets/architecture.svg)

The model in `src/model_from_scratch/model.py` is the same family as
Llama/Qwen/SmolLM-class models, written to be read top to bottom.

## Each choice, and why

- **Decoder-only, causal mask** — each token predicts the next; position *t*
  may only see positions ≤ *t*. Tested: changing the last token cannot
  change earlier logits.
- **Pre-RMSNorm** — normalise before each sub-layer; stable at depth and at
  large learning rates. RMSNorm skips mean-centring (cheaper, works as well).
- **RoPE** — position is encoded by rotating query/key vectors; relative
  distance falls out of the dot product. Theta 100,000 suits 2k–4k context.
- **Grouped-Query Attention (GQA)** — 9 query heads share 3 KV heads
  (flagship). KV cache shrinks 3x vs full MHA with minimal quality loss.
- **QK-Norm** — RMSNorm on queries/keys before RoPE; prevents attention
  logits from exploding at high LR.
- **SwiGLU** — gated feed-forward `down(silu(gate(x)) * up(x))`; better
  quality per parameter than ReLU/GELU MLPs.
- **No biases** — fewer parameters, no measurable loss at this scale.
- **Tied embeddings** — input embedding = output head. At 100M this saves
  ~19M parameters (~19%) for other layers.
- **Dropout 0.0** — pretraining data is seen ~once; dropout mostly slows
  learning. Revisit only for tiny repeated corpora.
- **Residual init scaling** — output projections init with
  `0.02 / sqrt(2 * layers)` so the residual stream stays sane with depth.

## Configs in this repo (exact parameter counts)

| Config | Params | Vocab | Hidden | Layers | Q/KV heads | Context |
|---|---:|---:|---:|---:|---|---:|
| `tiny-byte.json` | 4,494,976 | 264 | 256 | 6 | 8/4 | 512 |
| `small-40m.json` | 39,598,080 | 8,192 | 512 | 12 | 8/4 | 1,024 |
| `flagship-100m.json` | **98,531,904** | 32,768 | 576 | 24 | 9/3 | 2,048 |
| `large-485m.json` | 484,521,472 | 49,152 | 1,024 | 36 | 16/4 | 1,024 |

Verify any config yourself: `python scripts/count_params.py configs/flagship-100m.json`.
The test suite asserts the formula equals the real model, including the
flagship's 98,531,904.

## Sizing rules of thumb

- `hidden_size` divisible by `num_heads`; `num_heads` divisible by
  `num_kv_heads`; `head_dim = hidden/heads` even (RoPE) and usually 64.
- SwiGLU intermediate ≈ 2.4–2.7 × hidden, rounded to a multiple of 64/128
  for GPU efficiency (flagship: 1408 ≈ 2.44 × 576).
- Deeper-and-narrower usually beats shallower-and-wider at fixed params
  for language modelling, until optimisation gets hard.
- Embedding share: if vocab × hidden is >~30% of params, shrink the vocab
  or grow the model.

## What is deliberately NOT here (v1)

Mixture-of-Experts, MLA, sliding-window attention, MTP heads, speculative
decoding. Each adds failure modes. Master the dense baseline, measure, then
add one idea at a time with an ablation. Novelty without measurement is how
public repos get mocked — correctly.
