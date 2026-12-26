# 22 · Quantization: int8 / int4 serving

## Formula (groupwise affine)

Split each weight row into groups of g (128 is typical). Per group:

```
scale = (max - min) / (2^bits - 1)
q     = clamp(round((w - min) / scale), 0, 2^bits - 1)
ŵ     = q · scale + min
memory = params × bits / 8 bytes   (+ scales overhead, negligible)
```

Code: `quantization.py` (`quantize_groupwise`, `dequantize_groupwise`,
`quantization_error`, `model_memory_bytes`, `training_memory_bytes`).

## What the evidence says (OpenVLA, 7B model)

| Precision | Quality | VRAM | Speed note |
|---|---|---:|---|
| bfloat16 | 71.3% success | 16.8 GB | baseline |
| int8 | 58.1% → 74.4% when speed equalised | 10.2 GB | dequant overhead slowed it |
| int4 | 71.9% | 7.0 GB | faster: less memory traffic |

Rules of thumb:

- **int4 groupwise usually costs ~nothing** in quality for LLM weights;
  verify on your own eval (perplexity delta < 1% is a sane gate,
  `perplexity_delta_ok`).
- int8 weight-only can be *slower* than bf16 on some kernels. Benchmark
  tokens/sec, not just memory.
- Quantize weights, keep activations bf16 (weight-only quantization).
- Smaller groups (64/32) = less error, slightly more overhead.
- Embeddings and the LM head are often kept at higher precision.

## Training memory (for planning)

Mixed-precision AdamW ≈ **18 bytes/param** before activations
(bf16 weights 2 + fp32 master 4 + fp32 grads 4 + Adam m/v 8).
Pure fp32 AdamW = 16 bytes/param. A 100M model ≈ 1.8 GB of state —
activations and fragmentation decide the rest. See doc 24 for ZeRO/FSDP
sharding formulas.
