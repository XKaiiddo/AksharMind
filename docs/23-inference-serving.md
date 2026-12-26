# 23 · Inference and serving

## KV cache math

```
cache bytes = 2 · layers · kv_heads · head_dim · seq_len · batch · bytes/elem
```

GQA/MQA exist to shrink `kv_heads`. Example: 32 layers, 8 KV heads,
head_dim 128, seq 4096, bf16 → 512 MB per sequence. Batch 32 → 16 GB of
cache alone. Code: `inference.kv_cache_bytes`.

## Sampling (code: `sampling.py`)

| Knob | Formula / rule | Typical |
|---|---|---|
| Temperature | p ∝ exp(logit/T) | 0.7 chat, 0 greedy/eval |
| Top-k | keep k best | 40 |
| Top-p | smallest set with cumulative p ≥ P | 0.9 |
| Min-p | keep p_i ≥ min_p · max p | 0.05–0.1 |
| Repetition penalty | seen positive logits ÷ θ | 1.1–1.2 |

## Speculative decoding

Draft model proposes γ tokens; target verifies in one pass. Accept draft
token x with probability `min(1, p(x)/q(x))`, else resample from
`norm(max(0, p−q))` — output distribution stays **exactly** the target's.

```
expected tokens/round = (1 − a^(γ+1)) / (1 − a)     a = acceptance rate
speedup = tokens/round ÷ (1 + γ · draft_cost_ratio)
```

At a=0.8, γ=4, draft 10× cheaper: ~2.4× speedup. Code:
`inference.expected_speculative_tokens`, `speculative_speedup`,
`verify_draft_token`. OpenVLA lists this (plus action chunking) as the
path to high-frequency control.

## Continuous batching

Static batching wastes slots on finished sequences. Continuous batching
admits a new request the step another finishes. Toy scheduler:
`inference.ContinuousBatcher`. Real systems (vLLM class) add paged KV
cache, prefix caching and chunked prefill — concepts to learn next.

## Serving checklist

- bf16 or int4 weights (doc 22); measure tokens/sec **and** quality.
- Stream tokens; cap max_new_tokens; stop strings; timeout per request.
- Remote inference server pattern (OpenVLA ships one): thin client,
  GPU box elsewhere. Our stdlib API is in `scripts/serve_api.py`.
