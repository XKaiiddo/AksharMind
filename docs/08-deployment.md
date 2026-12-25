# 08 · Deployment: serving a small model well

## Inference essentials (implemented in this repo)

- **KV cache** — past keys/values computed once. Flagship: 18 KiB/token
  (bf16), ~37 MB at 2,048 context, ~74 MB at 4,096. Proven equal to
  uncached logits in tests.
- **Sampling defaults** — temperature 0.7, top-p 0.9, repetition penalty
  ~1.05 for chat; temperature 0 for evaluation/facts. Shortest complete
  answer by default.
- **Finish reasons** — always log/return `stop` vs `length`. Offer
  auto-continue (max ~3, seeded with the tail) instead of silent truncation.
- **Context accounting** — prompt + generation ≤ `max_seq_len`, always.
  Summarise or drop oldest turns; never exceed position budget.

## Sizes

Flagship weights: ~197 MB bf16, ~99 MB int8, ~55 MB int4 (GGUF-class).
Export paths: safetensors (master), GGUF for llama.cpp, ONNX for
browser/mobile. CPU inference is usable at 100M; GPU is fast. Quantise only
after evaluating the quantised model — quality loss is real, measure it.

## Model card checklist (publish with any release)

- Architecture + exact parameter count + config file.
- Tokenizer: yours or borrowed, vocab size, languages, fertility.
- Data: sources, shares, licences, total tokens, epochs, dedup method.
- Training: hardware, wall-clock, LR schedule, batch tokens, precision.
- Evaluation: harness, splits, dates, greedy samples, limitations.
- Intended use / out-of-scope use / known failure modes.
- Honest label: from-scratch, fine-tune, or distillation. Never blur these.

## Safety before real users

A small model still hallucinates, repeats training biases, and can produce
unsafe text. Add input/output filtering appropriate to your use case, a
report/block path for chat products, age gating where required, and never
present generated medical/legal/financial text as professional advice.
