# 05 · Pretraining: recipe, gates, and debugging order

## Recipe (flagship scale; scale LR with batch size)

- Sequence 2,048 (4,096 in annealing); global batch ~0.5M tokens/step.
- Peak LR 1.0e-3 at 0.5M-token batch (up to 1.5e-3 at 1M), min LR 1.0e-4,
  warmup ~400 steps, cosine decay — or WSD if the budget is uncertain.
- AdamW betas (0.9, 0.95), eps 1e-8, weight decay 0.1 on matrices only,
  gradient clip 1.0. (`build_optimizer` in this repo does exactly this.)
- bf16 autocast + fp32 master weights. fp16 needs a GradScaler; bf16 doesn't.
- Validation on a fixed held-out set every ~500 steps; checkpoint (model +
  optimiser + step) every ~1,000 steps, saved atomically.
- Gradient checkpointing only when memory forces it (~30% slower).

Never copy a frontier model's LR: 2e-4 would severely undertrain a 100M
model, and SmolLM2's 3e-3 was paired with a 2M-token batch.

## Loss gates (same tokenizer + same val set only)

| Tokens seen | Expected val loss | What it sounds like |
|---:|---:|---|
| 0 | ~10.40 = ln(32768) | Random |
| 100M | ~5–6 | Fragments, common words |
| 500M | ~4.2–4.8 | Broken sentences |
| 2B | ~3.6–4.0 | Short coherent text |
| 10B | ~3.2–3.4 | Fluent; SFT-ready |
| 20B | ~3.1–3.3 | Stronger grammar/facts |

Step-0 loss is a free bug detector: much higher than ln(vocab) = bad init;
much lower = label leakage (the model can see the answer).

## Debugging order (do not skip steps)

1. **Overfit one tiny batch** (`test_overfit_one_batch`). If loss won't
   crash toward 0, your code is wrong — stop and fix code, not data.
2. Step-0 loss ≈ ln(vocab).
3. Label shift: y is x shifted by one; SFT masks are -100 on prompts.
4. Causal mask test (future cannot change past logits).
5. Tokenizer identity: config vocab == tokenizer vocab; roundtrip exact.
6. Padding: pad ≠ EOS; pretraining has no padding at all.
7. LR curve: warmup then decay, planned against the real token budget.
8. Decode 10 training documents by eye. Garbage in, garbage out.
9. Greedy-decode fixed prompts at every checkpoint; read them.

## Memory and speed honesty

- Logits dominate memory: batch × seq × vocab floats. Use modest
  micro-batch + gradient accumulation (`--batch-size`, `--grad-accum`).
- Measure *your* tokens/second on *your* hardware, then plan. Example from
  real life: a 485M model on a free Colab T4 ran ~2,380 tok/s, so 900 steps
  of 32,768 tokens ≈ 3.5 hours — not the 1 hour optimism suggests.
- Free Colab disconnects. Checkpoint to Drive often; resume must print the
  resumed step. If it prints "fresh start", stop and investigate before
  overwriting your only checkpoint.
- Throughput estimates for flagship 10B (measure, don't trust): RTX 4090
  ~29 h, A100 80GB ~13 h, H100 ~6 h at high utilisation.

## Resume discipline

A checkpoint must contain config + model + optimiser + step + tokens seen
(this repo's format does). Resume with the *same* config; the training
script refuses mismatches. Keep the last two checkpoints, not only the last.
