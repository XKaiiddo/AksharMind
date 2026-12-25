# 09 · Troubleshooting: symptom → cause → fix

| Symptom | Likely cause | Fix |
|---|---|---|
| Step-0 loss ≫ ln(vocab) | Bad init / wrong vocab in config | Check config vs tokenizer; init std 0.02 |
| Step-0 loss ≪ ln(vocab) | Label leakage (y not shifted) | y = x shifted by one; mask prompts -100 |
| Loss NaN | LR too high, fp16 overflow, no clipping | Lower LR, bf16, clip 1.0, QK-Norm on |
| Loss flat | LR too low, frozen params, wrong data dtype | Check LR schedule, grads, uint16/uint32 match |
| Val loss ≪ train loss | Val leaked into train | Re-split by document; dedupe |
| Gibberish after long training | Tokenizer/config mismatch, corrupt data | Decode training docs; verify vocab equality |
| Model never stops | `<|im_end|>` unseen in training; template mismatch | SFT with stop token; identical template |
| Half replies | Right-truncated SFT; token cap | Drop long examples; log finish reason |
| Repetition loops | Greedy decoding, undertrained | Temp 0.7/top-p 0.9/rep penalty; more tokens |
| Answers in wrong language | Data mix / SFT mirroring missing | Rebalance mix; language-mirroring SFT pairs |
| OOM on GPU | Logits tensor, micro-batch too big | Smaller micro-batch + grad accum; checkpointing |
| Training very slow | Data on slow storage, no autocast, tiny batch | Local SSD, bf16, larger batch, `torch.compile` |
| Resume restarts from 0 | Checkpoint path/config mismatch | Check resume print; same config; atomic saves |
| Great benchmark, bad chat | Contamination or harness bug | Audit data; read greedy samples |

## The golden debugging sequence

Overfit one batch → step-0 loss → label shift → causal mask → tokenizer
identity → padding → LR curve → decoded samples → greedy decode.
(`docs/05-pretraining.md` explains each step; `tests/` automates most.)
