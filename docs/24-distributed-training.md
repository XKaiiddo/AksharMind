# 24 · Distributed training concepts + formulas

OpenVLA's stack is the industry default: **AMP (mixed precision) +
FlashAttention + FSDP** on 64 A100s. Code for every formula below:
`distributed.py`.

## Parallelism menu

| Type | Splits | Communication | Use when |
|---|---|---|---|
| DDP | data | gradient all-reduce | model fits on 1 GPU |
| ZeRO/FSDP | optimiser/grads/params | all-gather + reduce-scatter | state too big |
| Tensor parallel | matrices within layer | all-reduce per layer | very wide model, fast interconnect |
| Pipeline parallel | layers across GPUs | activations between stages | very deep model |
| Sequence/context parallel | sequence dim | ring attention exchange | very long context |

## ZeRO memory per GPU (mixed precision, P params, N GPUs)

```
stage 0 (DDP):        16P
stage 1 (shard optim): 4P + 12P/N
stage 2 (+ grads):     2P + 14P/N
stage 3 / FSDP:        16P/N
```

7B model, 64 GPUs: stage 0 = 112 GB/GPU (impossible), stage 3 = 1.75 GB/GPU
of state. Activations still need checkpointing at large batch/seq.

## Communication and bubbles

```
ring all-reduce traffic/GPU/step = 2(N−1)/N × grad_bytes
pipeline bubble fraction         = (p−1)/(m+p−1)   p stages, m micro-batches
effective batch = micro_batch × GPUs × accumulation_steps
```

OpenVLA: batch 2048 on 64 GPUs = 32 sequences/GPU/step before accumulation.

## Practical ladder

1. Single GPU: AMP + gradient checkpointing + accumulation.
2. Model state > GPU: FSDP/ZeRO-3.
3. Still too slow: add tensor/pipeline parallel (needs NVLink-class links;
   on PCIe, data parallel usually wins).
4. Always: checkpoint model+optimiser+step+data order; resume must be
   bit-exact enough to trust (doc 18).
