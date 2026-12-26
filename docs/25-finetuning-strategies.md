# 25 · Fine-tuning strategies: full, LoRA, sandwich, frozen

Evidence table (OpenVLA 7B, doc 19): LoRA r=32 matched full fine-tuning
(68.2% vs 69.7%) training **1.4% of parameters** with 8× less compute.
Freezing the vision encoder was the single worst idea tested.

## The menu

| Strategy | Trains | When |
|---|---|---|
| Full FT | everything | max quality, lots of GPU |
| LoRA r=16–32 | low-rank adapters on linear layers | default choice |
| Sandwich | embeddings + first/last blocks (+vision) | middle frozen, cheap |
| Last layer only | head + final block | almost never enough |
| Frozen encoder | everything except vision | only if encoder must not drift |

Code: `finetune_strategies.apply_strategy` (freeze policies +
`trainable_report`), `lora.py` (adapters + merge).

## LoRA math

```
ΔW = (α/r) · B·A        A: (r, in), B: (out, r), B starts at zero
trainable per layer = r · (in + out)
merge: W' = W + ΔW  → zero inference overhead
```

Defaults that work: r=32, α=64 (α/r = 2), dropout 0–0.05, target all
linear layers, LR ~1e-4–2e-4 (10× full-FT LR), merge before serving.
Rank past 32 rarely helps (OpenVLA r=64 = r=32 exactly).

## Choosing

- New task, small data (10–150 demos in OpenVLA): LoRA first.
- Distribution shift in inputs (new camera/robot/domain): the encoder
  must adapt — LoRA on all linears including vision, or sandwich.
- Report trainable % and VRAM with every result, like Table 1 of the
  paper. "Fine-tuned" without those numbers is not reproducible.
