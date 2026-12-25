# 18. Experiments and Reproducibility

The difference between a model and a story about a model is a log.

## Record every run

| Field | Example |
|---|---|
| Git commit | `abc1234` |
| Config | `configs/flagship-100m.json` + diff |
| Tokenizer | file hash, vocab, training corpus |
| Data | sources, licences, shares, dedupe counts, metadata.json |
| Hardware | GPU, VRAM, measured tok/s |
| Schedule | peak/min LR, warmup, batch tokens, total steps |
| Results | val loss curve, grammar pairs, MC, greedy samples |
| Checkpoint | step, tokens seen, storage location |

## Rules that save months

- **One variable at a time** in ablations; otherwise you learn nothing.
- **Seed everything** for comparisons; report variance on small evals.
- **Overfit one batch first** after any code change (test suite does this).
- **Resume discipline:** verify the resume print shows the expected step;
  a silent fresh start has destroyed more runs than bad hyperparameters.
- **Checkpoint naming:** `stage-step-tokens.pt`, never `final2_REAL.pt`.
- **Negative results are results:** log failed runs with the reason.

## Reproducing this repo's claims

```bash
python -m pytest -q
python scripts/count_params.py configs/flagship-100m.json
python scripts/prepare_data.py --files examples/sample_text.txt \
  --tokenizer byte --out-dir data/tiny
python scripts/train.py --config configs/tiny-byte.json --data-dir data/tiny \
  --max-steps 50 --batch-size 4 --seq-len 128 --out checkpoints/latest.pt
python scripts/predict_next.py --checkpoint checkpoints/latest.pt \
  --tokenizer byte --prompt "Hello"
python scripts/grammar_eval.py --checkpoint checkpoints/latest.pt \
  --tokenizer byte --pairs examples/grammar_pairs.jsonl \
  --mc examples/multiple_choice.jsonl
```

Expected: tests pass; flagship prints 98,531,904; tiny training loss falls
from ~5.6; prediction entropy is high (Baby model guessing); grammar pairs
near chance. If your numbers differ wildly, that difference is the first
thing to investigate -- and to report in issues with full logs.
