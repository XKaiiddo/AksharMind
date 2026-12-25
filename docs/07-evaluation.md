# 07 · Evaluation: numbers you can defend in public

Public repos get mocked for inflated claims, not for small models. Evaluate
like a scientist and publish like one.

## Three layers, always together

1. **Validation loss / perplexity** — same tokenizer, same held-out set,
   fixed windows (seeded). Comparable only across your own checkpoints.
2. **Greedy samples** — fixed prompts, temperature 0, read them yourself.
   (`scripts/evaluate.py` prints both.)
3. **Task tests** — grammar minimal pairs, greeting/stop behaviour,
   paraphrase robustness, abstention, grounded QA with distractors.

## Behavioural acceptance suite (every checkpoint)

- Greedy completions: "The capital of France is…", "Water is made of…",
  a code prompt, a story prompt.
- Grammar: minimal pairs (correct vs incorrect sentence scoring) and
  editing (fix ≥8 of 10 seeded errors without changing meaning).
- Chat: English + Hinglish greetings, natural stop (`finish_reason=stop`),
  language mirroring.
- Generalisation: paraphrased questions, novel entity combinations,
  questions the model should abstain on.
- Reliability: length finishes <1% and repetition aborts <1% over sampled
  conversations.

## Benchmark expectations at 10B tokens (estimates, not promises)

Val loss ~3.2–3.4 · BLiMP-style grammar ~78–82% · HellaSwag ~30–38% ·
ARC-Easy ~45–55% · PIQA ~62–68% · MMLU ~25–30% (near guessing) ·
GSM8K ~0–3% direct. If your numbers are far above these, suspect
contamination or a broken harness before celebrating.

## Rules

- Never train on benchmark/test data. Keep a contamination log.
- Report the harness, split, shots, and date with every number.
- A single cherry-picked generation is marketing, not evaluation.
- Compare against the right peers: other ~100M models, not GPT-class systems.
- Publish failures too. "Known limitations" sections build trust.
