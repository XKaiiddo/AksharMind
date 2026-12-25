# 13. Grammar: How It Improves, and How to Prove It

Grammar is not installed; it *emerges* because ungrammatical continuations
are improbable in good text. Your job is to feed that pressure and measure
it honestly.

## The grammar ladder

| Stage | What you see | What it needs |
|---|---|---|
| Baby | Fragments, "the and of" loops | More tokens, any decent text |
| Boyz | Full sentences, agreement errors | Educational text, dedupe |
| Men | Coherent paragraphs, rare errors | Billions of tokens + annealing |
| God | Professional English, self-correction | Quality SFT + preference data |

## Data that teaches grammar

1. **Educational web text** (FineWeb-Edu style): edited prose carries
   agreement, tense and punctuation patterns at scale.
2. **Textbooks/synthetic lessons** (Cosmopedia style): explicit patterns,
   but synthetic text can teach synthetic mistakes -- mix, never pure.
3. **Grammar contrast documents:** short natural paragraphs containing
   correct forms in varied contexts. Never train on the wrong form as if
   it were text; wrong forms belong in evaluation pairs and DPO rejected
   responses, where the label says "worse".
4. **Editing SFT:** "Correct this sentence" -> corrected sentence, with the
   rule named. This teaches repair, which pretraining alone does weakly.
5. **Hinglish grammar:** Roman Hindi has its own agreement (jana hai/hain,
   aaya/aayi). Fluent-reviewed examples only; machine-translated Hinglish
   teaches errors at scale.

## Measure with minimal pairs (BLiMP-style)

BLiMP (Warstadt et al. 2020) tests 67 grammatical phenomena with 1,000
minimal pairs each: two sentences differing minimally, one acceptable, one
not. The model passes when it assigns higher probability to the acceptable
one. Chance is 50%; GPT-2 scored 80.1%, humans 88.6% in the paper.

```bash
python scripts/grammar_eval.py --checkpoint checkpoints/latest.pt \
  --tokenizer byte --pairs examples/grammar_pairs.jsonl \
  --mc examples/multiple_choice.jsonl
```

Track per-phenomenon accuracy per checkpoint. If agreement rises but tense
stalls, your data mix -- not your architecture -- is the lever. Keep
evaluation pairs **out of training data**, or you are measuring memorisation.

## Decoding settings that protect grammar

Greedy/low temperature for formal text; top-p 0.9; repetition penalty ~1.05.
High temperature deliberately samples low-probability tokens, and low
probability often means ungrammatical. Grammar complaints are frequently
decoding complaints.

## Common grammar failure -> cause -> fix

| Failure | Likely cause | Fix |
|---|---|---|
| "He go" agreement errors | Too few tokens / noisy web data | Educational slice, more tokens |
| Tense drift mid-paragraph | Short context, weak annealing | Longer seq, quality anneal |
| Hinglish gender errors | Tiny/unreviewed Hinglish share | Fluent-reviewed data, oversample |
| Perfect grammar, wrong facts | Normal: grammar != knowledge | RAG, abstention SFT, tools |
| Grammar collapses at temp 1.2 | Decoding too adventurous | Temp 0.7, top-p, min-p |
