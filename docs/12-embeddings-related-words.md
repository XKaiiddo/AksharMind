# 12. Embeddings: Related Words, Meaning as Geometry

Every token starts as a learned vector (its embedding). Tokens used in
similar contexts are pushed toward similar vectors by training -- the
**distributional hypothesis**: a word is characterised by the company it
keeps. With tied embeddings the same table also scores output tokens, so
geometry and prediction are two views of one matrix.

## Cosine similarity

```text
sim(u, v) = (u . v) / (||u|| * ||v||)     in [-1, 1]
```

Direction matters, length mostly reflects frequency. Nearest neighbours of
"king" in a well-trained model are royal/family words; neighbours of
"banana" are foods. In an untrained model neighbours are noise -- run the
script before and after training and watch meaning appear:

```bash
python scripts/related_words.py --checkpoint checkpoints/latest.pt \
  --tokenizer tokenizer/tokenizer.json --word king
python scripts/related_words.py --checkpoint checkpoints/latest.pt \
  --tokenizer tokenizer/tokenizer.json --analogy man king woman
```

## Analogies: vector arithmetic

`vec(king) - vec(man) + vec(woman)` lands near `vec(queen)` in classic
word2vec/GloVe spaces, because the man->king direction resembles the
woman->queen direction. It works for some relations (capitals, plurals,
tense) and fails for many others; early results were overstated. Treat
analogy accuracy as a diagnostic, never as proof of understanding. Always
exclude the three input tokens from the neighbour search, or the answer is
usually just `c` again (our implementation does this).

## What embeddings do inside the Transformer

1. Token embedding + RoPE position rotation enter the residual stream.
2. Attention mixes vectors based on query/key similarity -- related tokens
   literally pull each other's representations together.
3. The final hidden vector is dotted with every embedding row (tied LM
   head): the next-token distribution is "which token vectors align with
   where the context vector points".

So "related text generation" and "related words" are the same mechanism at
two levels: static geometry (embeddings) and contextual geometry
(attention + hidden states).

## Practical uses and limits

- **Vocabulary health check:** neighbours of frequent words should be
  sensible; garbage neighbours after long training mean data/tokenizer bugs.
- **Bias check:** embeddings absorb corpus bias. Inspect before shipping.
- **Not a database:** similarity is not truth. "Doctor" near "nurse" does
  not license gendered completions; SFT and evaluation must correct that.
- **BPE caveat:** a word split into pieces has no single vector; our script
  uses the first token and says so. Byte models show byte geometry instead.
