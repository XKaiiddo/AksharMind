# 02 · Tokenizer: the permanent decision

A tokenizer turns text into integer IDs. The model never sees letters or
words — only IDs. Change the tokenizer after pretraining and every embedding
row points at the wrong token: you must retrain. Decide once, decide well.

## Recommendation

**Train your own byte-level BPE** with the Hugging Face `tokenizers` library
(`scripts/train_tokenizer.py`). Byte-level means every possible byte is in
the vocabulary, so nothing is ever out-of-vocabulary — Hindi, Hinglish, code,
emoji and typos all encode, just at different efficiencies.

| Option | When to use it | Trade-off |
|---|---|---|
| **Own byte-level BPE (recommended)** | Any real model | You must train + validate it |
| Byte tokenizer (in this repo) | Learning, smoke tests, tiny models | ~4x longer sequences than BPE for English |
| GPT-2 / tiktoken vocab | Baseline experiments only | Vocabulary is not yours; English-centric |
| SentencePiece Unigram | Strong multilingual focus | Different pipeline; test fertility carefully |
| Character tokenizer | Teaching demos | Very long sequences, weak semantics per token |

## Vocabulary size

- Tiny models (<10M params): byte tokenizer or 4k–8k BPE. A 32k vocab would
  eat most of your parameters in the embedding table.
- Small models (~40M): 8k–16k.
- Flagship ~100M: **32,768**. Embedding = 32,768 × 576 ≈ 18.9M params
  (~19% of the model). Bigger vocab shortens sequences but starves the
  Transformer layers; smaller vocab does the opposite.
- ~500M: 32k–49k is reasonable.

Vocab must be a power-of-two-friendly number is a myth; 32,768 is chosen
because IDs fit in `uint16` and the embedding size is sane, not magic.

## Training corpus for the tokenizer

Use text that matches your pretraining mix: same languages, similar shares
of prose/code/maths, with minority languages **oversampled** so their common
words earn merges. A tokenizer trained only on English will split Hindi words
into many pieces (low fertility = wasted context and compute).

Healthy fertility (characters per token, `fertility()` in the code):
English ≈ 4, Roman Hinglish ≈ 3.5, Devanagari ≈ 2–3.

## Special tokens: define before pretraining

This repo reserves: `<|pad|> <|bos|> <|eos|> <|im_start|> <|im_end|>
<|system|> <|user|> <|assistant|>`.

Rules:
- `pad` ≠ `eos`. Padding with EOS teaches the model to stop randomly.
- Special tokens must **appear in training data** (at minimum in the final
  annealing/SFT phase). A stop token never seen in context will not stop.
- User text must never be parsed for special tokens. In this repo,
  `encode()` treats them as literal text; only `encode_with_specials()`
  (templates) parses them. This prevents prompt-injection via fake turns.
- Normalisation: NFC only. Never lowercase or strip accents — case and
  accents carry meaning.

## Acceptance tests (run before pretraining)

1. Exact roundtrip: `decode(encode(text)) == text` for English, Hindi,
   Hinglish, code, emoji, and text with repeated spaces/newlines.
2. Fertility per language within the healthy ranges above.
3. Common words in each language are single tokens (inspect a few).
4. Actual vocab size equals config `vocab_size`. If BPE could not fill the
   requested vocab (corpus too small/repetitive), fix the config to the
   actual size — never train with a mismatch.
