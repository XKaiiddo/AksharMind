# 11. Next-Token Prediction: How AI Actually Guesses the Next Word

This is the heart of every language model. Understand this page and you
understand what training, generation, grammar and hallucination really are.

## The one job

Given tokens so far, predict a probability for **every** token in the
vocabulary as the next one:

```text
"The capital of France is"  ->  Paris 62%, the 8%, a 5%, London 3%, ...
```

The model never outputs a word directly. It outputs **logits** (one raw
score per vocabulary token), and **softmax** converts them to probabilities:

```text
p_i = exp(z_i) / sum_j exp(z_j)
```

A logit 1 higher than another means ~2.7x (e) more probable. Probabilities
always sum to 1. There is no "I don't know" token unless you train one in
through SFT abstention data.

## Training: cross-entropy at every position

Training text is its own answer key. For "The cat sits", one forward pass
trains every position at once (the causal mask stops each position seeing
its answer):

| Position sees | Must predict |
|---|---|
| The | cat |
| The cat | sits |
| The cat sits | . |

Loss at each position is `-ln(p)` where `p` is the probability given to the
token that actually came next. Confident and right (`p=0.9`) costs 0.105.
Confident and wrong (`p=0.01`) costs 4.6. Gradient descent nudges all
parameters so real continuations become more probable. That single pressure,
applied billions of times, is what creates grammar, facts and style inside
the weights. Step-0 loss is `ln(vocab)` because an untrained model guesses
uniformly: for vocab 32,768 that is 10.40.

## Generation: choosing from the distribution

Generation repeats: predict distribution -> choose one token -> append ->
predict again. The choosing step is **decoding**, and it is yours to control:

| Setting | Effect | Use |
|---|---|---|
| Greedy (temperature 0) | Always argmax | Facts, code, evaluation; can loop |
| Temperature 0.7 | `softmax(logits / 0.7)` sharpens | Chat default |
| Temperature > 1 | Flattens toward uniform | More random, more nonsense |
| Top-k | Sample only from k best | Cuts the absurd tail |
| Top-p (nucleus) | Smallest set summing to p | Adaptive tail cut |
| Min-p | Keep tokens >= min_p x top probability | Confidence-adaptive cut |
| Repetition penalty | Discount already-seen tokens | Breaks loops |

Worked example, logits for `mat=3, rug=1, floor=0` after "the cat sat on the":

| Temperature | mat | rug | floor |
|---:|---:|---:|---:|
| 0.5 | 0.97 | 0.03 | 0.00 |
| 1.0 | 0.84 | 0.11 | 0.04 |
| 2.0 | 0.51 | 0.31 | 0.19 |

Same model, same knowledge -- temperature only changes how adventurous the
choice is. **Random-looking output is usually decoding, not the model
"thinking randomly".**

## Entropy: measuring guessing

Entropy `H = -sum(p * log2 p)` bits measures uncertainty. Near 0 bits the
model is sure (after "The capital of France is" in a trained model). Near
`log2(vocab)` bits it is uniform guessing (untrained model, or a genuinely
open-ended prompt). Watch entropy fall as training progresses:

```bash
python scripts/predict_next.py --checkpoint checkpoints/latest.pt \
  --tokenizer byte --prompt "The capital of France is"
```

## Why related text appears, and why random words appear

Related continuations appear because training text made them probable in
similar contexts; attention carries the topic forward. Random/unrelated
words appear when: the model is undertrained (flat distribution), temperature
is too high, context was cropped, or the prompt is unlike training data.
Fixes in order: more/better tokens, lower temperature, top-p/min-p,
repetition penalty, longer context, SFT. Never fix by hardcoding answers.

## Hallucination, honestly

The model predicts *plausible* text, not *true* text. A fluent wrong answer
is a high-probability continuation that happens to be false. Mitigations:
grounded SFT with abstention ("I don't know"), RAG for facts, tools for
arithmetic/dates, lower temperature for factual tasks, and evaluation that
rewards saying less when unsure. No setting makes a 100M model a database.

## Try it

1. Train the tiny model (README quickstart).
2. Run `predict_next.py` on prompts inside and outside the sample text.
3. Compare entropy and top candidates. That gap *is* generalisation,
   measured instead of claimed.
