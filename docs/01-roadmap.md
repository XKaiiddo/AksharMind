# 01 · Roadmap: what "from scratch" really means

Building a language model from scratch means **the weights start random**.
Whatever the model knows afterwards came from data you chose and compute you
paid for. It does *not* mean inventing a new architecture, and it does not
mean writing every library yourself.

## What is yours, what is borrowed

| Piece | Yours | Borrowed (and that's fine) |
|---|---|---|
| Weights | ✅ random init, trained by you | — |
| Tokenizer | ✅ trained on your corpus | the BPE algorithm + `tokenizers` library |
| Data mixture | ✅ your selection, cleaning, licences | public datasets you license-check |
| Architecture | your config choices | Transformer, RoPE, GQA, SwiGLU (published ideas) |
| Training code | this repo, readable and tested | PyTorch, CUDA, SDPA kernels |
| Chat behaviour | your SFT data and template | the SFT/DPO methods |

Honesty rule: if any row moves from "yours" to "borrowed" (for example you
start from someone's checkpoint), say so in your model card. Fine-tuning is
respectable work; calling a fine-tune "from scratch" is not.

## The pipeline, in order

1. **Decide the goal and budget first.** Language(s), model size, token
   budget, hardware. These four numbers decide everything else.
2. **Tokenizer** ([02](02-tokenizer.md)) — permanent decision, train it on
   text that looks like your training data.
3. **Data** ([03](03-data.md)) — the highest-leverage work. Quality,
   diversity, deduplication, licences, held-out validation.
4. **Architecture** ([04](04-architecture.md)) — modern decoder-only
   Transformer; pick a config that matches your token budget.
5. **Pretraining** ([05](05-pretraining.md)) — next-token prediction,
   checkpoints, resume, honest loss gates.
6. **SFT** ([06](06-sft-and-chat.md)) — teach chat format and stopping.
7. **Evaluation** ([07](07-evaluation.md)) — validation loss *and* reading
   greedy samples *and* task tests. Never only one number.
8. **Deployment** ([08](08-deployment.md)) — KV cache, sampling defaults,
   finish reasons, quantisation options, model card.

## Choose your scale honestly

| Track | Params | Tokens | Hardware | What you get |
|---|---:|---:|---|---|
| Toy (byte) | 4.5M | ~1–10M | any CPU | Pipeline proof, English-like fragments |
| Small | 39.6M | 0.5–2B | 1 GPU, days | Coherent short text, weak facts |
| Flagship | 98.5M | 10B min, 20B strong | 1 strong GPU, ~1–2 days+ | Fluent grammar, basic chat after SFT |
| Large | 484.5M | 10B+ | serious GPU time | Better knowledge/reasoning, still small |

Reference point: SmolLM2-135M was trained on **2 trillion tokens** on 64 H100
GPUs. A 100M model trained on 30M tokens is not "SmolLM quality" — it is a
baby model, and that is fine as long as you label it honestly.

## Levels of a growing model

- **Baby** — common words, broken grammar, unrelated answers.
- **Boyz** — full sentences, basic grammar, sometimes on-topic.
- **Men** — coherent paragraphs, common facts, simple unseen questions.
- **God** — multi-step reasoning, professional English, knows what it
  doesn't know.
- **God Hacker Legend** — the final form: proper chat, coding help, tools,
  fast local inference. (A name for the goal, not real hacking.)

Most from-scratch projects live between Baby and Men. Progress is measured
in tokens of good data, not in architecture tricks.
