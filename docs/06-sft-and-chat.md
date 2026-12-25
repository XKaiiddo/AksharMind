# 06 · SFT and chat: teaching behaviour and stopping

Pretraining teaches language. SFT (supervised fine-tuning) teaches the
*format*: answer the user, in the user's language, then stop.

## Gate before SFT

Start SFT only when the base model is fluent: flagship val loss below ~3.4
and coherent greedy completions. SFT on a gibberish base teaches gibberish
in chat format.

## Template (byte-identical in training and inference)

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Hello!<|im_end|>
<|im_start|>assistant
Hello! How can I help?<|im_end|>
```

Vary the system prompt during SFT (e.g. 30% absent, 50% short default, 20%
varied) so the model does not depend on one exact string — or bake identity
into SFT with no system prompt at all. Pick one strategy and be consistent.

## SFT data recipe

- Short, filtered instruction/chat data (e.g. smol-smoltalk filtered short,
  ~150k) + your own language data (Hinglish dialogues 15–30k if relevant).
- Grammar/editing examples (~15k), grounded QA with abstention (~10k),
  arithmetic/code procedures (~10k).
- Greetings matter: 50+ varied responses per greeting type, multi-turn
  follow-ups, language mirroring (user writes Hinglish → reply Hinglish).
- Every example complete: terminal punctuation + `<|im_end|>`. Length
  buckets: short ≤60 tokens, medium 60–180, long 180–450.

## Training settings

Loss on assistant tokens + `<|im_end|>` only (this repo masks prompts with
-100). Sequence 1,024, batch ~128 examples (accumulate if needed), LR 2e-4
cosine with 3% warmup, ~2 epochs. Drop over-long examples; **never
right-truncate** — truncation teaches half-replies.

## The five "stuck / half reply" bugs

1. **Token-cap truncation** — `max_new_tokens` ran out. Log finish reason;
   a `length` finish is truncated even if it looks complete.
2. **Premature stop** — SFT answers were incomplete or stop token overtrained.
3. **Repetition loop** — greedy/low-temp decoding; use temp 0.7, top-p 0.9,
   repetition penalty ~1.05, and a loop detector.
4. **Streaming freeze** — flush tokens; use an incremental detokenizer that
   emits only stable UTF-8 (multi-byte characters arrive in pieces).
5. **Context overflow** — hard-account tokens; summarise history; never
   exceed `max_seq_len` positions.

## After SFT (optional, in order)

- **DPO/ORPO** preference tuning on 10–20k pairs (chosen <200 tokens,
  LR ~1e-6, beta 0.5). Include completeness and style-appropriateness pairs.
  Monitor chosen log-probability; DPO can quietly degrade the model.
- **Retrieval (RAG)** for facts/current info: gated retrieval with citations
  and abstention. A 100M model's weights hold ~24 MB of knowledge; retrieval
  is how it answers beyond that honestly.
- **Tools** for exactness: calculator, date/time, unit conversion, sandboxed
  code. Four reliable tools beat forty unreliable ones.
- RL/GRPO only once the model sometimes succeeds at verifiable tasks.
