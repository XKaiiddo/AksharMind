<div align="center">

![AksharMind](assets/banner.svg)

# AksharMind

### Build Your Own Model From Scratch

### Tokenizer → Data → Transformer → Pretraining → SFT → Evaluation → Deployment

**Random weights. Your data. Your tokenizer. Honest numbers.**

[![CI](https://github.com/XKaiiddo/aksharmind/actions/workflows/ci.yml/badge.svg)](https://github.com/XKaiiddo/aksharmind/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![GitHub stars](https://img.shields.io/github/stars/XKaiiddo/aksharmind?style=social)](https://github.com/XKaiiddo/aksharmind/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/XKaiiddo/aksharmind?style=social)](https://github.com/XKaiiddo/aksharmind/forks)

🇮🇳 **Made in India** · Built in public · No pretrained weights anywhere

[Quickstart](#-quickstart-5-minutes) · [Configs](#-model-configs-exact-parameter-counts) · [Tokenizer](#-tokenizer-recommendation) · [Data](#-data-the-real-work) · [Pretraining](#-pretraining) · [SFT](#-sft-teach-it-to-chat) · [Do / Don't](#-do--dont) · [Docs](#-documentation-a-to-z) · [FAQ](#-faq)

</div>

---

## What is this?

A complete, readable, **tested** path to building your own language model from
scratch — the same modern architecture family as Llama / Qwen / SmolLM-class
models (RMSNorm, RoPE, Grouped-Query Attention, SwiGLU, QK-Norm, tied
embeddings, KV cache), with the full pipeline around it:

- 🧩 **Your own tokenizer** — byte-level BPE trained on your corpus, plus a
  zero-dependency byte tokenizer for learning and smoke tests.
- 🗂️ **Data pipeline** — document-level train/val split (no leakage),
  EOS-packed token binaries, memory-mapped loading, provenance metadata.
- 🧠 **Modern Transformer** — written to be read, with exact parameter counts.
- 🏋️ **Pretraining** — warmup + cosine LR, gradient accumulation, bf16/fp16,
  atomic checkpoints, resume, honest loss gates.
- 💬 **SFT** — chat template, assistant-only loss masking, drop-don't-truncate.
- 📏 **Evaluation** — validation loss/perplexity + greedy samples + task tests.
- 🚀 **Generation** — KV cache, temperature/top-k/top-p, repetition penalty,
  explicit `stop` vs `length` finish reasons.
- 🔮 **Next-token prediction inspector** — top candidates, probabilities,
  temperature effects and entropy: see exactly how the model guesses.
- 🔤 **Related words** — embedding neighbours and analogies (king-man+woman).
- 📐 **Grammar evaluation** — BLiMP-style minimal pairs per phenomenon,
  including Hinglish, plus multiple-choice loglikelihood scoring.
- 🎛️ **Advanced training** — LoRA, DPO, MoE (total vs active params),
  RoPE scaling, compute planner, data cleaning/dedupe.
- 🛠️ **Tools + API** — safe calculator/date/units tool calling and a
  stdlib-only OpenAI-compatible server.
- ✅ **65 automated tests** — causal masking, KV-cache equivalence, SFT
  masking, tokenizer roundtrips (English/Hindi/Hinglish/code/emoji),
  overfit-one-batch, checkpoint roundtrip, exact parameter formula,
  LoRA merge, DPO loss, MoE routing, tool safety, dedupe.

> **What "from scratch" means here:** weights start random. Whatever the
> model knows afterwards came from data you chose and compute you paid for.
> Using PyTorch and published architecture ideas is normal engineering.
> Loading someone else's pretrained weights is fine-tuning — respectable,
> but a different thing. This repo never does that, and your model card
> should always say which one you did.

## ⚠️ Honest expectations (read this first)

Small models are wonderful and limited. Both things are true:

| Reality | Number |
|---|---|
| Flagship size | **98,531,904 parameters** (exact, test-verified) |
| Knowledge a 100M model can store | ~24 MB equivalent — grammar yes, encyclopedia no |
| Tokens for a *proper* flagship | **10B minimum, 20B strong** |
| SmolLM2-135M reference | Trained on **2 trillion tokens**, 64× H100 |
| 30M tokens gets you | Baby level: fragments, broken grammar |
| Beating GPT/Claude-class models | **No.** Fluent, fast, private, cheap, *yours* — that's the win |

If a repo promises GPT quality from a weekend run, it is lying to you.
This one shows you the real ladder and how to climb it.

**Model levels:** Baby (fragments) → Boyz (full sentences) → Men (coherent
paragraphs, simple unseen questions) → God (reasoning, professional English,
knows its limits) → God Hacker Legend (proper chat, coding help, tools, fast
local inference — a name for the goal, not real hacking).

---

## 🚀 Quickstart (5 minutes)

### 1. Clone and install

```bash
git clone https://github.com/XKaiiddo/aksharmind.git
cd aksharmind
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# CPU-only PyTorch (works everywhere):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy "tokenizers>=0.15,<1.0"

# NVIDIA GPU? Install the CUDA build for your system from https://pytorch.org
# instead of the CPU line above, then:  pip install -r requirements.txt
```

### 2. Prepare data

```bash
python scripts/prepare_data.py \
  --files examples/sample_text.txt \
  --tokenizer byte \
  --out-dir data/tiny
```

### 3. Train a tiny 4.5M model from random weights

```bash
python scripts/train.py \
  --config configs/tiny-byte.json \
  --data-dir data/tiny \
  --max-steps 50 --batch-size 4 --seq-len 128 \
  --out checkpoints/latest.pt
```

Watch the loss fall from ~5.58 (= ln(264), pure random) downward. On a
throttled cloud CPU our verified smoke run went 5.64 → 2.49 train loss in
50 steps; your hardware will differ, and this tiny repeated corpus is a
pipeline proof, not a quality claim.

### 4. Generate

```bash
python scripts/generate.py \
  --checkpoint checkpoints/latest.pt \
  --tokenizer byte \
  --prompt "Hello" --max-new-tokens 40 --temperature 0.7 --seed 42
```

Honest sample after only 50 tiny steps (Baby level — this is expected):

```text
n wond thos ilet wo ler tin thelade me a
[finish_reason=length | 40 tokens | ...]
```

English-like fragments. More good tokens = better grammar. There is no
shortcut around that sentence, and anyone selling one is selling something.

### 5. Teach chat format (SFT) and evaluate

```bash
python scripts/sft.py \
  --checkpoint checkpoints/latest.pt \
  --data examples/sft_example.jsonl \
  --tokenizer byte \
  --out checkpoints/sft.pt --epochs 2 --batch-size 4 --seq-len 256

python scripts/generate.py \
  --checkpoint checkpoints/sft.pt \
  --tokenizer byte --chat \
  --prompt "Hello!" --max-new-tokens 40

python scripts/evaluate.py \
  --checkpoint checkpoints/latest.pt \
  --tokenizer byte --data-dir data/tiny --seq-len 128
```

### 6. Run the tests

```bash
pip install pytest
python -m pytest -q        # 35 passed
```

Prefer notebooks? Open [`notebooks/colab-quickstart.ipynb`](notebooks/colab-quickstart.ipynb)
in Google Colab and run top to bottom.

---

## 🧭 The full pipeline

```mermaid
flowchart LR
    A[Decide goal<br/>language · size · tokens · hardware] --> B[Train tokenizer<br/>own byte-level BPE]
    B --> C[Build data<br/>licensed · deduped · split by document]
    C --> D[Pretrain<br/>next-token prediction]
    D --> E{Val loss gate<br/>+ greedy samples}
    E -->|not fluent yet| D
    E -->|fluent| F[SFT<br/>chat format + stopping]
    F --> G[Evaluate<br/>loss + samples + tasks]
    G --> H[Deploy<br/>KV cache · sampling · model card]
    H --> I[Optional: DPO · RAG · tools]
```

Every stage has a deep-dive doc: [docs/](docs/) numbered 01–10, plus
[FAQ](docs/faq.md) and [glossary](docs/glossary.md).

---

## 📐 Model configs (exact parameter counts)

| Config | Parameters | Vocab | Hidden | Layers | Q/KV heads | Context | Use it for |
|---|---:|---:|---:|---:|---|---:|---|
| [`tiny-byte.json`](configs/tiny-byte.json) | 4,494,976 | 264 | 256 | 6 | 8/4 | 512 | Learning, CPU smoke tests |
| [`small-40m.json`](configs/small-40m.json) | 39,598,080 | 8,192 | 512 | 12 | 8/4 | 1,024 | First real GPU run |
| [`flagship-100m.json`](configs/flagship-100m.json) | **98,531,904** | 32,768 | 576 | 24 | 9/3 | 2,048 | The main event: 10–20B tokens |
| [`flagship-moe.json`](configs/flagship-moe.json) | 156,979,776 total / 98,587,200 active | 32,768 | 576 | 24 | 9/3 | 2,048 | MoE top-2 of 4 experts |
| [`large-485m.json`](configs/large-485m.json) | 484,521,472 | 49,152 | 1,024 | 36 | 16/4 | 1,024 | Serious GPU budget |

Verify any config yourself — formula, weight size, KV cache, token budget:

```bash
python scripts/count_params.py configs/flagship-100m.json
```

```text
parameters        : 98,531,904  (~98.5M)
weights bf16      : 197.1 MB
KV cache / token  : 18.0 KiB (bf16), 37.7 MB at full 2048 context
Chinchilla tokens : ~1.97B (20 tokens/parameter)
```

![Architecture](assets/architecture.svg)

Architecture choices, each explained in [docs/04-architecture.md](docs/04-architecture.md):
pre-RMSNorm · RoPE (θ=100,000) · GQA · QK-Norm · SwiGLU · no biases ·
tied embeddings · dropout 0.0 · residual-scaled init · SDPA attention ·
KV-cache generation (test-proven equal to uncached logits).

---

## 🧩 Tokenizer recommendation

**Train your own byte-level BPE.** It is a permanent decision: change the
tokenizer after pretraining and you must retrain.

```bash
python scripts/train_tokenizer.py \
  --files your-corpus.txt \
  --vocab-size 32768 \
  --out tokenizer/tokenizer.json
```

| Option | Verdict |
|---|---|
| **Own byte-level BPE** | ✅ Recommended for any real model |
| Byte tokenizer (built in) | ✅ Learning / tiny models; ~4× longer sequences |
| GPT-2 / tiktoken vocab | ⚠️ Baseline only; vocabulary isn't yours |
| SentencePiece Unigram | ⚠️ Valid multilingual alternative; test fertility |
| Character tokenizer | ❌ Teaching demos only |

Rules that prevent public embarrassment:

- Vocab size by scale: byte/4–8k tiny · 8–16k small · **32,768 flagship** ·
  32–49k large. Embedding share above ~30% of params means shrink the vocab.
- Train the tokenizer on text matching your pretraining mix; oversample
  minority languages (Hindi/Hinglish) so their words earn merges.
- Healthy fertility (chars/token): English ≈ 4, Roman Hinglish ≈ 3.5,
  Devanagari ≈ 2–3. Far below = wrong training mix.
- Special tokens (`<|pad|> <|bos|> <|eos|> <|im_start|> <|im_end|>` …)
  defined **before** pretraining and present in training data, or stopping
  will not work. `pad ≠ eos`, always.
- NFC normalisation only. Never lowercase or strip accents.
- Acceptance: exact roundtrip for English/Hindi/Hinglish/code/emoji, and
  config `vocab_size` == actual tokenizer vocab. No exceptions.

Full guide: [docs/02-tokenizer.md](docs/02-tokenizer.md).

---

## 🗂️ Data: the real work

Architecture is ~10% of the result. Data is the rest.

**Token budgets:** Chinchilla ≈ 20 tokens/parameter; small models meant to
be *used* are overtrained far past that (flagship: 10B minimum-proper, 20B
strong). For 20B, stream more unique data — quality slices tolerate ~4
epochs, then returns decay.

**Recommended sources** (verify each licence yourself, every time):

| Source | Role | Licence note |
|---|---|---|
| FineWeb-Edu dedup (in SmolLM-Corpus) | Educational web backbone | ODC-BY 1.0 + Common Crawl terms |
| DCLM-Baseline | Filtered web diversity | CC-BY-4.0 (check card) |
| Cosmopedia v2 | Synthetic textbooks | ODC-BY 1.0; synthetic ≠ truth |
| Stack-Edu / permissive code | Code ability | Per-file; permissive only |
| FineMath | Maths | ODC-BY 1.0 |
| Wikipedia | Clean facts | CC BY-SA (share-alike!) |
| Your Hinglish/dialogue | Language + style | Yours; fluent-reviewed |

Example 10B mixture: FineWeb-Edu-dedup 56% · DCLM 11% · Cosmopedia 10% ·
Stack-Edu 11% · FineMath 4% · Hindi 3% · Hinglish/dialogue 4% ·
grammar+reasoning synthetic 1%. Main phase web-heavy; final annealing
quality-heavy with context extension. Never double-count FineWeb-Edu
(SmolLM-Corpus already contains it).

**Hygiene:** dedupe · filter boilerplate/spam · language-filter · split by
document · EOS-pack (no padding) · read 10 decoded docs by eye · strip
PII/secrets · keep benchmarks out of training · record source+licence+share
in `metadata.json`.

Grammar comes from good text at scale + targeted synthetic documents inside
natural text. Generalisation comes from diversity, paraphrases and
abstention training — **never hardcode answers**; that's copy-paste, not
intelligence. Full guide: [docs/03-data.md](docs/03-data.md).

---

## 🏋️ Pretraining

```bash
python scripts/train.py \
  --config configs/flagship-100m.json \
  --data-dir data/main \
  --max-steps 19073 --batch-size 16 --grad-accum 16 --seq-len 2048 \
  --peak-lr 1e-3 --min-lr 1e-4 --warmup-steps 400 \
  --eval-every 500 --save-every 1000 \
  --out checkpoints/latest.pt
# Resume after any disconnect:
python scripts/train.py ... --resume checkpoints/latest.pt
```

- **Recipe:** global batch ~0.5M tokens/step · peak LR 1e-3 (scale with
  batch) · cosine decay planned against the *real* token budget · AdamW
  (0.9, 0.95) · weight decay 0.1 on matrices only · clip 1.0 · bf16.
- **Never copy frontier recipes:** LR 2e-4 undertrains 100M badly;
  SmolLM2's 3e-3 came with a 2M-token batch.
- **Loss gates** (same tokenizer + val set only): step 0 ≈ ln(vocab)=10.40 ·
  100M tokens ~5–6 · 500M ~4.2–4.8 · 2B ~3.6–4.0 · 10B ~3.2–3.4.
- **Debug in this order:** overfit one batch → step-0 loss → label shift →
  causal mask → tokenizer identity → padding → LR curve → decoded samples →
  greedy decode. ([docs/05-pretraining.md](docs/05-pretraining.md),
  [docs/09-troubleshooting.md](docs/09-troubleshooting.md))
- **Measure your tok/s before promising a finish time.** Real example:
  485M on a free Colab T4 ≈ 2,380 tok/s, so 900×32,768-token steps ≈ 3.5 h.
  Free Colab disconnects — checkpoint to Drive, verify the resume print.

---

## 💬 SFT: teach it to chat

Gate: base model fluent first (flagship val loss < ~3.4 + coherent greedy
samples). SFT on gibberish teaches gibberish in chat format.

```bash
python scripts/sft.py \
  --checkpoint checkpoints/latest.pt \
  --data your-sft.jsonl \
  --tokenizer tokenizer/tokenizer.json \
  --out checkpoints/sft.pt --epochs 2
```

- Template byte-identical in training and inference; loss on assistant
  tokens + `<|im_end|>` only; drop over-long examples, **never truncate**
  (truncation teaches half-replies).
- Data: short filtered chat (~150k) + your language dialogues + grammar/
  editing + grounded QA with abstention + arithmetic/code procedures.
  Greetings need 50+ varied responses and language mirroring.
- Settings: seq 1,024 · LR 2e-4 cosine, 3% warmup · ~2 epochs.
- Then, in order: DPO/ORPO preferences → RAG for facts/current info →
  tools (calculator/date/units/code) for exactness → RL only with
  verifiable rewards. ([docs/06-sft-and-chat.md](docs/06-sft-and-chat.md))

## 📏 Evaluation

Three layers, always together: **validation loss** (same tokenizer/val set),
**greedy samples you actually read**, **task tests** (grammar pairs, stop
behaviour, paraphrase, abstention). Expected at 10B tokens (estimates):
HellaSwag ~30–38% · ARC-Easy ~45–55% · MMLU ~25–30% · GSM8K ~0–3% direct.
Far above that? Suspect contamination before celebrating.
([docs/07-evaluation.md](docs/07-evaluation.md))

## 🚀 Deployment

KV cache (flagship 18 KiB/token bf16) · sampling temp 0.7 / top-p 0.9 /
repetition penalty ~1.05 · always surface `stop` vs `length` finish reason ·
hard context accounting · weights ~197 MB bf16 / ~99 MB int8 / ~55 MB int4 ·
publish a full model card (data, licences, tokens, hardware, evals, limits,
from-scratch vs fine-tune label). ([docs/08-deployment.md](docs/08-deployment.md))

---

## 🔮 How does AI predict the next word?

It does not "know" the next word. It outputs one score (**logit**) per
vocabulary token; **softmax** turns scores into probabilities; training
(**cross-entropy**, `-ln p`) pushes probability toward the token that
actually came next, at every position, billions of times. Generation
chooses from that distribution: greedy = argmax, temperature sharpens or
flattens, top-k/top-p/min-p cut the tail. Random-looking words usually mean
an undertrained model (flat distribution, high **entropy**) or temperature
too high -- not the model "thinking randomly".

```bash
python scripts/predict_next.py --checkpoint checkpoints/latest.pt \
  --tokenizer byte --prompt "The capital of France is"
python scripts/related_words.py --checkpoint checkpoints/latest.pt \
  --tokenizer byte --word king
python scripts/grammar_eval.py --checkpoint checkpoints/latest.pt \
  --tokenizer byte --pairs examples/grammar_pairs.jsonl \
  --mc examples/multiple_choice.jsonl
```

Grammar improves from educational text at scale + contrast/editing SFT,
and is **proven** with BLiMP-style minimal pairs (grammatical vs
ungrammatical, chance 50%), tracked per phenomenon including Hinglish.
Related words come from embedding geometry: cosine similarity neighbours
and analogies like king - man + woman ~ queen, measured on your model.
Full deep-dives: [next-token prediction](docs/11-next-token-prediction.md) ·
[embeddings](docs/12-embeddings-related-words.md) ·
[grammar](docs/13-grammar-improvement.md).

## 🎛️ Advanced: LoRA, DPO, MoE, tools, API

```bash
python scripts/clean_data.py --files raw.txt --out cleaned.txt
python scripts/compute_plan.py --config configs/flagship-100m.json \
  --tokens 10000000000 --tokens-per-second 25000 --price-per-hour 0.5
python scripts/train_lora.py --checkpoint checkpoints/sft.pt \
  --data examples/sft_example.jsonl --tokenizer byte --out checkpoints/lora.pt
python scripts/train_dpo.py --checkpoint checkpoints/sft.pt \
  --data examples/preference_example.jsonl --tokenizer byte --out checkpoints/dpo.pt
python scripts/serve_api.py --checkpoint checkpoints/sft.pt --tokenizer byte
python scripts/export_model.py --checkpoint checkpoints/sft.pt \
  --tokenizer byte --out exported/aksharmind --name AksharMind
```

Inspired by [MiniMind](https://github.com/jingyaogong/minimind) and aiming
for wider coverage plus proof: prediction/embedding/grammar inspectors,
56 tests, Hinglish path, honest-claims discipline. Honest side-by-side:
[docs/16-minimind-comparison.md](docs/16-minimind-comparison.md).


## 🤖 Paper-powered expansion: OpenVLA (v0.3.0)

We studied **OpenVLA** (Kim et al., arXiv:2406.09246) end to end — a 7B
vision-language-action model that beat the closed 55B RT-2-X by +16.5%
success — and reimplemented every transferable recipe from scratch:

- **Actions as tokens:** continuous outputs binned into 256 quantile bins
  (q01–q99), mapped onto the last 256 vocab ids, loss on action tokens
  only → `action_tokens.py`, demo: `python scripts/action_token_demo.py`
- **Vision front-end:** dual-encoder channel fusion (SigLIP+DINOv2 style)
  + 2-layer MLP projector → `vision.py`
- **Data mixtures:** weighted sampling, no-op/failed-demo cleaning —
  diversity was worth ~30 success points in their ablation → `data_mixture.py`
- **Fine-tuning:** full vs frozen vs sandwich vs LoRA r=32 (matched full
  FT training 1.4% of params) → `finetune_strategies.py`
- **Quantization:** int4 matched bf16 quality at <½ memory (7.0 vs
  16.8 GB) → `quantization.py`
- Plus scaling laws, sampling, IPO/KTO/PPO/GRPO, speculative decoding,
  ZeRO/FSDP formulas, Muon, sliding-window/ALiBi/MLA, stability tools
  and honest-eval metrics — each with tests (65 total).

Full extraction with every formula and number:
[docs/19-openvla-paper.md](docs/19-openvla-paper.md) ·
[docs/28-formula-cheatsheet.md](docs/28-formula-cheatsheet.md)

## 📐 Calculations & predictions: 50M → 10B

**"Itna parameter wala model, kitna dataset lagega?"** — answered with
formulas, not guesses. Optimal tokens ≈ 20 × parameters (Chinchilla),
plus FLOPs, GPU-hours, memory, cost, predicted loss/perplexity and
honest capability prediction for every size. Calculator:
`python scripts/plan_model.py --ladder`

![AksharMind size ladder 50M to 10B](assets/size-ladder.svg)

![Scaling curves](assets/scaling-curves.svg)

- 100M flagship: 1.97B tokens (~7.9 GB text), 1.17e18 FLOPs, ~3 A100-hours
  at 35% MFU, predicted loss 3.55 — ⭐⭐⭐ Recommended for free Colab,
  ✖ Bad as a general chatbot.
- 7B: 141.6B tokens (~566 GB text), 6.02e21 FLOPs, ~15,302 A100-hours,
  predicted loss 2.19 — ⭐⭐ Very Good chatbot, ✖ Bad for free Colab/phone.

Every formula written out + worked examples:
[docs/29-calculations-and-predictions.md](docs/29-calculations-and-predictions.md) ·
Ratings for every choice (Recommended / Very Good / Good / Bad, with criteria):
[docs/30-ratings-guide.md](docs/30-ratings-guide.md) ·
Full attribution for every paper/project/tool used:
[CREDITS.md](CREDITS.md)


## ✅ Do / ❌ Don't

| ✅ Do | ❌ Don't |
|---|---|
| Start tiny, prove pipeline, scale one variable at a time | Load pretrained weights and call it "from scratch" |
| Train your own tokenizer; validate roundtrip + fertility | Claim "first / best / GPT-level" without proof |
| Split val by document; dedupe; record licences | Hardcode answers and call it intelligence |
| Atomic checkpoints with optimiser + step | Train on leaked/private/unlicensed data or secrets |
| Measure tok/s; plan LR against real token budget | Copy frontier LR/batch onto a 100M model |
| Read greedy samples every checkpoint | Right-truncate SFT; pad with EOS; mismatch templates |
| Label estimates and limits in the README | Compare losses across tokenizers/val sets |
| Credit papers and datasets | Cherry-pick one generation as "evaluation" |
| Publish config, recipe, evals, model card | Commit checkpoints, data, `.env`, or tokens to git |
| Be proud, build in public 🇮🇳 | Mock beginners — today's beginner is tomorrow's contributor |

India already has from-scratch LLMs (e.g. Sarvam-1, Param-1) — so don't
claim "India's first". Claim what's true and provable: *your* model, *your*
tokenizer, *your* data, measured honestly. Proof beats noise, everywhere.

Full list: [docs/10-do-and-dont.md](docs/10-do-and-dont.md).

---

## 🗂️ Repository structure

```text
aksharmind/
├── README.md                  # you are here
├── assets/                    # banner, architecture SVG, size-ladder + scaling-curves PNG
├── configs/                   # tiny-byte · small-40m · flagship-100m · flagship-moe · large-485m
├── docs/                      # 01 roadmap → 30 ratings guide, FAQ, glossary
├── examples/                  # sample_text.txt · sft_example.jsonl
├── notebooks/                 # colab-quickstart.ipynb
├── scripts/
│   ├── count_params.py        # exact params, KV cache, token budget
│   ├── train_tokenizer.py     # your own byte-level BPE + fertility checks
│   ├── prepare_data.py        # documents → train.bin / val.bin + metadata
│   ├── train.py               # pretraining with resume
│   ├── sft.py                 # chat fine-tuning, assistant-only loss
│   ├── generate.py            # KV-cache generation, finish reasons
│   ├── predict_next.py        # next-token probabilities + entropy
│   ├── related_words.py       # embedding neighbours + analogies
│   ├── grammar_eval.py        # minimal pairs + multiple choice
│   ├── clean_data.py          # quality filter + exact/near dedupe
│   ├── compute_plan.py        # FLOPs / time / cost from measured tok/s
│   ├── plan_model.py          # 50M→10B calculator: data, memory, prediction
│   ├── make_size_chart.py     # regenerate assets/size-ladder.svg
│   ├── train_lora.py          # LoRA fine-tune + merge
│   ├── train_dpo.py           # DPO preference training
│   ├── serve_api.py           # OpenAI-compatible API (stdlib only)
│   ├── export_model.py        # model folder + model card
│   └── evaluate.py            # val loss/perplexity + greedy samples
├── src/model_from_scratch/
│   ├── config.py              # validated config + exact parameter formula
│   ├── model.py               # RMSNorm · RoPE · GQA · QK-Norm · SwiGLU · KV cache
│   ├── tokenizer.py           # ByteTokenizer + BPETokenizer
│   ├── data.py                # document split · token bins · memmap batches
│   ├── chat.py                # chat template · SFT masking · collate
│   ├── analysis.py            # prediction · entropy · grammar/MC scoring
│   ├── embeddings.py          # cosine neighbours · analogies
│   ├── lora.py                # LoRA from scratch + merge
│   ├── preference.py          # DPO loss
│   ├── tools.py               # safe tool calling (calculator/date/units)
│   ├── data_clean.py          # dedupe + quality filters
│   ├── compute.py             # FLOPs / time / cost planning
│   ├── action_tokens.py       # OpenVLA quantile action binning + masked loss
│   ├── vision.py              # patch embed · dual-encoder fusion · projector
│   ├── data_mixture.py        # mixture weights · no-op/failed-demo filters
│   ├── finetune_strategies.py # full / frozen / sandwich / last-layer policies
│   ├── quantization.py        # int8/int4 groupwise + memory formulas
│   ├── scaling.py             # Chinchilla loss · compute-optimal · MFU
│   ├── planning.py            # size ladder · dataset/GPU/memory/cost calculator
│   ├── sampling.py            # temperature · top-k/p · min-p · rep. penalty
│   ├── rl.py                  # IPO · KTO · PPO clip · GRPO advantages
│   ├── inference.py           # KV-cache math · speculative decoding · batching
│   ├── distributed.py         # ZeRO/FSDP memory · all-reduce · pipeline bubble
│   ├── stability.py           # z-loss · softcap · spike detector · WSD schedule
│   ├── metrics.py             # success ± stderr · pass@k · ECE · bootstrap CI
│   ├── optimizers.py          # Muon + Muon/AdamW hybrid split
│   ├── attention_variants.py  # sliding window · ALiBi · MLA KV compression
│   └── train_utils.py         # LR schedule · AdamW groups · checkpoints
└── tests/                     # 65 tests: masking, cache, SFT, quantization, scaling, planning…
```

## 📚 Documentation A to Z

1. [Roadmap: what "from scratch" really means](docs/01-roadmap.md)
2. [Tokenizer: the permanent decision](docs/02-tokenizer.md)
3. [Data: where quality actually comes from](docs/03-data.md)
4. [Architecture: a modern decoder, explained](docs/04-architecture.md)
5. [Pretraining: recipe, gates, debugging order](docs/05-pretraining.md)
6. [SFT and chat: behaviour and stopping](docs/06-sft-and-chat.md)
7. [Evaluation: numbers you can defend](docs/07-evaluation.md)
8. [Deployment: serving a small model well](docs/08-deployment.md)
9. [Troubleshooting: symptom → cause → fix](docs/09-troubleshooting.md)
10. [Do / Don't: protecting your reputation](docs/10-do-and-dont.md)
11. [Next-token prediction: how AI guesses the next word](docs/11-next-token-prediction.md)
12. [Embeddings: related words and analogies](docs/12-embeddings-related-words.md)
13. [Grammar improvement and minimal-pair proof](docs/13-grammar-improvement.md)
14. [Advanced training: LoRA, DPO, MoE, long context](docs/14-advanced-training.md)
15. [Tools, API serving and deployment](docs/15-tools-api-serving.md)
16. [Inspired by MiniMind: honest comparison](docs/16-minimind-comparison.md)
17. [Safety and red-teaming](docs/17-safety-and-red-teaming.md)
18. [Experiments and reproducibility](docs/18-experiments-and-reproducibility.md)
19. [Paper notes: OpenVLA — every recipe extracted](docs/19-openvla-paper.md)
20. [Vision-language models and action tokens](docs/20-vision-language-action.md)
21. [Scaling laws and compute planning](docs/21-scaling-laws.md)
22. [Quantization: int8/int4 serving](docs/22-quantization.md)
23. [Inference and serving](docs/23-inference-serving.md)
24. [Distributed training: ZeRO/FSDP formulas](docs/24-distributed-training.md)
25. [Fine-tuning strategies: full, LoRA, sandwich](docs/25-finetuning-strategies.md)
26. [Preference and RL: DPO, IPO, KTO, PPO, GRPO](docs/26-preference-and-rl.md)
27. [Data mixtures and curation](docs/27-data-mixtures.md)
28. [Formula cheatsheet: everything on one page](docs/28-formula-cheatsheet.md)
29. [Calculations & predictions: 50M → 10B](docs/29-calculations-and-predictions.md)
30. [Ratings guide: Recommended / Very Good / Good / Bad](docs/30-ratings-guide.md)
31. [FAQ](docs/faq.md) · [Glossary](docs/glossary.md) · [Changelog](CHANGELOG.md) · [Credits & attribution](CREDITS.md)

## 🤖 What to tell your AI assistant

Copy-paste this when asking an AI to help you use this repo:

```text
I am building a language model from scratch using
github.com/XKaiiddo/aksharmind.
Rules: weights must start random (no pretrained checkpoints), my tokenizer
is trained on my corpus, and every number you give me must be measured or
labelled as an estimate. Before suggesting a training run, calculate exact
parameters, tokens/step, total tokens and expected time from my measured
tokens/second. Debug in this order: overfit one batch, step-0 loss vs
ln(vocab), label shift, causal mask, tokenizer/config vocab match, padding,
LR schedule, decoded data samples, greedy generations. Never hardcode
answers into the model. Tell me plainly when my token budget cannot support
the quality I am asking for.
```

## ❓ FAQ

**Is it from scratch if I use PyTorch and published ideas?** Yes — random
weights + your data is the line. **Which tokenizer?** Your own BPE, 32,768
for the flagship. **Free Colab for 10B tokens?** Pilot + resume across
sessions, yes; one session, no. **Why "the and of" repetition?**
Undertrained + greedy decoding. **English or Hinglish?** Decide before the
tokenizer; both valid, accidental mixing isn't. **Beat GPT?** No — fluent,
fast, private, cheap, yours. More in [docs/faq.md](docs/faq.md).

## 🔬 References

- Vaswani et al., *Attention Is All You Need* (2017) — arXiv:1706.03762
- Su et al., *RoFormer / RoPE* (2021) — arXiv:2104.09864
- Shazeer, *GLU Variants Improve Transformer / SwiGLU* (2020) — arXiv:2002.05202
- Ainslie et al., *GQA* (2023) — arXiv:2305.13245
- Hoffmann et al., *Training Compute-Optimal LLMs / Chinchilla* (2022) — arXiv:2203.15556
- Allal et al., *SmolLM2: When Smol Goes Big* (2025) — arXiv:2502.02737
- Warstadt et al., *BLiMP: Benchmark of Linguistic Minimal Pairs* (2020)
- Hu et al., *LoRA* (2021) — arXiv:2106.09685
- Rafailov et al., *Direct Preference Optimization* (2023) — arXiv:2305.18290
- Fedus et al., *Switch Transformers / MoE* (2021) — arXiv:2101.03961
- Peng et al., *YaRN* (2023) — arXiv:2309.00071
- Holtzman et al., *Nucleus Sampling* (2019) — arXiv:1904.09751
- Kim et al., *OpenVLA: An Open-Source Vision-Language-Action Model*
  (2024) — arXiv:2406.09246 · studied end-to-end in docs/19, recipes
  reimplemented from scratch (action tokens, vision fusion, mixtures,
  fine-tuning strategies, quantization)
- jingyaogong, *MiniMind* — inspiration, credited in docs/16
- Karpathy, *nanoGPT* — the readable-training-code reference
- Hugging Face `tokenizers`, FineWeb-Edu, SmolLM-Corpus, DCLM dataset cards
  (always check the current card and licence before use)

## 🤝 Contributing

Bug fixes need tests; claims need measurements; data guidance needs
licences. Beginners welcome, mockery is not review. See
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## 📝 Citation

```bibtex
@software{aksharmind,
  author  = {XKaiiddo},
  title   = {AksharMind: Build Your Own Model From Scratch},
  year    = {2026},
  url     = {https://github.com/XKaiiddo/aksharmind},
  license = {MIT}
}
```

## 📄 License

MIT — see [LICENSE](LICENSE). Dataset licences are separate; check every
source you train on.

---

<div align="center">

**Random weights + your tokenizer + licensed data + measured training +
honest evaluation = a model you can defend anywhere.**

Made with pride in India 🇮🇳 · Star ⭐ if this helped you build yours

</div>
