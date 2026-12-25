# 03 · Data: where model quality actually comes from

Architecture is ~10% of the result. Data is the rest. A 100M model is mostly
a grammar-and-style machine with ~24 MB of stored knowledge; what fills that
budget is decided here.

## Token budgets (honest)

- Chinchilla compute-optimal ≈ **20 tokens/parameter** (2B tokens for 100M).
- Small models that will be *used* a lot are deliberately **overtrained**
  far past Chinchilla: 10B tokens minimum-proper for the flagship, 20B
  strong. SmolLM2-135M saw 2T tokens (~15,000/parameter).
- 30M tokens ≈ Baby level. 500M ≈ fragments-to-sentences. Do not promise
  chat quality from a weekend toy run.

## Recommended sources (check licences yourself, every time)

| Source | Use | Licence note |
|---|---|---|
| FineWeb-Edu (dedup slice in SmolLM-Corpus) | Educational web text, backbone | ODC-BY 1.0 + Common Crawl terms |
| DCLM-Baseline | Filtered web text, diversity | CC-BY-4.0 (check card) |
| Cosmopedia v2 (SmolLM-Corpus) | Synthetic textbooks/stories | ODC-BY 1.0; synthetic ≠ ground truth |
| Stack-Edu / permissive code | Code ability | Per-file licences; keep permissive only |
| FineMath | Maths text | ODC-BY 1.0 |
| Wikipedia | Facts, clean prose | CC BY-SA + GFDL (share-alike!) |
| Your own Hinglish/dialogue | Language + chat style | Yours; fluent-speaker reviewed |
| smol-smoltalk (filtered) | SFT stage, not pretraining | Check card |

Warnings:
- SmolLM-Corpus already contains FineWeb-Edu-dedup + Cosmopedia + Python-Edu.
  Never double-count FineWeb-Edu separately.
- A dataset licence covers the *collection*; underlying web pages may have
  their own rights. Record provenance anyway (`sources` in metadata.json).
- Synthetic data supplements real text; it must never replace it. It also
  amplifies the generator's biases and errors.

## A sane 10B mixture (flagship example)

FineWeb-Edu-dedup 56% · DCLM slice 11% · Cosmopedia-v2 10% · Stack-Edu 11% ·
FineMath 4% · Hindi 3% · original Hinglish/dialogue 4% · grammar+reasoning
synthetic 1%. For 20B, stream *more unique* data; quality slices tolerate
~4 epochs, beyond that returns decay hard.

Phases: main phase (0–85%) web-heavy with code/maths from the start;
annealing (85–100%) quality-heavy — textbooks, code, maths, grammar,
Hinglish, chat-format data — while extending context 2048 → 4096.

## Hygiene checklist

- [ ] Deduplicate (exact + near-duplicate). Duplicates waste tokens and
      inflate validation scores.
- [ ] Filter boilerplate, menus, cookie banners, SEO spam.
- [ ] Language-filter each slice; know your actual language shares.
- [ ] Split train/val **by document** before tokenising (this repo does).
- [ ] Pack documents with EOS separators; no padding in pretraining.
- [ ] Read 10 decoded documents by eye before every run. Seriously.
- [ ] Remove PII and secrets. Never train on private chats, leaked data,
      passwords, OTPs or API keys.
- [ ] Keep evaluation/benchmark data out of training. Contaminated
      benchmarks are lying, even to yourself.
- [ ] Write down every source + licence + share in `metadata.json`.

## Grammar and generalisation data

Grammar is taught by *good text at scale* plus targeted synthetic documents
(0.5–1% of pretraining) embedded in natural stories/emails/dialogues — not
isolated drills. Priorities: articles, subject–verb agreement, tense
consistency, conditionals, prepositions, negation scope.

Generalisation (answering questions not in the dataset) comes from task
diversity, paraphrases, entity substitution and abstention examples
("I don't know" + what information is needed) — never from hardcoding
answers. Hardcoded answers are copy-paste, not intelligence.
