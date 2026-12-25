# 16. Inspired by MiniMind: What We Cover, What We Do Differently

[MiniMind](https://github.com/jingyaogong/minimind) (Apache-2.0) is an
excellent Chinese project: train a ~64M LLM from scratch cheaply, with
pretrain, SFT, LoRA, DPO/PPO/GRPO, tool use, MoE, WebUI/API and third-party
engine compatibility. Full credit to its author; go star it.

AksharMind aims at the same completeness for English + Hindi/Hinglish
builders, with its own code (nothing copied) and extra emphasis on
*understanding and proof*. Honest comparison, checked 2026-12-25:

| Area | MiniMind | AksharMind |
|---|---|---|
| Core model | Dense + MoE, Qwen3-aligned | Dense + MoE, RMSNorm/RoPE/GQA/QK-Norm/SwiGLU |
| Sizes | 26M-198M released weights | 4.5M-484.5M configs, exact counts, no weights shipped |
| Tokenizer | Own BPE, tool/think tokens | Own BPE + byte tokenizer, fertility checks |
| Training | Pretrain, SFT, LoRA, DPO, PPO, GRPO, distillation | Pretrain, SFT, LoRA, DPO (RL documented, not faked) |
| Data | Released datasets | Licensed-source guide, cleaning/dedupe code, metadata |
| Prediction internals | Generation scripts | `predict_next.py`: probabilities, temperature table, entropy |
| Embeddings | -- | Related words + analogy inspector |
| Grammar | General eval | BLiMP-style minimal pairs per phenomenon + Hinglish pairs |
| Evaluation | Benchmarks, RoPE extrapolation | Val loss, greedy samples, grammar pairs, MC loglikelihood |
| Serving | WebUI, OpenAI API, vLLM/llama.cpp/ollama | Stdlib OpenAI API, export + model card |
| Tests | -- | 40+ automated tests incl. causal mask, KV-cache equivalence |
| Language focus | Chinese + English | English + Hindi + Hinglish |
| Claims | 2 hours / low cost (SFT stage, 3090) | Token budgets and measured tok/s; no time promises |

Where MiniMind is ahead today: released trained weights, RL training code,
multimodal siblings, huge community. Where AksharMind goes further:
prediction/embedding/grammar inspectors, test suite, honest-claims
discipline, Hinglish path. "10x" here means coverage and proof, not stars --
stars are earned by users over time, and anyone promising them is guessing.

## Lessons taken (ideas, not code)

- Cheap reproducibility wins hearts: a tiny config anyone can run.
- Full pipeline in one repo beats scattered notebooks.
- Released data + weights accelerate trust -- on our roadmap once a
  properly trained checkpoint exists; shipping an undertrained checkpoint
  as a "model" would break our own honesty rules.
