# Credits, References & Attribution

AksharMind's **code and writing are original work by XKaiiddo**, released
under the [MIT License](LICENSE). The *ideas, formulas and recipes* come
from the research community below. Nothing here copies another project's
code or text; every implementation in `src/` was written from scratch
for this repo, and each source is credited for the idea it contributed.

**Trademarks** (LLaMA, GPT, Claude, Gemini, PyTorch, NVIDIA, Hugging
Face, etc.) belong to their respective owners. Mentioning a name here is
attribution, not affiliation or endorsement. No pretrained weights from
any project are included or loaded anywhere in this repo.

If you believe a credit is missing or wrong, open an issue — it will be
fixed. That is a promise, not boilerplate.

---

## Papers whose formulas/recipes this repo implements

| Source | Authors / Org | Year | Link | What we took (idea) | What is ours |
|---|---|---|---|---|---|
| Attention Is All You Need | Vaswani et al., Google | 2017 | arxiv.org/abs/1706.03762 | Transformer architecture | Our decoder implementation |
| BERT / GPT lineage | Devlin et al.; Radford et al., OpenAI | 2018–19 | arxiv.org/abs/1810.04805 | Decoder pretraining concept | Training pipeline |
| Root Mean Square Layer Normalization | Zhang & Sennrich | 2019 | arxiv.org/abs/1910.07467 | RMSNorm formula | Implementation |
| Decoupled Weight Decay Regularization (AdamW) | Loshchilov & Hutter | 2019 | arxiv.org/abs/1711.05101 | AdamW optimizer | Training code |
| GLU Variants Improve Transformer (SwiGLU) | Shazeer, Google | 2020 | arxiv.org/abs/2002.05202 | SwiGLU FFN | Implementation |
| Scaling Laws for Neural Language Models | Kaplan et al., OpenAI | 2020 | arxiv.org/abs/2001.08361 | Loss-vs-size fit (contrast) | `scaling.kaplan_loss` |
| ZeRO: Memory Optimizations Toward Training Trillion Parameter Models | Rajbhandari et al., Microsoft | 2020 | arxiv.org/abs/1910.02054 | ZeRO stage memory formulas | `distributed.py`, `planning.py` |
| RoFormer (RoPE) | Su et al. | 2021 | arxiv.org/abs/2104.09864 | Rotary position embeddings | Implementation + scaling |
| LoRA | Hu et al., Microsoft | 2021 | arxiv.org/abs/2106.09685 | Low-rank adapters | `lora.py` |
| Training Compute-Optimal LLMs (Chinchilla) | Hoffmann et al., DeepMind | 2022 | arxiv.org/abs/2203.15556 | Loss surface, 20 tok/param, 6ND | `scaling.py`, `planning.py` |
| LLaMA | Touvron et al., Meta | 2023 | arxiv.org/abs/2302.13971 | Modern decoder recipe family | Architecture choices |
| GQA: Grouped-Query Attention | Ainslie et al., Google | 2023 | arxiv.org/abs/2305.13245 | KV-head sharing | Attention implementation |
| Direct Preference Optimization (DPO) | Rafailov et al. | 2023 | arxiv.org/abs/2305.18290 | Preference loss | `preference.py` |
| Mistral 7B (sliding-window attention) | Jiang et al., Mistral AI | 2023 | arxiv.org/abs/2310.06825 | Sliding-window mask | `attention_variants.py` |
| Fast Inference via Speculative Decoding | Leviathan et al., Google | 2023 | arxiv.org/abs/2211.17192 | Draft/verify math | `inference.py` |
| Scaling Data-Constrained Language Models | Muennighoff et al. | 2023 | arxiv.org/abs/2305.16264 | Repeated-data value decay | Ratings guidance |
| OpenVLA | Kim et al. (Stanford et al.) | 2024 | arxiv.org/abs/2406.09246 | Action tokens, dual-encoder fusion, data mixture, FT strategies, quantization results | `action_tokens.py`, `vision.py`, `data_mixture.py`, `finetune_strategies.py`, docs 19–20 |
| DeepSeek-V2 (MLA) | DeepSeek-AI | 2024 | arxiv.org/abs/2405.04434 | Multi-head latent attention KV compression | `attention_variants.py` |
| DeepSeekMath (GRPO) | Shao et al., DeepSeek-AI | 2024 | arxiv.org/abs/2402.03300 | Group relative policy optimization | `rl.py` |
| IPO / KTO | Azar et al. 2023; Ethayarajh et al. 2024 | 2023–24 | arxiv.org/abs/2310.12036 · arxiv.org/abs/2402.01306 | Preference objectives | `rl.py` |
| PPO | Schulman et al., OpenAI | 2017 | arxiv.org/abs/1707.06347 | Clipped policy objective | `rl.py` |
| Muon optimizer | Jordan et al. | 2024 | kellerjordan.github.io/posts/muon | Newton-Schulz orthogonalised updates | `optimizers.py` |
| SigLIP | Zhai et al., Google | 2023 | arxiv.org/abs/2303.15343 | Vision encoder idea (via OpenVLA) | `vision.py` fusion design |
| DINOv2 | Oquab et al., Meta | 2023 | arxiv.org/abs/2304.07193 | Vision features idea (via OpenVLA) | `vision.py` fusion design |
| ALiBi | Press et al. | 2022 | arxiv.org/abs/2108.12409 | Attention bias slopes | `attention_variants.py` |
| Mixed Precision Training | Micikevicius et al., NVIDIA | 2018 | arxiv.org/abs/1710.02237 | bf16/fp16 + fp32 master weights layout | Memory formulas |
| An Empirical Model of Large-Batch Training | McCandlish et al., OpenAI | 2018 | arxiv.org/abs/1812.06162 | Critical batch size concept | Batch heuristic |
| BLiMP | Warstadt et al. | 2020 | arxiv.org/abs/2005.00343 | Minimal-pair grammar evaluation idea | `grammar_eval` design |
| Byte-Pair Encoding (subword) | Sennrich et al. | 2016 | arxiv.org/abs/1508.07909 | BPE tokenization | `tokenizer.py` |

## Projects that inspired this repo

| Project | Author / Org | Link | License | Credit |
|---|---|---|---|---|
| MiniMind | Jingyaogong | github.com/jingyaogong/minimind | Apache-2.0 | Inspiration for "small model, full pipeline, in public". No code copied; comparison in docs/16. |
| nanoGPT | Andrej Karpathy | github.com/karpathy/nanoGPT | MIT | Spirit of readable from-scratch training code. No code copied. |
| llama2.c / llm.c | Andrej Karpathy | github.com/karpathy/llama2.c | MIT | Minimal-implementation ethos. No code copied. |
| SmolLM / SmolLM2 | Hugging Face | huggingface.co/HuggingFaceTB | Apache-2.0 | Evidence for small-model capability class. No weights/code used. |
| Qwen | Alibaba Cloud | github.com/QwenLM/Qwen | Apache-2.0 / Tongyi Qianwen License | Architecture-family reference only. |

## Libraries & tools used

| Tool | Org | Link | License | Use here |
|---|---|---|---|---|
| PyTorch | Meta / PyTorch Foundation | pytorch.org | BSD-3-Clause | Training/inference framework |
| Python | Python Software Foundation | python.org | PSF License | Language |
| NumPy | NumPy Developers | numpy.org | BSD-3-Clause | Numeric utilities |
| pytest | pytest-dev | pytest.org | MIT | Test suite |
| Matplotlib | Matplotlib Developers | matplotlib.org | Matplotlib License (PSF-based) | Size-ladder images (`scripts/make_size_chart.py`) |
| Shields.io | Shields.io contributors | shields.io | CC0 (badges) | README badges |
| arXiv | Cornell University | arxiv.org | Per-paper | Paper hosting/links |

## Hardware numbers

GPU peak FLOPs, memory and bandwidth (T4 / A100 / H100) are from
**NVIDIA** vendor specification sheets (nvidia.com). NVIDIA, CUDA and
GPU model names are trademarks of NVIDIA Corporation. Cloud prices in
examples are illustrative only and are not quotes from any provider.

## Datasets

This repo ships only tiny example files written for this project
(`examples/`). Docs mention public corpora (e.g. FineWeb, The Pile,
OpenWebText, Wikipedia) as *options for the reader*; each has its own
license — check it before training or redistributing. No third-party
dataset is redistributed here.

## Images in this repo

`assets/size-ladder.svg` and `assets/scaling-curves.svg` were generated
by `scripts/make_size_chart.py` from `planning.py` formulas.
Footer/watermark on both: *"AksharMind by XKaiiddo · Made in India ·
MIT License (own code) · Formulas: Chinchilla (Hoffmann et al. 2022) ·
GPU peaks: NVIDIA spec sheets · Full credits: CREDITS.md"*.
`assets/banner.svg` and `assets/architecture.svg` are original artwork
for this repo.

## License summary

- AksharMind code/docs/images: **MIT** © 2026 XKaiiddo (see LICENSE).
- Ideas/formulas: credited above to their original authors; using an
  idea with citation is standard scientific practice.
- Names/trademarks: belong to their owners; no affiliation implied.
- If you fork this repo, keep this file — credit is how open source
  stays honest.
