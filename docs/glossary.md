# Glossary (plain English)

- **Token** — a chunk of text (word piece, punctuation, byte) mapped to an ID.
- **Vocabulary** — the full set of token IDs a model can read/write.
- **Embedding** — a learned vector per token; the model's input dictionary.
- **Transformer block** — attention + feed-forward with residual connections.
- **Attention** — each token looks back at earlier tokens and mixes their info.
- **GQA** — grouped-query attention; several query heads share KV heads.
- **RoPE** — rotary position embedding; encodes position by rotating vectors.
- **KV cache** — stored keys/values so generation reuses past computation.
- **Pretraining** — next-token prediction on large text; learns language.
- **SFT** — supervised fine-tuning on conversations; learns chat behaviour.
- **DPO** — preference tuning from chosen/rejected answer pairs.
- **Loss / perplexity** — prediction error; perplexity = exp(loss), lower better.
- **Fertility** — characters per token; tokenizer efficiency for a language.
- **Annealing** — final training phase on highest-quality data, LR decaying.
- **Checkpoint** — saved weights (+ optimiser/step) to resume or deploy.
- **From scratch** — random initial weights; knowledge only from your training.
