# FAQ

**Is this really from scratch if I use PyTorch and published architecture ideas?**
Yes. From scratch means random weights trained on your data. Using libraries
and published ideas is normal engineering; loading pretrained weights is the
line. See [01-roadmap](01-roadmap.md).

**Which tokenizer should I use?**
Your own byte-level BPE (32,768 for the flagship). Byte tokenizer for toys.
Someone else's vocab only for baselines, labelled as borrowed.
See [02-tokenizer](02-tokenizer.md).

**Can I train the flagship on free Colab?**
You can train *toward* it with checkpoint/resume across sessions, and a
500M-token pilot is realistic. 10–20B tokens in one free session is not.
Measure tok/s, checkpoint to Drive, resume honestly.

**Why is my model repeating "the and of"?**
It is undertrained and/or decoding greedily. More diverse tokens first;
temperature 0.7 + top-p 0.9 + repetition penalty for sampling.

**English only, or English + Hindi + Hinglish?**
Decide before the tokenizer. English-only is simpler and stronger per token;
adding Hindi/Hinglish needs oversampling in tokenizer + data + SFT mirroring,
and costs English quality at fixed budget. Both are valid; mixing by
accident is not.

**How do I make it answer questions outside the dataset?**
Diverse data, paraphrase/entity-substitution SFT, abstention training, and
retrieval for facts. Never hardcode answers.

**When do I add DPO / RL / tools / RAG?**
After SFT is solid: DPO for preferences, RAG for current/factual grounding,
tools for exact computation, RL only with verifiable rewards.

**Can this beat GPT/Claude?**
No. A 100M model holds ~24 MB of knowledge. It can be fluent, fast, private,
cheap and yours — that is the win. Claim that, prove that.
