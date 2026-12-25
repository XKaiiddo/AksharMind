# 10 · Do / Don't: the list that protects your reputation

## ✅ Do

- Start tiny (toy config), prove the pipeline, then scale one variable at a time.
- Train your own tokenizer on your real data mix; validate roundtrip + fertility.
- Split validation by document; dedupe; record every source and licence.
- Checkpoint model + optimiser + step, atomically, to durable storage.
- Measure tokens/second on your hardware before promising a finish time.
- Read greedy samples at every checkpoint. Numbers plus eyes.
- Label estimates as estimates and limits as limits, in the README itself.
- Publish config, data recipe, training log summary and model card.
- Credit the papers and datasets you built on. Standing on shoulders is normal.
- Be proud of building in public, from India or anywhere. Proof beats noise.

## ❌ Don't

- Don't load pretrained weights and call it "from scratch".
- Don't claim "first", "best" or "GPT-level" without extraordinary proof.
  (India already has from-scratch LLMs such as Sarvam-1 and Param-1.)
- Don't hardcode answers and call it intelligence.
- Don't train on leaked, private or unlicensed data; no passwords/OTP/keys.
- Don't copy a frontier LR/batch recipe onto a 100M model.
- Don't right-truncate SFT examples; don't pad with EOS; don't mismatch templates.
- Don't compare losses across different tokenizers or validation sets.
- Don't cherry-pick one good generation as your evaluation.
- Don't promise SmolLM quality from 30M tokens, or chat from a base model.
- Don't commit checkpoints, datasets, `.env` files or tokens to git.
- Don't mock beginners in issues. Today's beginner is tomorrow's contributor.

## The one-sentence version

**Random weights + your tokenizer + licensed data + measured training +
honest evaluation = a model you can defend anywhere.**
