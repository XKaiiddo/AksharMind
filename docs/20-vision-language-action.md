# 20 · Vision-language models and action tokens

How to extend a text LLM to see images and emit continuous outputs,
following the OpenVLA recipe (doc 19).

## The VLM stack

```
image ─► patch embed ─► vision encoder(s) ─► fuse (concat channels)
      ─► 2-layer MLP projector ─► image tokens ─┐
instruction ─► tokenizer ─► text embeddings ────┴─► LLM ─► next tokens
```

- Patch count: `(image_size / patch_size)²`. 224px with patch 14 = 256
  image tokens; 384px = 729 tokens and attention cost grows with the
  square of total length. Measure before you scale resolution.
- Two encoders with different strengths (semantic + spatial) fused by
  channel concatenation beat either alone in OpenVLA's ablation.
- The projector is deliberately tiny. Most capacity stays in the LLM.
- **Fine-tune the vision encoder** for downstream control/perception
  tasks; freezing is a VLM-pretraining habit that hurt badly here
  (46.7% vs 80.0%).

Code: `vision.py`. A from-scratch `PatchEmbed` is included so the path
runs without pretrained weights; swap in real SigLIP/DINOv2 features by
feeding their patch outputs to `DualEncoderFusion`.

## Any continuous output can be tokens

Robot actions are just vectors. The same trick works for bounding boxes,
coordinates, audio codes, prices, control signals:

1. Collect training vectors, compute per-dimension 1st/99th percentiles.
2. Bin each dimension into 256 values (formula in doc 19).
3. Map bins onto the last 256 vocab ids (or add special tokens if your
   tokenizer allows ≥256).
4. Train with cross-entropy on output positions only (`-100` elsewhere).
5. Decode by argmax → bin centre. Worst-case error = half a bin width.

Trade-off: more bins = finer control but harder classification and more
vocab stolen. 256 (one byte per dimension) is the proven default.

## Training-length lesson

LLM pretraining: 1–2 epochs. OpenVLA fine-tuning: 27 epochs, improving
until action-token accuracy passed ~95%. When the output space is narrow
and the data is demonstrations, **train much longer than LLM instinct
says**, and watch token accuracy, not just loss.

## Data lessons

- Diversity of scenes/tasks/embodiments was worth ~30 success points;
  architecture tweaks were worth ~5. Spend on data first.
- Weight the mixture; do not let the biggest dataset dominate by size.
- Track per-source accuracy during training; drop or down-weight a source
  that is not being learned (OpenVLA removed DROID for the final third).
- Clean demonstrations: remove no-op steps and failed episodes.
  Code: `data_mixture.py`.
