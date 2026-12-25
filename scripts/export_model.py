"""Export a checkpoint as a shareable model folder + model card.

    python scripts/export_model.py --checkpoint checkpoints/sft.pt \
        --tokenizer tokenizer/tokenizer.json --out exported/aksharmind-100m \
        --name AksharMind-100M --tokens-trained 10000000000

Writes config.json, weights.pt, tokenizer file (if BPE) and README.md
(model card). Fill the card honestly: data, licences, evals, limits.
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

import torch  # noqa: E402

from model_from_scratch import load_checkpoint  # noqa: E402

CARD = """# {name}

Built from scratch with [AksharMind](https://github.com/XKaiiddo/aksharmind):
random weights, own tokenizer, own training data. No pretrained checkpoint.

- Parameters: {params:,} (active per token: {active:,})
- Tokens trained: {tokens}  <!-- replace with the real number -->
- Architecture: decoder-only Transformer, RMSNorm, RoPE, GQA, QK-Norm, SwiGLU
- Context length: {context}

## Training data and licences
<!-- List every source, its licence, and its share. Non-negotiable. -->

## Evaluation
<!-- Validation loss, grammar-pair accuracy, task results, greedy samples.
     Label estimates as estimates. Never copy another model's numbers. -->

## Limitations
Small models hallucinate, have limited knowledge, and need retrieval/tools
for facts and arithmetic. Evaluate before any real use.

## License
MIT for code. Training-data licences are listed above and remain binding.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", default="AksharMind")
    parser.add_argument("--tokens-trained", default="REPLACE_WITH_REAL_NUMBER")
    args = parser.parse_args()

    model, info = load_checkpoint(args.checkpoint, device="cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.config.save(out / "config.json")
    torch.save(model.state_dict(), out / "weights.pt")
    if args.tokenizer != "byte":
        shutil.copy(args.tokenizer, out / "tokenizer.json")
    (out / "README.md").write_text(
        CARD.format(
            name=args.name,
            params=model.config.parameter_count(),
            active=model.config.active_parameter_count(),
            tokens=args.tokens_trained,
            context=model.config.max_seq_len,
        ),
        encoding="utf-8",
    )
    print(f"exported {args.name} -> {out} (checkpoint step {info.get('step')})")
    print("Now fill the model card: data, licences, evals, limits. Honestly.")


if __name__ == "__main__":
    main()
