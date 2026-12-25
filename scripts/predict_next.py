"""See exactly how the model predicts the next token.

    python scripts/predict_next.py --checkpoint checkpoints/latest.pt \
        --tokenizer byte --prompt "The capital of France is"

Shows top candidates with probabilities at several temperatures, plus
entropy: high entropy = model is guessing, low entropy = model is confident.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402

from model_from_scratch import load_checkpoint, next_token_distribution  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer)
    model, _ = load_checkpoint(args.checkpoint, device=args.device)
    if model.config.vocab_size != tokenizer.vocab_size:
        raise SystemExit("Vocab mismatch: wrong tokenizer for this checkpoint.")

    print(f"prompt: {args.prompt!r}")
    for temperature in (0.5, 1.0, 2.0):
        candidates, entropy = next_token_distribution(
            model, tokenizer, args.prompt,
            top_k=args.top_k, temperature=temperature, device=args.device,
        )
        print(f"\ntemperature {temperature} | entropy {entropy:.2f} bits "
              f"(uniform guessing = {model.config.vocab_size.bit_length() - 1:.0f}+ bits)")
        for rank, cand in enumerate(candidates, 1):
            bar = "#" * int(cand.probability * 40)
            print(f"{rank:2d}. {cand.text!r:20s} {cand.probability:7.2%} {bar}")


if __name__ == "__main__":
    main()
