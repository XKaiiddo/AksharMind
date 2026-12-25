"""Related words and analogies from your model's embeddings.

    python scripts/related_words.py --checkpoint checkpoints/latest.pt \
        --tokenizer tokenizer/tokenizer.json --word king
    python scripts/related_words.py ... --analogy man king woman

Untrained models return noise -- that is the honest baseline. Related
neighbours appearing is visible proof the embeddings learned meaning.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402

from model_from_scratch import analogy, load_checkpoint, nearest_tokens  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--word", default=None)
    parser.add_argument("--analogy", nargs=3, metavar=("A", "B", "C"),
                        help="Solve A : B :: C : ?  (e.g. man king woman)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.word and not args.analogy:
        raise SystemExit("Give --word or --analogy A B C")

    tokenizer = load_tokenizer(args.tokenizer)
    model, _ = load_checkpoint(args.checkpoint, device=args.device)
    if args.word:
        print(f"nearest tokens to {args.word!r} (cosine similarity):")
        for text, sim in nearest_tokens(model, tokenizer, args.word, args.top_k):
            print(f"  {text!r:20s} {sim:+.3f}")
    if args.analogy:
        a, b, c = args.analogy
        print(f"\n{a} : {b} :: {c} : ?")
        for text, sim in analogy(model, tokenizer, a, b, c, args.top_k):
            print(f"  {text!r:20s} {sim:+.3f}")


if __name__ == "__main__":
    main()
