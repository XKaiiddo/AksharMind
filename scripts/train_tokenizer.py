"""Train your own byte-level BPE tokenizer on your own text files.

Example:
    python scripts/train_tokenizer.py --files data/corpus.txt \
        --vocab-size 32768 --out tokenizer/tokenizer.json

Then check fertility on held-out text in every language you care about.
A tokenizer is a permanent decision: changing it after pretraining means
retraining the model.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from model_from_scratch import BPETokenizer, fertility  # noqa: E402

SAMPLES = {
    "english": "The quick brown fox jumps over the lazy dog. Learning is fun.",
    "hinglish": "Bhai, aaj hum apna model scratch se banayenge, step by step.",
    "hindi": "आज हम अपना मॉडल शुरू से बनाएंगे।",
    "code": "def add(a, b):\n    return a + b\n",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", required=True, help="UTF-8 text files")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--out", default="tokenizer/tokenizer.json")
    args = parser.parse_args()

    tokenizer = BPETokenizer.train(
        args.files, vocab_size=args.vocab_size, min_frequency=args.min_frequency
    )
    tokenizer.save(args.out)
    print(f"saved tokenizer   : {args.out}")
    print(f"vocab size        : {tokenizer.vocab_size:,}")
    if tokenizer.vocab_size != args.vocab_size:
        print(
            "WARNING: corpus was too small/repetitive to fill the requested "
            "vocab. Set the model config vocab_size to the actual value above, "
            "or train on more diverse text."
        )
    for name, text in SAMPLES.items():
        ids = tokenizer.encode(text)
        roundtrip = tokenizer.decode(ids)
        status = "roundtrip OK" if roundtrip == text else f"ROUNDTRIP MISMATCH: {roundtrip!r}"
        print(f"{name:8s} chars/token={fertility(tokenizer, [text]):.2f}  {status}")


if __name__ == "__main__":
    main()
