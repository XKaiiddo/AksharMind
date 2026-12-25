"""Turn text files into train.bin / val.bin token binaries.

Documents are separated by a blank line by default. The split happens at
document level before tokenisation, so validation never leaks into training.

Example (byte tokenizer, zero dependencies):
    python scripts/prepare_data.py --files examples/sample_text.txt \
        --tokenizer byte --out-dir data/tiny

Example (your BPE tokenizer):
    python scripts/prepare_data.py --files corpus/*.txt \
        --tokenizer tokenizer/tokenizer.json --out-dir data/main
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

from model_from_scratch import prepare_corpus  # noqa: E402


def read_documents(files: list[str], separator: str) -> list[str]:
    documents: list[str] = []
    for name in files:
        text = Path(name).read_text(encoding="utf-8")
        if separator == "blank-line":
            parts = text.split("\n\n")
        elif separator == "line":
            parts = text.splitlines()
        else:  # whole file is one document
            parts = [text]
        documents.extend(part.strip() for part in parts if part.strip())
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--tokenizer", default="byte", help="'byte' or tokenizer.json path")
    parser.add_argument("--out-dir", default="data/prepared")
    parser.add_argument("--val-fraction", type=float, default=0.005)
    parser.add_argument(
        "--separator",
        choices=["blank-line", "line", "file"],
        default="blank-line",
        help="How documents are separated inside the text files",
    )
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    documents = read_documents(args.files, args.separator)
    if len(documents) < 20:
        print(
            f"NOTE: only {len(documents)} documents found. That is fine for a "
            "smoke test, but a real run needs orders of magnitude more text. "
            "See docs/03-data.md for honest token budgets."
        )
    tokenizer = load_tokenizer(args.tokenizer)
    metadata = prepare_corpus(
        documents,
        tokenizer,
        args.out_dir,
        val_fraction=args.val_fraction,
        seed=args.seed,
        sources=[{"files": args.files, "note": "fill in dataset name + licence"}],
    )
    print(f"documents         : {len(documents):,} "
          f"(train {metadata['train_documents']:,}, val {metadata['val_documents']:,})")
    print(f"train tokens      : {metadata['train_tokens']:,}")
    print(f"val tokens        : {metadata['val_tokens']:,}")
    print(f"vocab size        : {metadata['vocab_size']:,}  <-- config must match this")
    print(f"written to        : {args.out_dir}/ (train.bin, val.bin, metadata.json)")


if __name__ == "__main__":
    main()
