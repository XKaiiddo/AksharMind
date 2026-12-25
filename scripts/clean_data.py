"""Clean a corpus before tokenisation: quality filter + exact/near dedupe.

    python scripts/clean_data.py --files raw.txt --out cleaned.txt

Documents are separated by blank lines. Prints exactly what was dropped and
why -- never silently change someone's dataset.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: F401,E402  (keeps sys.path setup uniform)

from model_from_scratch import exact_dedupe, near_dedupe, quality_filter  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-chars", type=int, default=50)
    parser.add_argument("--near-threshold", type=float, default=0.8)
    args = parser.parse_args()

    documents: list[str] = []
    for path in args.files:
        text = Path(path).read_text(encoding="utf-8")
        documents.extend(d.strip() for d in text.split("\n\n") if d.strip())
    print(f"input documents       : {len(documents)}")

    documents, dropped = quality_filter(documents, min_chars=args.min_chars)
    print(f"quality filter dropped: {dropped} -> {len(documents)}")
    documents, dropped = exact_dedupe(documents)
    print(f"exact dedupe dropped  : {dropped} -> {len(documents)}")
    documents, dropped = near_dedupe(documents, threshold=args.near_threshold)
    print(f"near dedupe dropped   : {dropped} -> {len(documents)}")

    Path(args.out).write_text("\n\n".join(documents) + "\n", encoding="utf-8")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
