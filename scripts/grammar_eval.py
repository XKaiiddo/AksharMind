"""Grammar minimal-pair evaluation (BLiMP-style) + multiple choice.

    python scripts/grammar_eval.py --checkpoint checkpoints/latest.pt \
        --tokenizer byte --pairs examples/grammar_pairs.jsonl \
        --mc examples/multiple_choice.jsonl

Pairs file: one JSON per line {"good": "...", "bad": "...", "phenomenon": "..."}
MC file:    one JSON per line {"prompt": "...", "choices": [...], "answer": 0}
Chance accuracy is 50% for pairs. Track it per checkpoint to watch grammar
actually improve instead of guessing from a few generations.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402

from model_from_scratch import (  # noqa: E402
    grammar_pair_accuracy,
    load_checkpoint,
    multiple_choice_accuracy,
)


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--pairs", default=None)
    parser.add_argument("--mc", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.pairs and not args.mc:
        raise SystemExit("Give --pairs and/or --mc")

    tokenizer = load_tokenizer(args.tokenizer)
    model, info = load_checkpoint(args.checkpoint, device=args.device)
    print(f"checkpoint step {info.get('step')}")

    if args.pairs:
        rows = read_jsonl(args.pairs)
        accuracy, results = grammar_pair_accuracy(
            model, tokenizer, [(r["good"], r["bad"]) for r in rows], args.device
        )
        print(f"\ngrammar pairs: {accuracy:.1%} ({sum(r['passed'] for r in results)}/{len(results)}, chance 50%)")
        by_phenomenon: dict[str, list[bool]] = defaultdict(list)
        for row, result in zip(rows, results):
            by_phenomenon[row.get("phenomenon", "general")].append(result["passed"])
        for name, passed in sorted(by_phenomenon.items()):
            print(f"  {name:28s} {sum(passed)}/{len(passed)}")
        for row, result in zip(rows, results):
            if not result["passed"]:
                print(f"  MISS good={row['good']!r} bad={row['bad']!r}")

    if args.mc:
        questions = read_jsonl(args.mc)
        accuracy, _ = multiple_choice_accuracy(model, tokenizer, questions, args.device)
        print(f"\nmultiple choice: {accuracy:.1%} ({len(questions)} questions)")


if __name__ == "__main__":
    main()
