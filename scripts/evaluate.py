"""Evaluate a checkpoint: validation loss/perplexity + greedy samples.

Loss is only comparable between checkpoints that share the same tokenizer and
the same validation set. A lower loss with a different tokenizer proves
nothing. Greedy samples are the other half of the truth: read them.
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402

from model_from_scratch import TokenDataset, load_checkpoint  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "Water is made of hydrogen and",
    "Hello! How are you",
    "Once upon a time, there was a small robot who",
    "def fibonacci(n):",
]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--data-dir", default=None, help="Folder with val.bin (optional)")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    model, info = load_checkpoint(args.checkpoint, device=device)
    model.eval()
    print(f"checkpoint step   : {info['step']} | tokens seen {info['tokens_seen']:,}")
    print(f"parameters        : {model.config.parameter_count():,}")

    if args.data_dir:
        val = TokenDataset(Path(args.data_dir) / "val.bin", model.config.vocab_size)
        generator = torch.Generator().manual_seed(1234)
        losses = []
        for _ in range(args.batches):
            x, y = val.get_batch(args.batch_size, args.seq_len, device, generator)
            _, loss, _ = model(x, y)
            losses.append(float(loss.item()))
        val_loss = sum(losses) / len(losses)
        print(f"val loss          : {val_loss:.4f}")
        print(f"perplexity        : {math.exp(min(val_loss, 20)):.1f}")

    print("\ngreedy samples (temperature 0 -- what the model most believes):")
    for prompt in PROMPTS:
        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        out, reason = model.generate(ids, max_new_tokens=40, temperature=0.0,
                                     eos_token_id=tokenizer.eos_id)
        completion = tokenizer.decode(out[0, ids.shape[1]:].tolist())
        print(f"\nPROMPT: {prompt}\nMODEL : {completion!r}  [{reason}]")


if __name__ == "__main__":
    main()
