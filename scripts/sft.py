"""Supervised fine-tuning (SFT): teach a base model to chat.

Input is JSONL, one conversation per line:
    {"messages": [{"role": "user", "content": "Hello"},
                  {"role": "assistant", "content": "Hello! How can I help?"}]}

Only assistant tokens (plus the stop token) contribute to the loss.
Examples longer than --seq-len are dropped, never truncated.

    python scripts/sft.py --checkpoint checkpoints/latest.pt \
        --data examples/sft_example.jsonl --tokenizer byte \
        --out checkpoints/sft.pt --epochs 2
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402

from model_from_scratch import (  # noqa: E402
    build_optimizer,
    build_sft_example,
    collate_sft,
    learning_rate_at,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Pretrained base checkpoint")
    parser.add_argument("--data", required=True, help="JSONL with a 'messages' field")
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--out", default="checkpoints/sft.pt")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--peak-lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    model, info = load_checkpoint(args.checkpoint, device=device)
    if model.config.vocab_size != tokenizer.vocab_size:
        raise SystemExit("Vocab mismatch between checkpoint and tokenizer")
    if args.seq_len > model.config.max_seq_len:
        raise SystemExit("--seq-len exceeds the model max_seq_len")

    examples, dropped = [], 0
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        built = build_sft_example(record["messages"], tokenizer, args.seq_len)
        if built is None:
            dropped += 1
        else:
            examples.append(built)
    if not examples:
        raise SystemExit("No usable SFT examples (all too long or file empty)")
    print(f"SFT examples      : {len(examples):,} usable, {dropped:,} dropped (too long)")
    print(f"base checkpoint   : step {info['step']}, {info['tokens_seen']:,} tokens")

    optimizer = build_optimizer(model, peak_lr=args.peak_lr,
                                weight_decay=0.0, device=device)
    steps_per_epoch = max(1, len(examples) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.03 * total_steps))
    autocast_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None

    model.train()
    step = 0
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(examples)
        for start in range(0, len(examples) - args.batch_size + 1, args.batch_size):
            batch = examples[start : start + args.batch_size]
            input_ids, labels = collate_sft(batch, tokenizer.pad_id)
            input_ids, labels = input_ids.to(device), labels.to(device)
            # Shift: predict labels[t+1] from position t. build_sft_example
            # labels align with input_ids, so shift both here.
            x, y = input_ids[:, :-1], labels[:, 1:]
            lr = learning_rate_at(step, peak_lr=args.peak_lr, min_lr=args.min_lr,
                                  warmup_steps=warmup, total_steps=total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                                enabled=autocast_dtype is not None):
                _, loss, _ = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 20 == 0 or step == 1:
                print(f"epoch {epoch + 1} step {step}/{total_steps} | loss {float(loss.item()):.4f} | lr {lr:.2e}")

    save_checkpoint(args.out, model=model, optimizer=optimizer, step=step,
                    tokens_seen=info["tokens_seen"], extra={"stage": "sft"})
    print(f"saved SFT checkpoint -> {args.out}")
    print("Test it: python scripts/generate.py --checkpoint "
          f"{args.out} --tokenizer {args.tokenizer} --chat --prompt \"Hello!\"")


if __name__ == "__main__":
    main()
