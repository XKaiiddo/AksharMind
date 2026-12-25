"""LoRA fine-tuning: train <1% of parameters, then merge.

    python scripts/train_lora.py --checkpoint checkpoints/sft.pt \
        --data examples/sft_example.jsonl --tokenizer byte \
        --out checkpoints/lora-merged.pt --rank 8

Uses the same SFT data format and assistant-only masking as scripts/sft.py,
but only LoRA matrices receive gradients. The saved checkpoint is merged,
so generate.py works on it unchanged.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from model_from_scratch import (  # noqa: E402
    LoRALinear,
    apply_lora,
    build_sft_example,
    load_checkpoint,
    save_checkpoint,
    trainable_parameter_count,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer)
    model, info = load_checkpoint(args.checkpoint, device=args.device)
    replaced = apply_lora(model, rank=args.rank, alpha=args.alpha)
    trainable = trainable_parameter_count(model)
    total = model.num_parameters()
    print(f"LoRA wrapped {replaced} layers | trainable {trainable:,} / {total:,} "
          f"({trainable / total:.2%})")
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    examples = []
    for row in rows:
        example = build_sft_example(row["messages"], tokenizer, args.seq_len)
        if example is not None:
            examples.append(example)
    print(f"SFT examples usable: {len(examples)}")
    step = 0
    for epoch in range(args.epochs):
        for input_ids, labels in examples:
            idx = torch.tensor([input_ids], device=args.device)
            targets = torch.tensor([labels], device=args.device)
            logits, _, _ = model(idx)
            loss = F.cross_entropy(
                logits[0, :-1].float(), targets[0, 1:], ignore_index=-100
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
        print(f"epoch {epoch + 1} done | last loss {loss.item():.4f}")

    # Merge LoRA back into base weights so the checkpoint is a plain model.
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merge())
    save_checkpoint(args.out, model=model, optimizer=optimizer, step=step,
                    tokens_seen=info.get("tokens_seen", 0), extra={"stage": "lora-merged"})
    print(f"saved merged checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
