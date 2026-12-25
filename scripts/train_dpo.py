"""DPO preference training from chosen/rejected pairs.

    python scripts/train_dpo.py --checkpoint checkpoints/sft.pt \
        --data examples/preference_example.jsonl --tokenizer byte \
        --out checkpoints/dpo.pt

Data: one JSON per line {"prompt": "...", "chosen": "...", "rejected": "..."}
The reference model is a frozen copy of the starting checkpoint.
Run only after SFT: preferences cannot fix a model that cannot chat yet.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402

from model_from_scratch import (  # noqa: E402
    dpo_loss,
    load_checkpoint,
    save_checkpoint,
    sequence_logprob,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-7)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer)
    policy, info = load_checkpoint(args.checkpoint, device=args.device)
    reference = copy.deepcopy(policy).eval()
    for param in reference.parameters():
        param.requires_grad = False
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr)

    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    print(f"preference pairs: {len(rows)} | beta {args.beta} | lr {args.lr}")
    step = 0
    for epoch in range(args.epochs):
        for row in rows:
            prompt_ids = tokenizer.encode(row["prompt"])
            chosen_ids = prompt_ids + tokenizer.encode(row["chosen"])
            rejected_ids = prompt_ids + tokenizer.encode(row["rejected"])
            chosen = torch.tensor([chosen_ids], device=args.device)
            rejected = torch.tensor([rejected_ids], device=args.device)
            with torch.no_grad():
                ref_chosen = sequence_logprob(reference, chosen, len(prompt_ids))
                ref_rejected = sequence_logprob(reference, rejected, len(prompt_ids))
            policy_chosen = sequence_logprob(policy, chosen, len(prompt_ids))
            policy_rejected = sequence_logprob(policy, rejected, len(prompt_ids))
            loss, chosen_reward, rejected_reward = dpo_loss(
                policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=args.beta
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            step += 1
            print(f"epoch {epoch + 1} step {step} | dpo loss {loss.item():.4f} "
                  f"| reward margin {(chosen_reward - rejected_reward).item():+.4f}")
    save_checkpoint(args.out, model=policy, optimizer=optimizer, step=step,
                    tokens_seen=info.get("tokens_seen", 0), extra={"stage": "dpo"})
    print(f"saved DPO checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
