"""Pretrain a model from random weights on token binaries.

Smoke test (CPU, minutes):
    python scripts/prepare_data.py --files examples/sample_text.txt \
        --tokenizer byte --out-dir data/tiny
    python scripts/train.py --config configs/tiny-byte.json \
        --data-dir data/tiny --max-steps 50 --batch-size 4 --seq-len 128

Real run shape (GPU): bigger config, billions of tokens, checkpoint often,
resume after every disconnect. See docs/05-pretraining.md before spending
money or a weekend on a run.
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

import torch  # noqa: E402

from model_from_scratch import (  # noqa: E402
    LanguageModel,
    ModelConfig,
    TokenDataset,
    build_optimizer,
    learning_rate_at,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)


@torch.no_grad()
def evaluate(model, dataset, *, batch_size, seq_len, batches, device, autocast_dtype):
    model.eval()
    losses = []
    generator = torch.Generator().manual_seed(1234)  # same val windows each time
    for _ in range(batches):
        x, y = dataset.get_batch(batch_size, seq_len, device, generator)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            _, loss, _ = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tiny-byte.json")
    parser.add_argument("--data-dir", default="data/tiny")
    parser.add_argument("--out", default="checkpoints/latest.pt")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8, help="Micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--peak-lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--grad-checkpointing", action="store_true",
                        help="Trade ~30% speed for much lower activation memory")
    parser.add_argument("--compile", action="store_true", help="torch.compile the model")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    config = ModelConfig.load(args.config)
    if args.seq_len > config.max_seq_len:
        raise SystemExit(
            f"--seq-len {args.seq_len} exceeds config max_seq_len {config.max_seq_len}"
        )

    data_dir = Path(args.data_dir)
    train_data = TokenDataset(data_dir / "train.bin", config.vocab_size)
    val_data = TokenDataset(data_dir / "val.bin", config.vocab_size)
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"device            : {device}")
    print(f"parameters        : {config.parameter_count():,}")
    print(f"train tokens      : {len(train_data):,} | val tokens: {len(val_data):,}")
    print(f"tokens/step       : {tokens_per_step:,} "
          f"(batch {args.batch_size} x accum {args.grad_accum} x seq {args.seq_len})")
    print(f"planned tokens    : {tokens_per_step * args.max_steps:,}")
    expected_step0 = math.log(config.vocab_size)
    print(f"expected step-0 loss ~ ln(vocab) = {expected_step0:.2f} "
          "(much higher = bad init, much lower = label leakage)")

    model = LanguageModel(config).to(device)
    model.gradient_checkpointing = args.grad_checkpointing
    optimizer = build_optimizer(model, peak_lr=args.peak_lr,
                                weight_decay=args.weight_decay, device=device)

    # bf16 needs no loss scaler; fp16 does. CPU trains in fp32.
    autocast_dtype = None
    scaler = None
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            autocast_dtype = torch.bfloat16
        else:
            autocast_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda")

    start_step, tokens_seen = 0, 0
    if args.resume:
        model, info = load_checkpoint(args.resume, device=device,
                                      optimizer=optimizer, scaler=scaler)
        model.gradient_checkpointing = args.grad_checkpointing
        start_step, tokens_seen = info["step"], info["tokens_seen"]
        print(f"resumed           : step {start_step}, {tokens_seen:,} tokens seen")
        if model.config.to_dict() != config.to_dict():
            raise SystemExit("Checkpoint config does not match --config; refusing to mix them")

    total_schedule_steps = start_step + args.max_steps
    effective_warmup = min(args.warmup_steps, max(1, total_schedule_steps // 10))
    if effective_warmup != args.warmup_steps:
        print(f"warmup adjusted   : {args.warmup_steps} -> {effective_warmup} steps "
              "(warmup must be shorter than the run)")
    train_model = torch.compile(model) if args.compile else model
    model.train()
    running_loss, running_count = 0.0, 0
    started = time.time()

    for step in range(start_step, start_step + args.max_steps):
        lr = learning_rate_at(
            step, peak_lr=args.peak_lr, min_lr=args.min_lr,
            warmup_steps=effective_warmup,
            total_steps=total_schedule_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        for _ in range(args.grad_accum):
            x, y = train_data.get_batch(args.batch_size, args.seq_len, device)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                                enabled=autocast_dtype is not None):
                _, loss, _ = train_model(x, y)
            scaled = loss / args.grad_accum
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            running_loss += float(loss.item())
            running_count += 1

        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        tokens_seen += tokens_per_step
        done = step - start_step + 1
        if done % args.log_every == 0 or done == 1:
            elapsed = time.time() - started
            tok_s = tokens_per_step * done / max(elapsed, 1e-9)
            print(f"step {step + 1:>7,} | loss {running_loss / running_count:.4f} | "
                  f"lr {lr:.2e} | grad {float(grad_norm):.2f} | "
                  f"{tok_s:,.0f} tok/s | {tokens_seen / 1e6:.1f}M tokens")
            running_loss, running_count = 0.0, 0

        if done % args.eval_every == 0:
            val_loss = evaluate(model, val_data, batch_size=args.batch_size,
                                seq_len=args.seq_len, batches=args.eval_batches,
                                device=device, autocast_dtype=autocast_dtype)
            print(f"  val loss {val_loss:.4f} | perplexity {math.exp(min(val_loss, 20)):.1f}")
        if done % args.save_every == 0:
            save_checkpoint(args.out, model=model, optimizer=optimizer,
                            scaler=scaler, step=step + 1, tokens_seen=tokens_seen)
            print(f"  checkpoint saved -> {args.out} (step {step + 1})")

    save_checkpoint(args.out, model=model, optimizer=optimizer, scaler=scaler,
                    step=start_step + args.max_steps, tokens_seen=tokens_seen)
    val_loss = evaluate(model, val_data, batch_size=args.batch_size,
                        seq_len=args.seq_len, batches=args.eval_batches,
                        device=device, autocast_dtype=autocast_dtype)
    print(f"done. final val loss {val_loss:.4f} | perplexity {math.exp(min(val_loss, 20)):.1f}")
    print(f"checkpoint        : {args.out}")
    print("Next: python scripts/generate.py --checkpoint "
          f"{args.out} --tokenizer byte --prompt \"Hello\"")


if __name__ == "__main__":
    main()
