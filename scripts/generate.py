"""Generate text from a checkpoint.

    python scripts/generate.py --checkpoint checkpoints/latest.pt \
        --tokenizer byte --prompt "The capital of France is"

    python scripts/generate.py --checkpoint checkpoints/sft.pt \
        --tokenizer tokenizer/tokenizer.json --chat --prompt "Hello!"
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402

from model_from_scratch import load_checkpoint, render_chat  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="byte", help="'byte' or tokenizer.json path")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--chat", action="store_true",
                        help="Wrap the prompt in the chat template (for SFT models)")
    parser.add_argument("--system", default="You are a helpful assistant.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    model, info = load_checkpoint(args.checkpoint, device=device)
    if model.config.vocab_size != tokenizer.vocab_size:
        raise SystemExit(
            f"Vocab mismatch: model expects {model.config.vocab_size}, "
            f"tokenizer has {tokenizer.vocab_size}. Wrong tokenizer for this checkpoint."
        )

    if args.chat:
        text = render_chat(
            [{"role": "system", "content": args.system},
             {"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode_with_specials(text)
        stop_id = tokenizer.token_id("<|im_end|>")
    else:
        prompt_ids = tokenizer.encode(args.prompt)
        stop_id = tokenizer.eos_id

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    started = time.time()
    out, finish_reason = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=stop_id,
    )
    elapsed = time.time() - started
    new_ids = out[0, len(prompt_ids):].tolist()
    print(tokenizer.decode(new_ids, skip_specials=True))
    print(f"\n[finish_reason={finish_reason} | {len(new_ids)} tokens | "
          f"{len(new_ids) / max(elapsed, 1e-9):.1f} tok/s | "
          f"checkpoint step {info['step']}]")
    if finish_reason == "length":
        print("[note: token budget ran out -- this reply is truncated, "
              "even if it looks complete]")


if __name__ == "__main__":
    main()
