"""Plan a training run from measured throughput -- no brochure numbers.

    python scripts/compute_plan.py --config configs/flagship-100m.json \
        --tokens 10000000000 --tokens-per-second 25000 --price-per-hour 0.50

Measure tokens/second with a 100-step run on your hardware first, then plan.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from model_from_scratch import (  # noqa: E402
    ModelConfig,
    chinchilla_tokens,
    estimate_cost,
    estimate_hours,
    training_flops,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tokens", type=float, required=True)
    parser.add_argument("--tokens-per-second", type=float, required=True)
    parser.add_argument("--price-per-hour", type=float, default=0.0)
    args = parser.parse_args()

    config = ModelConfig.load(args.config)
    params = config.parameter_count()
    tokens = int(args.tokens)
    print(f"parameters        : {params:,} (active {config.active_parameter_count():,})")
    print(f"planned tokens    : {tokens:,} ({tokens / params:.1f} tokens/parameter)")
    print(f"Chinchilla tokens : {chinchilla_tokens(params):,.0f} (20/parameter)")
    print(f"training FLOPs    : {training_flops(params, tokens):.3e}  (6*N*D)")
    hours = estimate_hours(tokens, args.tokens_per_second)
    print(f"estimated time    : {hours:.1f} hours at {args.tokens_per_second:,.0f} tok/s")
    if args.price_per_hour:
        cost = estimate_cost(tokens, args.tokens_per_second, args.price_per_hour)
        print(f"estimated cost    : {cost:.2f} at {args.price_per_hour}/hour")
    print("note: estimate only -- disconnects, eval and checkpointing add time.")


if __name__ == "__main__":
    main()
