"""Print exact parameter count and KV-cache size for a config.

Example:
    python scripts/count_params.py configs/flagship-100m.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from model_from_scratch import ModelConfig  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to a model config JSON")
    args = parser.parse_args()

    config = ModelConfig.load(args.config)
    params = config.parameter_count()
    print(f"config            : {args.config}")
    print(f"parameters        : {params:,}  (~{params / 1e6:.1f}M)")
    active = config.active_parameter_count()
    if active != params:
        print(f"active per token  : {active:,}  (~{active / 1e6:.1f}M, MoE top-{config.experts_per_token} of {config.num_experts})")
    print(f"weights bf16      : {params * 2 / 1e6:.1f} MB")
    print(f"weights fp32      : {params * 4 / 1e6:.1f} MB")
    print(
        "KV cache / token  : "
        f"{config.kv_cache_bytes_per_token() / 1024:.1f} KiB (bf16), "
        f"{config.kv_cache_bytes_per_token() * config.max_seq_len / 1e6:.1f} MB "
        f"at full {config.max_seq_len} context"
    )
    print(f"Chinchilla tokens : ~{params * 20 / 1e9:.2f}B (20 tokens/parameter)")
    print("Small models are usually overtrained past Chinchilla on purpose:")
    print("training cost is paid once, inference cost is paid forever.")


if __name__ == "__main__":
    main()
