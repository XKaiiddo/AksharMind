"""Plan a model before you train it: data, compute, memory, prediction.

Examples:
    python scripts/plan_model.py --size 100M
    python scripts/plan_model.py --size 7B --tokens-per-parameter 100 --gpu H100
    python scripts/plan_model.py --ladder

Every number comes from model_from_scratch.planning formulas with the
assumptions printed. Credits: CREDITS.md.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from model_from_scratch.planning import SIZE_LADDER, ladder_table, plan


def show(name, r):
    d, p = r["dataset"], r["prediction"]
    print(f"\n=== {name}: {r['parameters']:,} parameters ===")
    print(f"dataset        : {d['tokens']/1e9:.2f}B tokens "
          f"({d['tokens_per_parameter']:.0f}/param, {d['rating']})")
    print(f"                 ~{d['text_gb_at_4_bytes_per_token']:.1f} GB raw text "
          f"(at 4 bytes/token assumption)")
    print(f"training FLOPs : {r['training_flops']:.3e}  (C ~= 6*N*D)")
    print(f"{r['gpu']} time      : {r['gpu_hours']:,.1f} GPU-hours "
          f"at MFU {r['mfu_assumption']} "
          f"({r['wall_clock_days_1_gpu']:.1f} days on 1 GPU)")
    print(f"example cost   : ${r['example_cost_usd']:,.0f} "
          f"(illustrative price -- check your provider)")
    print(f"train memory   : {r['training_memory_no_zero']['gb_per_gpu']:.1f} GB "
          f"(AdamW mixed precision, no ZeRO, excl. activations)")
    inf = r["inference_memory"]
    print(f"inference      : bf16 {inf['bf16_gb']:.2f} GB / int8 {inf['int8_gb']:.2f} GB "
          f"/ int4 {inf['int4_gb']:.2f} GB weights")
    print(f"KV cache       : {r['kv_cache_gb_full_context_batch1']:.3f} GB "
          f"(full context, batch 1, bf16)")
    print(f"decode speed   : <= {r['decode_tok_s_upper_bound_bf16']:,.0f} tok/s "
          f"batch-1 upper bound on {r['gpu']} (bandwidth-bound)")
    print(f"predicted loss : {p['predicted_loss_nats']:.3f} nats, "
          f"perplexity {p['predicted_perplexity']:.2f} (Chinchilla estimate)")
    print(f"peak LR start  : {r['suggested_peak_lr_heuristic']:.2e} (heuristic, sweep it)")
    print(f"batch tokens   : {r['suggested_batch_tokens_heuristic']:,} (heuristic)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", default="100M",
                    choices=[s.name for s in SIZE_LADDER])
    ap.add_argument("--tokens-per-parameter", type=float, default=20.0)
    ap.add_argument("--gpu", default="A100", choices=["T4", "A100", "H100"])
    ap.add_argument("--ladder", action="store_true", help="print 50M-10B table")
    args = ap.parse_args()
    if args.ladder:
        for row in ladder_table(args.tokens_per_parameter, args.gpu):
            show(row["name"], row)
            print(f"capability     : {row['capability_prediction']}")
            print(f"best for       : {row['best_for']}")
    else:
        preset = next(s for s in SIZE_LADDER if s.name == args.size)
        show(preset.name, plan(preset.config, args.tokens_per_parameter, args.gpu))
        print(f"capability     : {preset.capability}")
        print(f"best for       : {preset.best_for}")


if __name__ == "__main__":
    main()
