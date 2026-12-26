"""Generate the 50M -> 10B size-ladder images (assets/*.png).

All numbers are computed by model_from_scratch.planning -- the image
can never drift from the code. Requires matplotlib (pip install
matplotlib). Footer carries credit/watermark + sources.

    python scripts/make_size_chart.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model_from_scratch.planning import ladder_table, rate_for_use_case  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FOOTER = ("AksharMind by XKaiiddo · Made in India · MIT License (own code) · "
          "Formulas: Chinchilla (Hoffmann et al. 2022, arXiv:2203.15556), "
          "6ND FLOPs, AdamW/ZeRO memory · GPU peaks: NVIDIA spec sheets · "
          "Full credits: CREDITS.md")
BG, FG, ACCENT, MUTED = "#101418", "#f2f4f8", "#ff8c42", "#9aa4b2"


def poster(rows):
    cols = ["Size", "Params", "Data", "Text", "Train FLOPs",
            "A100 hrs*", "Train mem", "bf16 / int4", "Pred. loss", "PPL"]
    cells = []
    for r in rows:
        cells.append([
            r["name"], f"{r['parameters']/1e6:,.0f}M",
            f"{r['dataset']['tokens']/1e9:.1f}B tok",
            f"{r['dataset']['text_gb_at_4_bytes_per_token']:.0f} GB",
            f"{r['training_flops']:.1e}",
            f"{r['gpu_hours']:,.0f}",
            f"{r['training_memory_no_zero']['gb_per_gpu']:.0f} GB",
            f"{r['inference_memory']['bf16_gb']:.1f} / "
            f"{r['inference_memory']['int4_gb']:.1f} GB",
            f"{r['prediction']['predicted_loss_nats']:.2f}",
            f"{r['prediction']['predicted_perplexity']:.1f}",
        ])
    fig, ax = plt.subplots(figsize=(16, 7.6), dpi=200)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG); ax.axis("off")
    ax.set_title("AksharMind Size Ladder — 50M to 10B Parameters\n"
                 "Dataset, compute, memory and predicted loss for every size "
                 "(Chinchilla-optimal 20 tokens/parameter)",
                 color=FG, fontsize=19, weight="bold", pad=28)
    table = ax.table(cellText=cells, colLabels=cols, loc="upper center", bbox=[0.02, 0.18, 0.96, 0.72],
                     cellLoc="center", colLoc="center")
    table.auto_set_font_size(False); table.set_fontsize(13.5)
    table.scale(1, 2.35)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#2a323c")
        if row == 0:
            cell.set_facecolor(ACCENT); cell.set_text_props(color="#101418", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#171d24"); cell.set_text_props(color=FG)
        else:
            cell.set_facecolor("#12171d"); cell.set_text_props(color=FG)
    ratings = "  ·  ".join(
        f"{r['name']}: Colab {rate_for_use_case(r['name'], 'free_colab')}, "
        f"Chatbot {rate_for_use_case(r['name'], 'chatbot')}" for r in rows[1::3])
    fig.text(0.5, 0.085, "*A100 GPU-hours at 35% MFU (assumption). Loss/PPL = "
             "Chinchilla fit estimate, not a guarantee.\nRatings — " + ratings,
             ha="center", color=MUTED, fontsize=11.5)
    fig.text(0.5, 0.025, FOOTER, ha="center", color=MUTED, fontsize=9.5, wrap=True)
    out = ROOT / "assets" / "size-ladder.png"
    fig.savefig(out, facecolor=BG, bbox_inches="tight")
    fig.savefig(ROOT / "assets" / "size-ladder.svg", facecolor=BG,
                bbox_inches="tight")
    plt.close(fig)
    return out


def curves(rows):
    params = [r["parameters"] / 1e9 for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), dpi=200)
    fig.patch.set_facecolor(BG)
    fig.suptitle("How everything scales: 50M → 10B parameters",
                 color=FG, fontsize=17, weight="bold")
    series = [
        ("Optimal data (B tokens)", [r["dataset"]["tokens"] / 1e9 for r in rows], True),
        ("Training memory, no ZeRO (GB)",
         [r["training_memory_no_zero"]["gb_per_gpu"] for r in rows], True),
        ("Predicted loss (nats)",
         [r["prediction"]["predicted_loss_nats"] for r in rows], False),
    ]
    for ax, (title, ys, logy) in zip(axes, series):
        ax.set_facecolor("#12171d")
        ax.plot(params, ys, "o-", color=ACCENT, lw=2.5, ms=7)
        for x, y, r in zip(params, ys, rows):
            ax.annotate(r["name"], (x, y), color=FG, fontsize=9,
                        xytext=(4, 6), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("Parameters (billions, log)",
                                           color=MUTED)
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, color=FG, fontsize=13)
        ax.tick_params(colors=MUTED)
        for spine in ax.spines.values():
            spine.set_color("#2a323c")
        ax.grid(color="#2a323c", lw=0.6)
    fig.text(0.5, 0.01, FOOTER, ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=[0, 0.06, 1, 0.92])
    out = ROOT / "assets" / "scaling-curves.png"
    fig.savefig(out, facecolor=BG, bbox_inches="tight")
    fig.savefig(ROOT / "assets" / "scaling-curves.svg", facecolor=BG,
                bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    rows = ladder_table()
    print(poster(rows))
    print(curves(rows))
