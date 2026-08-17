#!/usr/bin/env python3
"""Plot full-coverage D1 seed and product-fold stability."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "results/audit/part_correspondence_full.json").read_text())["d1"]


def main():
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), constrained_layout=True)
    colors = {"raw": "#777777", "part": "#56B4E9", "fused": "#009E73"}
    seeds = [row["seed"] for row in DATA["per_seed"]]
    for name, label in (("raw", "global"), ("part", "part only"), ("fused", "global + part")):
        values = [100 * row[name] for row in DATA["per_seed"]]
        axes[0].plot(seeds, values, marker="o", linewidth=1.8, color=colors[name], label=label)
    axes[0].set_xticks(seeds)
    axes[0].set_ylim(55, 71)
    axes[0].set_ylabel("D1 accuracy (%)")
    axes[0].set_xlabel("training seed")
    axes[0].set_title("(a) Full 94-video runs")
    axes[0].grid(axis="y", color="#DDDDDD", linewidth=0.6)
    axes[0].legend(frameon=False, loc="lower right")

    folds = DATA["folds_pooled_over_seeds"]
    for row in folds:
        y0, y1 = 100 * row["raw"], 100 * row["fused"]
        axes[1].plot([0, 1], [y0, y1], color="#B0BEC5", linewidth=1.2, zorder=1)
        axes[1].scatter([0], [y0], color=colors["raw"], s=24, zorder=2)
        axes[1].scatter([1], [y1], color=colors["fused"], s=24, zorder=2)
        label_offset = 0.55 if row["fold"] == 0 else (-0.55 if row["fold"] == 4 else 0.0)
        axes[1].text(0.965, y1 + label_offset, f"F{row['fold']}", va="center", ha="right",
                     fontsize=7, color="#455A64", fontweight="bold")
    axes[1].set_xticks([0, 1], ["global", "global + part"])
    axes[1].set_ylim(47, 77)
    axes[1].set_title("(b) Every held-out product fold improves")
    axes[1].grid(axis="y", color="#DDDDDD", linewidth=0.6)
    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / f"figures/fig_d1_stability.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
