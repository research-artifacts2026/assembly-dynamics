#!/usr/bin/env python3
"""Rebuild Figure 5 with legends outside the data region."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
NAVY = "#17324D"
MUTED = "#667785"
GRID = "#DCE4E9"
GLOBAL = "#7B8085"
RAW = "#E47C27"
LEARNED = "#3E73B9"
PART = "#38866D"


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.20, top=0.77, wspace=0.28)

    fractions = np.array([10, 25, 50, 100])
    part_mean = np.array([65.90, 64.29, 65.43, 65.33])
    part_sd = np.array([2.35, 0.40, 1.82, 1.17])
    fused_mean = np.array([66.10, 66.10, 66.76, 67.62])
    fused_sd = np.array([0.27, 0.27, 1.43, 0.94])

    ax = axes[0]
    ax.axhline(58.29, color=GLOBAL, linestyle="--", linewidth=1.4)
    ax.errorbar(fractions, fused_mean, yerr=fused_sd, color=LEARNED, marker="o",
                linewidth=1.8, markersize=4.5, capsize=2.5)
    ax.errorbar(fractions, part_mean, yerr=part_sd, color=PART, marker="s",
                linewidth=1.8, markersize=4.3, capsize=2.5)
    ax.text(101.5, fused_mean[-1], "global + part", color=LEARNED, va="center",
            fontsize=7.6, fontweight="bold")
    ax.text(101.5, part_mean[-1] - 0.25, "part only", color=PART, va="center",
            fontsize=7.6, fontweight="bold")
    ax.text(101.5, 58.29, "global", color=GLOBAL, va="center", fontsize=7.4)
    ax.set_title("(a) Annotation efficiency", loc="left", color=NAVY)
    ax.set_xlabel("Privileged training frames (%)")
    ax.set_ylabel("D1 accuracy (%)")
    ax.set_xticks(fractions)
    ax.set_xlim(5, 124)
    ax.set_ylim(55, 71)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    labels = ["DINOv2-B", "DINOv2-L"]
    x = np.arange(2)
    width = 0.24
    global_scores = [59.43, 58.29]
    raw_scores = [66.00, 66.86]
    learned_scores = [68.00, 67.62]
    learned_sd = [1.53, 0.94]
    ax.bar(x - width, global_scores, width, color=GLOBAL, label="Clip-global")
    ax.bar(x, raw_scores, width, color=RAW, label="Fixed raw composite")
    ax.bar(x + width, learned_scores, width, color=LEARNED, label="PartMetric")
    ax.errorbar(x + width, learned_scores, yerr=learned_sd, fmt="none",
                ecolor=NAVY, elinewidth=1.2, capsize=3, zorder=4)
    ax.set_title("(b) Fixed-composite comparison", loc="left", color=NAVY)
    ax.set_ylabel("D1 accuracy (%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(55, 71)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=3,
              frameon=False, handlelength=1.2, columnspacing=1.0)

    fig.text(
        0.5,
        0.94,
        "On IKEA-Bench, limited labels recover most performance; the residual gain is uncertain",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=NAVY,
    )
    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / f"fig_tmlr_efficiency_backbone.{suffix}", dpi=300,
                    bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
