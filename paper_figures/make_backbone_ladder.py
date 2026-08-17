"""Create a two-panel D1 backbone and CLIP token-sensitivity figure."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent
NAVY = "#30475E"
CORAL = "#DF7857"
TEAL = "#27998B"
GOLD = "#D8A128"
GRID = "#D9D7D1"


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.05), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.12, 1.0]})

    ax = axes[0]
    labels = ["pre-LN\nprojected", "post-LN\nprojected", "post-LN\nhidden"]
    x = np.arange(3)
    ax.axhline(62.57, color=NAVY, linestyle=(0, (4, 3)), linewidth=1.3,
               label="global (62.57)")
    series = [
        ("frame centroid", [64.00, 63.43, 63.71], CORAL, "o"),
        ("fixed composite", [64.00, 61.71, 62.57], TEAL, "s"),
        ("nearest only", [63.14, 64.57, 64.57], GOLD, "D"),
    ]
    for name, values, color, marker in series:
        ax.plot(x, values, color=color, marker=marker, linewidth=1.7,
                markersize=4.5, label=name)
        for xx, value in zip(x, values):
            ax.annotate(f"{value:.2f}", (xx, value), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=6.8, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylim(60.8, 65.25)
    ax.set_ylabel("D1 top-1 accuracy (%)")
    ax.set_title("(a) CLIP-B/32: token-definition sensitivity", loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.9, loc="lower left", ncol=2,
              columnspacing=0.9, handlelength=2.3)

    ax = axes[1]
    stages = ["global", "frame\ncentroid", "raw patch\nset"]
    x = np.arange(3)
    b = [59.43, 65.14, 66.00]
    l = [58.29, 64.57, 66.86]
    ax.plot(x, b, color=NAVY, marker="o", linewidth=2.0, markersize=5.0, label="DINOv2-B")
    ax.plot(x, l, color=TEAL, marker="s", linewidth=2.0, markersize=5.0, label="DINOv2-L")
    for values, color, offsets in ((b, NAVY, [5, 5, -15]), (l, TEAL, [-13, -14, 7])):
        for xx, value, offset in zip(x, values, offsets):
            ax.annotate(f"{value:.2f}", (xx, value), xytext=(0, offset),
                        textcoords="offset points", ha="center", fontsize=7.0, color=color)
    ax.annotate("+5.71", xy=(0.52, 62.7), color=NAVY, fontsize=7.0, weight="bold")
    ax.annotate("+6.29", xy=(0.52, 61.3), color=TEAL, fontsize=7.0, weight="bold")
    ax.set_xticks(x, stages)
    ax.set_ylim(57.0, 68.3)
    ax.set_title("(b) DINO: delayed-pooling ladder", loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.2, loc="lower right")

    fig.savefig(OUT / "fig_backbone_ladder.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_backbone_ladder.png", dpi=320, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
