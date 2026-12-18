"""Boundary F1 and barrier overlap on the four geometrically hard scenes.

Left: boundary F1 at the 1.5-unit tolerance, by case and configuration.
Right: share of the water body covered by a reconstructed region.  The two
panels disagree by construction -- F1 rewards a boundary that sits on the truth,
BOR rewards one that stays out of the water -- and the disagreement is the point
of the figure.

    python _fig_v7_metrics.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_v7_metrics.png")
CASES = [("delta", "Delta"), ("fjord", "Fjord"), ("spit", "Spit"),
         ("fork", "Fork")]
CONFIGS = [("izgc", "contour", "#c0392b"), ("izgc_a", "alpha", "#2f6f9f"),
           ("od", "OD-DBSCAN", "#8a8a8a")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
})


def main():
    d = pd.read_csv(EXP / "results_v7_main.csv")
    g = d.groupby(["scene", "config"])[["BF", "BOR", "HD95", "ARI"]].mean()

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
    x = np.arange(len(CASES))
    w = 0.26

    for ax, metric, ylab, scale in (
            (axes[0], "BF", r"boundary F1$_\alpha$ ($\uparrow$)", 1.0),
            (axes[1], "BOR", "water covered by a region, % ($\\downarrow$)", 100.0)):
        for i, (cfg, lab, col) in enumerate(CONFIGS):
            vals = [scale * g.loc[(case, cfg), metric] for case, _ in CASES]
            ax.bar(x + (i - 1) * w, vals, w, color=col, edgecolor="white",
                   lw=0.5, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in CASES])
        ax.set_ylabel(ylab)
        ax.tick_params(length=2.5)

    axes[0].set_ylim(0.55, 0.95)
    axes[0].set_title("(a) distance to the boundary", fontsize=8.5, pad=5)
    axes[0].legend(frameon=False, fontsize=7.5, ncols=3, loc="upper left")
    axes[1].set_title("(b) respect for the water body", fontsize=8.5, pad=5)

    fig.tight_layout(pad=0.4, w_pad=1.4)
    fig.savefig(OUT, dpi=600, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
