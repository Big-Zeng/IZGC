"""How the proposed metrics relate to obstacle compliance.

Twelve cells (four cases x three configurations: IZGC+contour, IZGC+alpha,
OD+alpha), twenty seeds each.  On every panel the horizontal axis is BOR, the
share of the barrier covered by a region, and the vertical axis is one of the
candidate metrics.  A metric that can stand in for obstacle compliance should
show a clear trend here; the Spearman coefficient is printed in the corner.

    python _fig_metric_relations.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_metricset.png")

CASES = ["roads", "river", "lake", "bridge"]
LABEL = {"roads": "Roads", "river": "River", "lake": "Lake", "bridge": "Passage"}
COLOUR = {"roads": "#2f6fb3", "river": "#c0392b", "lake": "#1f7a5c",
          "bridge": "#c98a1b"}
MARK = {"contour": "o", "izgc-alpha": "s", "od-alpha": "^"}
PANELS = [("BF", "boundary F1"), ("IoU", "IoU"), ("ARI", "ARI"),
          ("HD95", "HD95 (% diag)")]
INK = "#1f2933"


def main():
    d = pd.read_csv(EXP / "results_metricset_probe.csv")
    g = d.groupby(["scene", "config"])[["BF", "IoU", "ARI", "HD95", "BOR"]].mean()
    g = g.reset_index()
    g["BOR"] = 100 * g["BOR"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": "#9aa5b1", "axes.linewidth": 0.8,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.labelcolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.3))
    for ax, (key, name) in zip(axes.ravel(), PANELS):
        for case in CASES:
            s = g[g.scene == case]
            for cfg, mk in MARK.items():
                r = s[s.config == cfg]
                ax.scatter(r["BOR"], r[key], s=26, marker=mk,
                           facecolor=COLOUR[case] if cfg != "contour" else "white",
                           edgecolor=COLOUR[case], linewidth=1.0, zorder=3)
        rho, p = spearmanr(g["BOR"], g[key])
        ax.set_xlabel("BOR (%), share of the barrier covered")
        ax.set_ylabel(name)
        ax.grid(color="#e4e7eb", lw=0.6, zorder=0)
        ax.annotate(f"$\\rho$ = {rho:+.2f}   p = {p:.3f}", xy=(0.97, 0.04),
                    xycoords="axes fraction", ha="right", fontsize=7.5, color=INK)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=COLOUR[c],
                      label=LABEL[c]) for c in CASES]
    handles += [Line2D([], [], marker="o", ls="", mfc="#7b8794", mec="#7b8794",
                       label="contour"),
                Line2D([], [], marker="s", ls="", mfc="#7b8794", mec="#7b8794",
                       label="IZGC + $\\alpha$"),
                Line2D([], [], marker="^", ls="", mfc="#7b8794", mec="#7b8794",
                       label="OD + $\\alpha$")]
    axes[0, 0].legend(handles=handles, fontsize=6.0, frameon=False, ncol=2,
                      loc="upper right", handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, dpi=600, facecolor="white")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
