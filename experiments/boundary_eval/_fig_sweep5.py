"""Grid-step response of IZGC+barrier on the four obstacle classes (Figure 11).

Two curves per panel, because the sweep answers two questions and they do not
have the same answer.  The thick blue line is boundary F1, the metric this
section reports; the thin red line is ARI, drawn on the right axis.  Both are
averaged over the same five validation seeds -- boundary F1 is walked at 0.05,
ARI at 0.001 -- and smoothed over a short window so that the staircase the
metrics produce at this many seeds does not hide the trend.

The dashed rule marks the selected step, 1.85, where the four boundary curves
peak.  ARI is still climbing there, and the figure is drawn so that trade-off is
visible rather than hidden.

    python _fig_sweep5.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_11.png")

CASES = ["roads", "river", "lake", "bridge"]
LABEL = {"roads": "Roads", "river": "River", "lake": "Lake", "bridge": "Passage"}
INK = "#1f2933"
BLUE = "#2f6fb3"
RED = "#c0392b"


def main():
    params = json.load(open(EXP / "params_barrier_v5.json", encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": "#9aa5b1", "axes.linewidth": 0.8,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.labelcolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.5), sharex=True)
    twins = []
    for ax, case in zip(axes.ravel(), CASES):
        reg = pd.read_csv(EXP / f"results_sweep5_bf_{case}.csv")
        gb = reg.groupby("dg")["BF"].mean()
        fine = pd.read_csv(EXP / f"results_sweep5_{case}.csv")
        ga = fine.groupby("dg")["score"].mean()
        if case == "bridge":              # the fine sweep scores boundary F1 there
            ga = reg.groupby("dg")["ARI"].mean()
        dg = float(params[f"{case}|IZGC+barrier"]["params"]["grid_size"])

        ax.plot(gb.index, gb.rolling(5, center=True, min_periods=1).mean(),
                color=BLUE, lw=1.7, label="boundary F1")
        ax.set_ylim(0.2, 0.95)
        ax.set_xlim(1.0, 4.0)
        ax.grid(axis="y", color="#e4e7eb", lw=0.6)
        ax.set_title(LABEL[case], fontsize=9.5, pad=3)
        ax.set_ylabel("boundary F1", color=BLUE)
        ax.tick_params(axis="y", colors=BLUE)

        # window scales with the sampling: 151 steps is 0.15 units on the fine
        # sweep and wider than the whole coarse one
        w = max(3, len(ga) // 30)
        twin = ax.twinx()
        twin.plot(ga.index, ga.rolling(w, center=True, min_periods=1).mean(),
                  color=RED, lw=1.1, alpha=0.9, label="ARI")
        twin.set_ylim(0.2, 1.02)
        twin.tick_params(axis="y", colors=RED, labelsize=7)
        twin.spines["right"].set_color("#dcb3ad")
        twin.set_ylabel("")
        twins.append(twin)

        ax.axvline(dg, color="#7b8794", lw=0.8, ls="--")
        ax.annotate(f"$\\Delta_g$ = {dg:g}", xy=(dg + 0.08, 0.255),
                    fontsize=7.5, color=INK, va="center")

        ax.set_zorder(twin.get_zorder() + 1)
        ax.patch.set_visible(False)

    for ax in axes[-1]:
        ax.set_xlabel("grid step $\\Delta_g$ (units)")
    axes[0, 0].legend(handles=[axes[0, 0].lines[0], twins[0].lines[0]],
                      labels=["boundary F1 (left)", "ARI (right)"],
                      loc="lower right", fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, dpi=600, facecolor="white")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
