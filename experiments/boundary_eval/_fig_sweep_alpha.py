"""Boundary F1 against the grid step at alpha = 0.05 (representation frozen).

One panel per obstacle class.  Blue: IZGC's boundary F1 with the alpha-shape
boundary rebuilt at every step, averaged over twenty seeds, band = one standard
deviation.  Green: OD-DBSCAN on the same twenty seeds, same boundary rule, same
metric, so the two are directly comparable.  The triangle marks the best step
among those where ARI stays above 0.95; without that gate the Passage class
would report BF 0.709 at ARI 0.40, where both banks have collapsed into one
region.

The coarse pass covers 1.0-4.0 at 0.02; the 0.001 refinement around each
plateau is drawn on top of it.

    python _fig_sweep_alpha.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_alpha5.png")

CASES = ["roads", "river", "lake", "bridge"]
LABEL = {"roads": "Roads", "river": "River", "lake": "Lake", "bridge": "Passage"}
INK = "#1f2933"
BLUE = "#2f6fb3"
GREEN = "#1f7a5c"
GREY = "#c7ccd1"
ARI_GATE = 0.95


def load(case):
    parts = [pd.read_csv(EXP / "results_scan_dgafix_coarse20.csv")]
    f = EXP / f"results_scan_dgafix_fine_{case}.csv"
    if f.exists():
        parts.append(pd.read_csv(f))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.scene == case].drop_duplicates(["seed", "dg"])
    return d.groupby("dg").agg(BF=("BF", "mean"), BF_sd=("BF", "std"),
                               ARI=("ARI", "mean")).sort_index()


def main():
    od = pd.read_csv(EXP / "results_alpha5_od_main.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": "#9aa5b1", "axes.linewidth": 0.8,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.labelcolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.4), sharex=True, sharey=True)

    for ax, case in zip(axes.ravel(), CASES):
        g = load(case)
        ax.fill_between(g.index, g.BF - g.BF_sd, g.BF + g.BF_sd, color=BLUE,
                        alpha=0.15, lw=0, zorder=2)
        ax.plot(g.index, g.BF.values, color=BLUE, lw=1.5, zorder=3,
                label="IZGC, $\\alpha$ = 0.05")

        o = od[od.scene == case]["BF"]
        ax.axhline(o.mean(), color=GREEN, lw=1.1, ls="--", zorder=5,
                   label="OD-DBSCAN")
        ax.axhspan(o.mean() - o.std(), o.mean() + o.std(), color=GREEN,
                   alpha=0.12, lw=0, zorder=1)

        ok = g[g.ARI >= ARI_GATE]
        best = ok.BF.idxmax()
        ax.plot([best], [ok.BF.max()], marker="v", ms=4.4, color=BLUE,
                mec="white", mew=0.6, zorder=6)
        ax.set_title(LABEL[case], fontsize=9.5, pad=3)
        ax.grid(axis="y", color="#e4e7eb", lw=0.6, zorder=1)
        ax.annotate(f"best {best:.2f}: BF {ok.BF.max():.3f} vs {o.mean():.3f}",
                    xy=(0.03, 0.06), xycoords="axes fraction", fontsize=6.8,
                    color=INK)

    for ax in axes[-1]:
        ax.set_xlabel("grid step $\\Delta_g$ (units)")
    for ax in axes[:, 0]:
        ax.set_ylabel("boundary F1")
    axes[0, 0].set_ylim(0.25, 0.95)
    axes[0, 0].set_xlim(1.0, 4.0)
    axes[0, 0].legend(loc="lower right", fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, dpi=600, facecolor="white")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
