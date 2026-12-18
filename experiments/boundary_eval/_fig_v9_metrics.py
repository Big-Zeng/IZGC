"""Every configuration measured against OD-DBSCAN, scene by scene.

Two heat maps, rows are the four obstacle classes and columns the seven
configurations, both expressed as a difference from OD-DBSCAN so that the
question "is anything better than the strong baseline, and where" can be read
off a single cell.  Green always means better than OD-DBSCAN, in both panels.

    python _fig_v9_metrics.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_v9_metrics.png")

CASES = [("roads", "Roads"), ("river", "River"), ("lake", "Lake"),
         ("passage", "Passage")]
CONFIGS = [("izgc", "IZGC\ncontours"), ("izgc_a", r"IZGC" + "\n" + r"$\alpha$=0.05"),
           ("OD-OPTICS", "OD\nOPTICS"), ("OD-Agglo", "OD\nAgglo"),
           ("OD-Spectral", "OD\nSpectral"),
           ("DBSCAN-Euclid", "DBSCAN\nEuclid")]


def _panel(ax, M, title, fmt, better_low=False, vlim=None):
    cmap = plt.get_cmap("RdYlGn_r" if better_low else "RdYlGn")
    v = float(vlim) if vlim else (np.nanmax(np.abs(M)) or 1.0)
    im = ax.imshow(M, cmap=cmap, vmin=-v, vmax=v, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isfinite(M[i, j]):
                continue
            shade = abs(M[i, j]) / v if v else 0.0
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center",
                    fontsize=6.4, color="white" if shade > 0.72 else "#1a1a1a")
    ax.set_xticks(range(len(CONFIGS)))
    ax.set_xticklabels([c[1] for c in CONFIGS], fontsize=6.8)
    ax.set_yticks(range(len(CASES)))
    ax.set_yticklabels([c[1] for c in CASES], fontsize=7.4)
    ax.set_title(title, fontsize=8.5, pad=4)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    ax.tick_params(length=0)
    return im


def main():
    d = pd.read_csv(EXP / "results_v9_main.csv")
    g = d.groupby(["scene", "config"])[["BF", "BOR", "HD95"]].mean()

    M_bf = np.full((len(CASES), len(CONFIGS)), np.nan)
    M_bor = np.full_like(M_bf, np.nan)
    for i, (case, _) in enumerate(CASES):
        base = g.loc[(case, "OD-DBSCAN")]
        for j, (cfg, _) in enumerate(CONFIGS):
            if (case, cfg) not in g.index:
                continue
            r = g.loc[(case, cfg)]
            M_bf[i, j] = r.BF - base.BF
            M_bor[i, j] = 100 * (r.BOR - base.BOR)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.05),
                             gridspec_kw=dict(wspace=0.30, width_ratios=[1, 1]))
    im0 = _panel(axes[0], M_bf, r"(a) boundary F1 $-$ OD-DBSCAN", "{:+.3f}")
    im1 = _panel(axes[1], M_bor, r"(b) barrier overlap $-$ OD-DBSCAN (pt)",
                 "{:+.1f}", better_low=True, vlim=12.0)
    axes[1].set_yticklabels([])          # the rows are shared with panel (a)
    for ax, im in ((axes[0], im0), (axes[1], im1)):
        cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.020)
        cb.ax.tick_params(labelsize=6.2, length=2)
        cb.outline.set_linewidth(0.4)

    fig.text(0.5, -0.045, "green = better than OD-DBSCAN, red = worse; "
             "cells are means over 20 seeds; (b) saturates at 12 pt",
             fontsize=6.8, ha="center", color="#444444")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT, dpi=600, bbox_inches="tight")
    print("wrote", OUT)
    print(pd.DataFrame(M_bf, index=[c[1] for c in CASES],
                       columns=[c[0] for c in CONFIGS]).round(3).to_string())
    print()
    print(pd.DataFrame(M_bor, index=[c[1] for c in CASES],
                       columns=[c[0] for c in CONFIGS]).round(1).to_string())


if __name__ == "__main__":
    main()
