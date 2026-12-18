"""The four boundary metrics side by side, one panel per metric.

Three configurations, same scenes, same twenty seeds:

* IZGC + contour  -- the method as reported in the paper (v5 main table);
* IZGC + alpha    -- same labels, boundary rebuilt with `_polygonise(0.05)`;
* OD + alpha      -- OD-DBSCAN, its own labels, the same boundary call.

Bars are the mean over seeds, whiskers one standard deviation.  The point of the
figure is the gap between the first pair of bars and the flatness between the
second pair: the alpha envelope throws away the zeros, so BOR and HD95 lose the
constraint, while the two methods then become indistinguishable from each other.

    python _fig_alpha_metrics.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_alpha5_metrics.png")

CASES = ["roads", "river", "lake", "bridge"]
LABEL = {"roads": "Roads", "river": "River", "lake": "Lake", "bridge": "Passage"}
INK = "#1f2933"
C_CONTOUR = "#2f6fb3"
C_ALPHA = "#9cc3e5"
C_OD = "#8d99a6"
AREAS = [("BOR", "BOR (%)", 100.0), ("UCA", "UCA (%)", 1.0),
         ("BF", "boundary F1", 1.0), ("HD95", "HD95 (% diag)", 1.0)]


def stats(df, key, scale):
    g = df.groupby("scene")[key]
    return (g.mean() * scale).reindex(CASES), (g.std() * scale).reindex(CASES)


def main():
    v5 = pd.read_csv(EXP / "results_barrier_v5_main.csv")
    v5 = v5[v5.method == "IZGC+barrier"]
    iz = pd.read_csv(EXP / "results_scan_dgafix_coarse20.csv")
    od = pd.read_csv(EXP / "results_alpha5_od_main.csv")

    picks = {"roads": 2.14, "river": 2.095, "lake": 1.92, "bridge": 1.71}
    frames = []
    for c in CASES:
        f = EXP / f"results_scan_dgafix_fine_{c}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    fine = pd.concat(frames, ignore_index=True) if frames else iz.iloc[:0]
    iz = pd.concat([iz, fine], ignore_index=True).drop_duplicates(["scene", "seed", "dg"])
    iz_sel = pd.concat([iz[(iz.scene == c) & np.isclose(iz.dg, d)]
                        for c, d in picks.items()], ignore_index=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": "#9aa5b1", "axes.linewidth": 0.8,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.labelcolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.3))
    w = 0.27
    x = np.arange(len(CASES))

    for ax, (key, name, scale) in zip(axes.ravel(), AREAS):
        series = [("IZGC + contour", v5, C_CONTOUR, None),
                  ("IZGC + $\\alpha$", iz_sel, C_ALPHA, None),
                  ("OD-DBSCAN + $\\alpha$", od, C_OD, "///")]
        top = 0.0
        for i, (label, df, colour, hatch) in enumerate(series):
            m, s = stats(df, key, scale)
            top = max(top, float((m + s).max()))
            ax.bar(x + (i - 1) * w, m.values, w, yerr=s.values, color=colour,
                   edgecolor="white", linewidth=0.5, hatch=hatch,
                   error_kw=dict(lw=0.7, capsize=1.6, ecolor="#5a6672"),
                   label=label, zorder=3)
        ax.set_ylim(0, top * 1.18)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[c] for c in CASES], fontsize=8)
        ax.set_title(name, fontsize=9.5, pad=3)
        ax.grid(axis="y", color="#e4e7eb", lw=0.6, zorder=0)
        ax.set_axisbelow(True)

    axes[0, 0].legend(fontsize=6.3, frameon=False, loc="upper left",
                      handlelength=1.4, borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, dpi=600, facecolor="white")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
