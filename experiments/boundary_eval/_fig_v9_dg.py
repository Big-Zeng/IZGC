"""What the 1-5 step search actually looks like.

Two rows of four panels: boundary F1 above, barrier overlap below, on the step
range Section 3.5 publishes.  The point of the figure is that the two
representations of the same labels have different optima -- the contour peaks
narrowly at 1.8, the alpha-shape reaches a plateau from about 2.2 on -- so a
search window drawn around 1.8 would have reported the alpha configuration at
a value it does not have to accept.

    python _fig_v9_dg.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_v9_dg.png")

CASES = [("roads", "Roads"), ("river", "River"), ("lake", "Lake"),
         ("passage", "Passage")]
STYLE = {"izgc": dict(color="#c0392b", ls="-", marker="o", ms=2.6, lw=1.2,
                      label="IZGC, own contours"),
         "izgc_a": dict(color="#2c6fbb", ls="--", marker="s", ms=2.4, lw=1.2,
                        label=r"IZGC + $\alpha$ = 0.05")}


def main():
    d = pd.read_csv(EXP / "results_v9_sweep_grid.csv")
    par = json.loads((EXP / "params_barrier_v9.json").read_text(encoding="utf-8"))
    g = (d.groupby(["case", "config", "dg"])[["BF", "BOR"]].mean()
         .reset_index())

    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.5), sharex=True,
                             gridspec_kw=dict(hspace=0.30, wspace=0.14))
    for j, (case, label) in enumerate(CASES):
        sub = g[g.case == case]
        for cfg in ("izgc", "izgc_a"):
            s = sub[sub.config == cfg].sort_values("dg")
            axes[0, j].plot(s.dg, s.BF, **STYLE[cfg])
            axes[1, j].plot(s.dg, 100 * s.BOR, **STYLE[cfg])
            sel = par["params"][f"{case}|{cfg}"]["params"]
            dg = sel["grid_size"]
            for i, col in enumerate(("BF", "BOR")):
                y = s.loc[(s.dg - dg).abs() < 1e-9, col]
                if len(y):
                    axes[i, j].plot([dg], [y.iloc[0] * (1 if col == "BF" else 100)],
                                    marker="*", ms=9, color=STYLE[cfg]["color"],
                                    mec="white", mew=0.5, zorder=5)
                axes[i, j].axvline(dg, color=STYLE[cfg]["color"], lw=0.6,
                                   ls=":", alpha=0.75)

        od = par["params"].get(f"{case}|OD-DBSCAN", {}).get("val_BF")
        if od is not None:
            axes[0, j].axhline(od, color="#444444", lw=0.9, ls=(0, (5, 3)))
            axes[0, j].set_title(f"{label}  \u2014  OD {od:.3f}", fontsize=7.8,
                                 pad=4)
        else:
            axes[0, j].set_title(label, fontsize=7.8, pad=4)
        axes[0, j].set_ylim(0.18, 0.98)
        axes[1, j].set_ylim(-2, 80)
        axes[1, j].set_xlim(0.95, 5.05)
        axes[1, j].set_xticks([1, 2, 3, 4, 5])
        axes[1, j].set_xlabel(r"grid step $\Delta_g$ (units)", fontsize=7.6)
        for i in range(2):
            axes[i, j].tick_params(labelsize=7, length=2.4, pad=1.5)
            axes[i, j].grid(axis="y", color="#dddddd", lw=0.4, alpha=0.7)
            axes[i, j].set_axisbelow(True)

    axes[0, 0].set_ylabel("boundary F1", fontsize=8.0)
    axes[1, 0].set_ylabel("barrier overlap (%)", fontsize=8.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.045),
               ncols=3, frameon=False, fontsize=7.6, handlelength=2.2,
               columnspacing=1.6)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, dpi=600, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
