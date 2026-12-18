"""The (step, offset) plane: where the best cell is, and how far it is from OD.

Each panel is boundary F1 over the nine steps and five offsets, on the five
seeds used for selection.  The cross marks the best cell that passes the ARI
gate.  The OD-DBSCAN value for the same case is printed in the corner rather
than drawn, because on three of the four cases it lies above the whole plane.

    python _fig_v8_dg_delta.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_v8_dg_delta.png")
CASES = [("roads", "Roads"), ("river", "River"), ("lake", "Lake"),
         ("passage", "Passage")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
})


def main():
    grid = pd.read_csv(EXP / "results_v8_dg_delta_grid.csv")
    main_run = pd.read_csv(EXP / "results_v8_main.csv")
    od = main_run[main_run.config == "od"].groupby("scene")["BF"].mean()

    dgs = sorted(grid.dg.unique())
    deltas = sorted(grid.delta.unique())
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)

    vmin, vmax = 0.52, 0.76
    for ax, (case, label) in zip(axes.ravel(), CASES):
        sub = grid[grid.scene == case]
        g = sub.groupby(["dg", "delta"])[["BF", "ARI"]].mean()
        M = np.full((len(dgs), len(deltas)), np.nan)
        for i, dg in enumerate(dgs):
            for j, de in enumerate(deltas):
                M[i, j] = g.loc[(dg, de), "BF"]
        im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis",
                       vmin=vmin, vmax=vmax, extent=(-0.5, 4.5, -0.5, 8.5))
        for i in range(len(dgs)):
            for j in range(len(deltas)):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                        fontsize=5.6,
                        color="white" if M[i, j] < 0.665 else "#111111")
        ok = g[g.ARI >= 0.95]
        if len(ok):
            best = ok["BF"].idxmax()
            ax.plot(deltas.index(best[1]), dgs.index(best[0]) + 0.38,
                    marker="x", ms=6.5, mew=1.5, color="#d62728")
        ax.set_title(f"{label}   \u2014   OD-DBSCAN {od[case]:.3f}",
                     fontsize=8.2, pad=4)
        ax.set_xticks(range(len(deltas)))
        ax.set_xticklabels([f"{v:+.2f}".replace("+0.00", "0") for v in deltas])
        ax.set_yticks(range(len(dgs)))
        ax.set_yticklabels([f"{v:.2f}" for v in dgs], fontsize=7)
        ax.tick_params(length=2.0)

    for ax in axes[1]:
        ax.set_xlabel(r"zero-band offset $\Delta$ (units)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"step $\Delta_g$ (units)")

    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02)
    cb.set_label(r"boundary F1$_\alpha$", fontsize=8)
    cb.ax.tick_params(labelsize=7, length=2)
    fig.savefig(OUT, dpi=600, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
