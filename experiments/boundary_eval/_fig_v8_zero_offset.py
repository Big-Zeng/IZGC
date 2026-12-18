"""What a shifted zero band costs.

The zeros sit exactly on the shoreline by construction.  This figure sweeps the
whole band along the local shoreline normal, positive being into the water, and
shows three things at once: boundary F1 peaks at zero and falls off on both
sides, precision and recall fall together (so the loss is not a trade), and the
share of water covered by a region grows with the outward shift until it is
nearly doubled.

    python _fig_v8_zero_offset.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_v8_zero_offset.png")
CASES = [("roads", "Roads", "#c0392b"), ("river", "River", "#2f6f9f"),
         ("lake", "Lake", "#6a8f3c"), ("passage", "Passage", "#9b59b6")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
})


def main():
    d = pd.read_csv(EXP / "results_v8_zero_offset_scan20b.csv")
    g = d.groupby(["scene", "delta"])[["BF", "BPrec", "BRec", "BOR"]].mean()
    xs = sorted(d["delta"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55))

    ax = axes[0]
    for case, lab, col in CASES:
        ax.plot(xs, [g.loc[(case, x), "BF"] for x in xs], color=col, lw=0.9,
                alpha=0.85, marker="o", ms=2.2, label=lab)
    mean = d.groupby("delta")["BF"].mean()
    ax.plot(xs, mean.values, color="black", lw=1.8, zorder=5,
            label="mean of four")
    ax.set_ylabel(r"boundary F1$_\alpha$ ($\uparrow$)")
    ax.set_title("(a) agreement with the shore", fontsize=8.5, pad=5)
    ax.set_ylim(0.548, 0.745)

    ax = axes[1]
    for metric, ls, lab in (("BPrec", "-", "precision"), ("BRec", "--", "recall")):
        m = d.groupby("delta")[metric].mean()
        ax.plot(xs, m.values, color="black" if metric == "BPrec" else "#7f7f7f",
                lw=1.5, ls=ls, label=lab)
        for case, _, col in CASES:
            ax.plot(xs, [g.loc[(case, x), metric] for x in xs], color=col,
                    lw=0.6, alpha=0.30, ls=ls)
    ax.set_ylabel("share of predicted boundary")
    ax.set_title("(b) precision and recall", fontsize=8.5, pad=5)
    ax.set_ylim(0.488, 0.885)
    ax.legend(frameon=False, fontsize=7.0, loc="upper center", ncols=2,
              handlelength=1.6, columnspacing=1.4)

    ax = axes[2]
    for case, lab, col in CASES:
        ax.plot(xs, [100 * g.loc[(case, x), "BOR"] for x in xs], color=col,
                lw=0.9, alpha=0.85, marker="o", ms=2.2)
    ax.plot(xs, 100 * d.groupby("delta")["BOR"].mean().values, color="black",
            lw=1.8, zorder=5)
    ax.set_ylabel("water covered by a region, % ($\\downarrow$)")
    ax.set_title("(c) respect for the water body", fontsize=8.5, pad=5)

    for ax in axes:
        ax.axvline(0.0, color="#444444", lw=0.8, ls=":")
        ax.set_xlabel(r"zero-band offset $\Delta$ (units)", fontsize=7.6)
        ax.tick_params(length=2.5)
        ax.set_xlim(min(xs) - 0.18, max(xs) + 0.18)
        ax.set_xticks([-3, -2, -1, 0, 1, 2])

    axes[0].set_xlabel("zero-band offset $\\Delta$ (units)\n"
                       "(+ into the water, \u2212 onto the land)", fontsize=7.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncols=5, frameon=False, fontsize=7.2, handlelength=1.6,
               columnspacing=1.2)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT, dpi=600, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
