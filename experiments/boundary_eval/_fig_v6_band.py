"""Band-width window: where the constraint becomes necessary, and what it costs.

Left panel: crossing rate of the blind control against the band half-width.  It
has to be well above zero, otherwise the zero lattice has nothing to do.
Right panel: boundary F1 of IZGC minus OD-DBSCAN on the same scenes.  It falls
as the band narrows, because the zero band's interior interpolates to zero and
its position is then set by the grid rather than by the shoreline.

    python _fig_v6_band.py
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_v6_band.png")

CASES = [("roads", "Roads", "#2f6f9f", "o"),
         ("river", "River", "#b5651d", "s"),
         ("lake", "Lake", "#4a7c59", "^"),
         ("bridge", "Passage", "#8b4a7a", "D")]
CHOSEN = 2.0

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
})


def main():
    d = pd.read_csv(EXP / "results_v6_band_probe.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))

    ax = axes[0]
    for case, label, colour, mark in CASES:
        if case == "bridge":
            continue                       # one region, so no pair can cross
        s = (d[(d["case"] == case) & (d["config"] == "blind")]
             .groupby("half")["CVR"].mean() * 100)
        ax.plot(s.index, s.values, marker=mark, ms=4, lw=1.3, color=colour,
                label=label)
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.axvspan(1.95, 2.25, color="#4a7c59", alpha=0.10, lw=0)
    ax.set_xlabel("band half-width (scene units)")
    ax.set_ylabel("blind control, crossing rate (%)")
    ax.set_title("(a) the constraint is needed only when the band is narrow",
                 fontsize=8.5, pad=5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    ax = axes[1]
    for case, label, colour, mark in CASES:
        a = d[(d["case"] == case) & (d["config"] == "izgc")].groupby("half")["BF"].mean()
        b = d[(d["case"] == case) & (d["config"] == "od")].groupby("half")["BF"].mean()
        ax.plot(a.index, a.values - b.values, marker=mark, ms=4, lw=1.3,
                color=colour, label=label)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.axvspan(1.95, 2.25, color="#4a7c59", alpha=0.10, lw=0)
    ax.set_xlabel("band half-width (scene units)")
    ax.set_ylabel(r"$\mathrm{BF}_\alpha$ (IZGC $-$ OD-DBSCAN)")
    ax.set_title("(b) narrowing it costs IZGC its boundary advantage",
                 fontsize=8.5, pad=5)
    ax.set_ylim(bottom=-0.30)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right",
              labelspacing=0.35)

    for ax in axes:
        ax.set_xticks([1.75, 2.0, 2.25, 2.5])
        ax.tick_params(length=2.5)
        ax.text(CHOSEN, ax.get_ylim()[1], "", ha="center")

    fig.tight_layout(pad=0.4, w_pad=1.4)
    fig.savefig(OUT, dpi=600, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
