"""The four v7 scenes: water, observations, and the zero lattice.

Each panel is one scene instance (seed 0).  Water is filled, the observations
are coloured by the connected component of the dry land they were drawn in
(that is the ground truth), and the zero-valued samples that the constraint
injects are drawn as small grey dots along the shorelines and the axes.

    python _fig_v7_scenes.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.patches import Polygon as MplPoly  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_scenes7 as BS7            # noqa: E402

OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_v7_scenes.png")
COLOURS = ["#2f6f9f", "#b5651d", "#4a7c59", "#8b4a7a", "#8a6d3b", "#5b5b5b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
})


def _draw(ax, s, zeros=True):
    band = s["band"]
    geoms = list(band.geoms) if hasattr(band, "geoms") else [band]
    for g in geoms:
        ax.add_patch(MplPoly(np.asarray(g.exterior.coords), closed=True,
                             facecolor="#cfe3ef", edgecolor="#4a7ca3",
                             lw=0.6, zorder=1))
        for ring in g.interiors:
            ax.add_patch(MplPoly(np.asarray(ring.coords), closed=True,
                                 facecolor="white", edgecolor="#4a7ca3",
                                 lw=0.6, zorder=1))
    if zeros:
        z = np.asarray(BS7.barrier_zero_points(s, BS7.DB_FIXED))
        ax.plot(z[:, 0], z[:, 1], ".", ms=0.5, color="0.55", zorder=2,
                alpha=0.55, rasterized=True)
    X, y = s["X"], s["y"]
    for i in range(len(s["polys"])):
        m = y == i + 1
        ax.plot(X[m, 0], X[m, 1], "o", ms=2.0, mew=0,
                color=COLOURS[i % len(COLOURS)], zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(length=2.5, labelsize=7)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 6.4))
    for ax, nm in zip(axes.ravel(), BS7.SCENE_NAMES):
        s = BS7.build(nm, 0)
        _draw(ax, s)
        ax.set_title(f"{BS7.FAMILY_LABEL[nm]}   $k$ = {s['k']}, "
                     f"{s['zeros']} zeros", fontsize=8.5, pad=4)
    for ax in axes[1]:
        ax.set_xlabel("x (scene units)")
    for ax in axes[:, 0]:
        ax.set_ylabel("y (scene units)")
    fig.tight_layout(pad=0.5, w_pad=0.9, h_pad=1.0)
    fig.savefig(OUT, dpi=500, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
