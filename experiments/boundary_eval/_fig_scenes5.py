"""The four obstacle classes, drawn side by side (Figure 10).

Same 800 points, same frame, density-normalised, only the obstacle differs:
two carriageways, a meandering river with three embayments, a trunk with an
enclosed lake, and the same trunk interrupted by a fourteen-unit passage.  The
colour of a point is the ground-truth class it was drawn in -- the bank, or the
single region of the passage case -- never a clustering result.

    python _fig_scenes5.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon

import barrier_scenes5 as BS5

OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_10.png")
SEED = 0
WATER_FILL = "#cfe0ee"
WATER_EDGE = "#4a7fa5"
BANK = ["#d95f02", "#1b9e77", "#7570b3", "#e6ab02"]


def polygons_of(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return list(geom.geoms)


def draw(ax, scene, title, note):
    for poly in polygons_of(scene["band"]):
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords), closed=True,
                                facecolor=WATER_FILL, edgecolor=WATER_EDGE,
                                linewidth=1.1, zorder=2))
    X, y = scene["X"], scene["y"]
    for i, c in enumerate(BANK):
        m = y == i + 1
        if m.any():
            ax.scatter(X[m, 0], X[m, 1], s=6.0, c=c, alpha=0.85,
                       linewidths=0, zorder=3)
    ax.set_xlim(7.0, 93.0)
    ax.set_ylim(7.0, 93.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=12.5, fontweight="medium", pad=5)
    ax.text(0.5, -0.045, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=9.2, color="#444444")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 7.0))
    panels = [
        ("roads", "Roads", "two carriageways, 6 wide, 36 apart"),
        ("river", "River", "6 wide, three embayments 15 deep"),
        ("lake", "Lake", "trunk plus an enclosed lake, r = 9"),
        ("bridge", "Passage", "same trunk, 14-unit opening"),
    ]
    for ax, (key, title, desc) in zip(axes.ravel(), panels):
        sc = BS5.build(key, SEED)
        zeros = BS5.barrier_zero_points(sc, BS5.DB_FIXED)
        note = (f"{desc}\nwater {100 * sc['band'].area / 4775.0:.0f}% of the dry disc"
                f"  |  {len(zeros):,} zeros")
        draw(ax, sc, title, note)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.955, bottom=0.075,
                        wspace=0.04, hspace=0.26)
    fig.savefig(OUT, dpi=600, facecolor="white")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
    for key, _, _ in panels:
        sc = BS5.build(key, SEED)
        print(f"  {key:7s} k={sc['k']} counts={sc['counts']} "
              f"scale={sc['scale']:.3f} water={sc['band'].area:.0f}")


if __name__ == "__main__":
    main()
