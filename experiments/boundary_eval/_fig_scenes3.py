"""Draw the four v3 barrier families (E3): one panel per family.

The four scenes share a 100x100 disc and differ only in the water polygon, so
a 2x2 panel makes the design visible at a glance: a 2.8-unit trunk that is
narrower than the kernel radius, and 24-unit bay mouths that the alpha shape of
the baseline closes with a single chord.

Output: Figure_10.png in 01_manuscript (600 dpi).  The file name follows
its position in the manuscript, which is the tenth figure environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import barrier_scenes3 as BS3  # noqa: E402

WATER_FILL = "#9DC3DE"
WATER_EDGE = "#2F6690"
BANK = ("#D97941", "#4E9E6E")
SEED = 0
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_10.png")


def polygons_of(geom):
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in geom.geoms if g.geom_type == "Polygon"]


def draw(ax, scene, title, note):
    water = scene["band"]
    for poly in polygons_of(water):
        xy = np.asarray(poly.exterior.coords)
        ax.add_patch(MplPolygon(xy, closed=True, facecolor=WATER_FILL,
                                edgecolor=WATER_EDGE, linewidth=1.2, zorder=2))
    X = scene["X"]
    side = scene["side"]
    # the bank index comes from part area, so it flips between families; order
    # the two banks by centroid x to keep the west bank the same colour in
    # every panel
    labels = [v for v in np.unique(side) if v > 0]
    cx = {v: X[side == v, 0].mean() for v in labels}
    order = sorted(labels, key=lambda v: cx[v])
    for i, v in enumerate(order):
        m = side == v
        ax.scatter(X[m, 0], X[m, 1], s=6.5, c=BANK[i % len(BANK)], alpha=0.8,
                   linewidths=0, zorder=3)
    ax.set_xlim(9.0, 91.0)
    ax.set_ylim(9.0, 91.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=13, fontweight="medium", pad=8)
    ax.text(0.5, -0.045, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=9.5, color="#555555", linespacing=1.5)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 7.0))
    names = [
        ("reservoir", "Reservoir", "two facing bays in each bank"),
        ("lagoon", "Lagoon", "one 24x14 embayment, two smaller bays"),
        ("offset", "Offset", "four bays staggered between the banks"),
        ("jog", "Jog", "trunk steps six units sideways"),
    ]
    for ax, (key, title, desc) in zip(axes.ravel(), names):
        sc = BS3.build(key, SEED)
        area = sc["band"].area
        note = f"{desc}\n800 points  |  water {100.0 * area / 4780.0:.0f}% of the disc"
        draw(ax, sc, title, note)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.955, bottom=0.062,
                        wspace=0.05, hspace=0.34)
    fig.savefig(OUT, dpi=600, facecolor="white")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
    for key, _, _ in names:
        sc = BS3.build(key, SEED)
        print(f"  {key:10s} k={sc['k']} counts={sc['counts']} "
              f"area={sc['band'].area:.1f}")


if __name__ == "__main__":
    main()
