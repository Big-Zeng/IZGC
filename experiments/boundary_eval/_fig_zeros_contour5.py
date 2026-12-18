"""Zeros, interpolated contour lines, and the boundary they induce (Figure 13).

One panel per obstacle class, all drawn from the same run the table reports
(seed 0, Delta_g = 1.85).  Three layers are shown on top of each other:

* the zero-valued samples laid along the obstacle (small dark red dots),
* the ten contour lines of the interpolated density field (thin grey),
* the region boundary the algorithm actually keeps, i.e. the outermost contour
  converted to a polygon (black).

The point of the figure is that the boundary is not drawn by hand: it is one of
the contour lines of a field that the zeros push to zero along the water.

    python _fig_zeros_contour5.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import adapters as ad                      # noqa: E402
import barrier_scenes5 as BS5              # noqa: E402

OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_13.png")
SEED = 0
DG = 1.85
R = 30.0
MIN_SIZE = 5
BUFFER = 0

WATER_FILL = "#cfe0ee"
WATER_EDGE = "#4a7fa5"
OBS = "#9aa5b1"
ZERO = "#b2182b"
ISO = "#6b6b6b"
BOUND = "#111111"


def polygons_of(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return list(geom.geoms)


def run_scene(scene: dict) -> dict:
    """One IZGC run, keeping both the field and the accepted boundaries."""
    X = scene["X"]
    zeros = BS5.barrier_zero_points(scene, BS5.DB_FIXED)

    tree = cKDTree(X)
    density = np.array([len(tree.query_ball_point(p, R)) for p in X], float)
    combined = [(*X[i], density[i], i) for i in range(len(X))]

    with ad._quiet_and_no_plot():
        model = ad._FastIZGC(combined, grid_size=DG, max_buffer_distance=BUFFER,
                             manual_virtual_points=zeros,
                             min_cluster_size=MIN_SIZE, interactive=False,
                             merge_small_clusters=True)
        model.perform_clustering()

    actual = np.array([[p[0], p[1], p[2]] for p in model.actual_points], float)
    virtual = np.array([[p[0], p[1], p[2]] for p in model.virtual_points], float)
    allp = np.vstack([actual, virtual])

    g = DG
    i0 = actual[:, 0].min() - 2 * g
    i1 = actual[:, 0].max() + 2 * g
    j0 = actual[:, 1].min() - 2 * g
    j1 = actual[:, 1].max() + 2 * g
    xt = np.arange(i0, i1 + g, g)
    yt = np.arange(j0, j1 + g, g)
    GX, GY = np.meshgrid(xt, yt)
    zi = griddata((allp[:, 0], allp[:, 1]), allp[:, 2], (GX, GY), method="linear")
    zi = np.nan_to_num(zi, nan=0.0)

    centers = [np.asarray(c.polygon, float) for c in model.density_centers
               if len(np.asarray(c.polygon, float)) >= 3]
    return dict(GX=GX, GY=GY, zi=zi, centers=centers, zeros=zeros, X=X)


def draw(ax, scene, res, title, note):
    for poly in polygons_of(scene["band"]):
        ax.add_patch(MplPolygon(np.asarray(poly.exterior.coords), closed=True,
                                facecolor=WATER_FILL, edgecolor=WATER_EDGE,
                                linewidth=0.9, zorder=1))

    ax.scatter(res["X"][:, 0], res["X"][:, 1], s=4.6, c=OBS, alpha=0.45,
               linewidths=0, zorder=2)
    z = np.asarray(res["zeros"], float)
    ax.scatter(z[:, 0], z[:, 1], s=2.2, c=ZERO, alpha=0.80,
               linewidths=0, zorder=3)

    ax.contour(res["GX"], res["GY"], res["zi"], levels=4, colors=ISO,
               linewidths=0.35, alpha=0.32, zorder=4)

    for poly in res["centers"]:
        ax.add_patch(MplPolygon(poly, closed=True, facecolor="none",
                                edgecolor=BOUND, linewidth=1.5, zorder=6))

    ax.set_xlim(7.0, 93.0)
    ax.set_ylim(7.0, 93.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=12.5, fontweight="medium", pad=5)
    ax.text(0.5, -0.035, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.8, color="#444444")


def main():
    cases = BS5.SCENE_NAMES
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 9.6))
    for ax, name in zip(axes.ravel(), cases):
        s = BS5.build(name, SEED)
        res = run_scene(s)
        note = (f"$\\Delta_g$ = {DG:.2f}   zeros = {len(res['zeros']):,}"
                f"   regions = {len(res['centers'])}")
        draw(ax, s, res, BS5.FAMILY_LABEL[name], note)
        print(f"{name:8s} zeros={len(res['zeros']):5d} "
              f"regions={len(res['centers'])}")

    handles = [
        Line2D([], [], marker="o", ls="none", ms=3.6, mfc=OBS, mec="none",
               label="observed points"),
        Line2D([], [], marker="o", ls="none", ms=2.4, mfc=ZERO, mec="none",
               label="zero-valued samples"),
        Line2D([], [], color=ISO, lw=0.8, label="contours of the field"),
        Line2D([], [], color=BOUND, lw=1.5, label="accepted boundary"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=10.0, bbox_to_anchor=(0.5, 0.018),
               handletextpad=0.5, columnspacing=1.6)

    fig.subplots_adjust(left=0.03, right=0.97, top=0.96, bottom=0.075,
                        hspace=0.17, wspace=0.05)
    fig.savefig(OUT, dpi=600, facecolor="white")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
