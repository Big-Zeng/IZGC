"""Where does the contour boundary actually sit?  One diagnostic panel per case.

Truth boundaries are the shorelines and the disc rim; the contour boundary is
drawn from the regions IZGC returns, and the alpha shape from the same labels.
The tolerance used by the F1 metric (1.5 units) is drawn as a halo around the
truth for scale.

    python _diag_v8.py --case delta --seed 0
"""

from __future__ import annotations

import argparse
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

import adapters as ad                    # noqa: E402
import barrier_experiment as BE          # noqa: E402
import barrier_scenes8 as BS8            # noqa: E402

OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/01_manuscript/Figure_v8_diag.png")
TOL = 1.5


def _rings(geom):
    geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for g in geoms:
        if g.geom_type != "Polygon":
            continue
        yield np.asarray(g.exterior.coords), "truth"
        for r in g.interiors:
            yield np.asarray(r.coords), "truth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    fig, axes = plt.subplots(len(BS8.SCENE_NAMES), len(seeds),
                             figsize=(3.35 * len(seeds), 3.15 * len(BS8.SCENE_NAMES)),
                             squeeze=False)
    for i, case in enumerate(BS8.SCENE_NAMES):
        for j, seed in enumerate(seeds):
            ax = axes[i][j]
            s = BS8.build(case, seed)
            zeros = BS8.barrier_zero_points(s, BS8.DB_FIXED)
            lab, pol = ad.run_izgc(s["X"], s["k"],
                                   dict(grid_size=1.80, R=30.0, min_size=5,
                                        buffer=0),
                                   manual_points=zeros, polygonise=True)
            # water and truth boundary
            for xy, _ in _rings(s["band"]):
                ax.fill(xy[:, 0], xy[:, 1], facecolor="#d7e8f3", lw=0,
                        zorder=0)
            for p in s["polys"]:
                xy = np.asarray(p.exterior.coords)
                ax.plot(xy[:, 0], xy[:, 1], "-", color="0.15", lw=1.0,
                        zorder=2)
            for p in pol:
                for g in (p.geoms if hasattr(p, "geoms") else [p]):
                    xy = np.asarray(g.exterior.coords)
                    ax.plot(xy[:, 0], xy[:, 1], "-", color="#c0392b", lw=0.9,
                            zorder=3)
            for p in ad._polygonise(s["X"], lab, BE.ALPHA):
                for g in (p.geoms if hasattr(p, "geoms") else [p]):
                    xy = np.asarray(g.exterior.coords)
                    ax.plot(xy[:, 0], xy[:, 1], "--", color="#2f6f9f", lw=0.8,
                            zorder=3)
            ax.plot(s["X"][:, 0], s["X"][:, 1], ".", ms=0.9, color="0.45",
                    zorder=1)
            ax.set_aspect("equal")
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.set_yticks([0, 50, 100])
            ax.tick_params(labelsize=6.5, length=2)
            ax.set_title(f"{case} / seed {seed}  k={int(lab.max()) + 1}",
                         fontsize=7.5, pad=3)
    fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.6)
    fig.savefig(OUT, dpi=400, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
