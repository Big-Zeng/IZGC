"""Diagnose the extra regions that v6 produces at the selected step.

Narrowing the band from six units to 3.5 leaves observed points much closer to
the zero band, so the contour can close a small loop between the band and the
cluster.  This prints the per-region area for a few seeds so the extra regions
can be identified as slivers or as genuine splits.

    python _diag_v6_regions.py --dg 1.85 --seeds 0 1 2 3
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import adapters as ad                       # noqa: E402
import barrier_experiment as BE            # noqa: E402
import barrier_scenes6 as BS6              # noqa: E402

CFG = dict(half=1.75, jitter=0.12, noise=0.0, ramp=(1.0, 1.0))


def flatten(g):
    """`run_izgc` returns either a list of polygons or one multi-part geometry."""
    if isinstance(g, (list, tuple)):
        out = []
        for item in g:
            out.extend(flatten(item))
        return out
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dg", type=float, default=1.85)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    args = ap.parse_args()

    for case in BS6.SCENE_NAMES:
        print(f"\n=== {case}")
        for seed in args.seeds:
            s = BS6.build(case, seed, CFG)
            zeros = BS6.BS5.barrier_zero_points(s, BS6.BS5.DB_FIXED)
            labels, polys = ad.run_izgc(
                s["X"], s["k"], dict(grid_size=args.dg, R=30.0, min_size=5,
                                     buffer=0),
                manual_points=zeros, polygonise=True)
            parts = sorted((p.area for p in flatten(polys)), reverse=True)
            total = sum(parts) or 1.0
            share = np.array(parts) / total
            small = int((share < 0.05).sum())
            print(f"  seed {seed}: truth {s['k']}  regions {len(parts)} "
                  f"({small} below 5% of area)  area% "
                  + " ".join(f"{100 * x:.0f}" for x in share[:8]))


if __name__ == "__main__":
    main()
