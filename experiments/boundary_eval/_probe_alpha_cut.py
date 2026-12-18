"""Probe: alpha envelope clipped by the water body.

The plain `IZGC-alpha` of `_alpha_izgc5.py` rebuilds the boundary from labels
only, so it throws away the very information the zeros carry.  This probe keeps
the alpha envelope but subtracts the obstacle, i.e. uses the water polygon as a
hard cut.  If the gap to OD-DBSCAN comes from the constraint rather than from
the labels, it should show up here.

    python _probe_alpha_cut.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import adapters as ad                       # noqa: E402
import barrier_metrics as bm                # noqa: E402
import barrier_scenes5 as BS5               # noqa: E402
import regions as rg                        # noqa: E402

DG = 1.85
ALPHA = 0.05
SEEDS = range(20)


def flatten(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 0]


def run(case, seed):
    s = BS5.build(case, seed)
    zeros = BS5.barrier_zero_points(s, BS5.DB_FIXED)
    p = dict(grid_size=DG, R=30.0, min_size=5, buffer=0)
    labels, _ = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                            polygonise=False)
    grid = rg.Grid(step=1.0)

    raw = ad._polygonise(s["X"], labels, ALPHA)
    cut = []
    for poly in raw:
        cut.extend(flatten(poly.difference(s["band"])))

    out = {}
    for tag, polys in (("plain", raw), ("cut", cut)):
        met = bm.evaluate(s, labels, polys, grid)
        out[tag] = met
    return out


def main():
    rows = {}
    for case in BS5.SCENE_NAMES:
        for seed in SEEDS:
            r = run(case, seed)
            for tag in ("plain", "cut"):
                rows.setdefault((case, tag), []).append(r[tag])

    print(f"{'case':8s} {'variant':6s} {'BOR%':>6s} {'UCA%':>6s} {'BF':>7s} "
          f"{'BPrec':>7s} {'BRec':>7s} {'HD95':>7s}")
    for case in BS5.SCENE_NAMES:
        for tag in ("plain", "cut"):
            rs = rows[(case, tag)]
            m = lambda k: float(np.mean([x[k] for x in rs]))
            print(f"{case:8s} {tag:6s} {100 * m('BOR'):6.1f} {m('UCA'):6.1f} "
                  f"{m('BF'):7.3f} {m('BPrec'):7.3f} {m('BRec'):7.3f} "
                  f"{m('HD95'):7.2f}")


if __name__ == "__main__":
    main()
