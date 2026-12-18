"""Probe: OD-DBSCAN labels with the same clipped alpha envelope.

The partner of `_probe_alpha_cut.py`.  The plain OD-DBSCAN rebuilds the boundary from labels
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
import obstacle_dbscan as ob                # noqa: E402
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
    import json
    from pathlib import Path
    par = json.loads(Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments/"
                          r"params_barrier_v5.json").read_text(encoding="utf-8"))
    s = BS5.build(case, seed)
    p = dict(par[f"{case}|OD-DBSCAN"]["params"])
    D = ob.geodesic_matrix(s["X"], s["band"], step=1.0)
    labels = ob.run_od_dbscan(s["X"], p, s["band"], D=D)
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
