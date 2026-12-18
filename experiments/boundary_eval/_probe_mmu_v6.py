"""How much of the v6 over-segmentation is sliver, and does an MMU merge fix it.

The narrow band (3.5 units) is about 1.9 grid steps wide at Delta_g = 1.85, so
the zero band cannot be resolved: the contour closes a small island inside the
band and the region count comes out above the truth.  A minimum mapping unit
(MMU) is the standard cartographic remedy -- a polygon below a fixed share of
the mapped area is absorbed by the neighbour it shares the longest border with.

Prints the region count and boundary F1 with and without the merge, over a few
seeds, so the cost of the merge is visible before it is adopted.

    python _probe_mmu_v6.py --dg 1.85 --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import adapters as ad                       # noqa: E402
import barrier_experiment as BE            # noqa: E402
import barrier_metrics as bm               # noqa: E402
import barrier_scenes6 as BS6              # noqa: E402
import regions as rg                       # noqa: E402

CFG = dict(half=1.75, jitter=0.12, noise=0.0, ramp=(1.0, 1.0))


def parts_of(g):
    if isinstance(g, (list, tuple)):
        out = []
        for item in g:
            out.extend(parts_of(item))
        return out
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]


def merge_small(polys, min_area):
    """Absorb every polygon below `min_area` into its longest-border neighbour."""
    ps = [p for p in parts_of(polys) if p.area > 0]
    if len(ps) < 2:
        return ps
    changed = True
    while changed:
        changed = False
        ps.sort(key=lambda q: q.area, reverse=True)
        small = [p for p in ps if p.area < min_area]
        if not small or len(ps) < 2:
            break
        target = small[0]
        rest = [p for p in ps if p is not target]
        best, best_len = None, -1.0
        for other in rest:
            try:
                shared = target.boundary.intersection(other.boundary).length
            except Exception:
                shared = 0.0
            if shared > best_len:
                best, best_len = other, shared
        if best is None or best_len <= 0:
            rest.append(target)          # isolated: keep it as it is
            ps = rest
            break
        ps = [p for p in rest if p is not best] + [unary_union([target, best])]
        changed = True
    return ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dg", type=float, default=1.85)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--frac", type=float, default=0.01,
                    help="MMU as a share of the dry-land area")
    args = ap.parse_args()

    grid = rg.Grid(step=BE.GRID_STEP)
    for case in BS6.SCENE_NAMES:
        print(f"\n=== {case}")
        for seed in args.seeds:
            s = BS6.build(case, seed, CFG)
            zeros = BS6.BS5.barrier_zero_points(s, BS6.BS5.DB_FIXED)
            labels, polys = ad.run_izgc(
                s["X"], s["k"], dict(grid_size=args.dg, R=30.0, min_size=5,
                                     buffer=0),
                manual_points=zeros, polygonise=True)
            raw = parts_of(polys)
            min_area = args.frac * s["dry_land"].area
            mmu = merge_small(raw, min_area)

            m0 = bm.evaluate(s, labels, raw, grid)
            m1 = bm.evaluate(s, labels, mmu, grid)
            print(f"  seed {seed}: truth {s['k']:2d} | raw {len(raw):2d} "
                  f"k={m0['k_pred']:2d} BF={m0['BF']:.3f} BOR={100 * m0['BOR']:.1f} "
                  f"| mmu {len(mmu):2d} k={m1['k_pred']:2d} BF={m1['BF']:.3f} "
                  f"BOR={100 * m1['BOR']:.1f}")


if __name__ == "__main__":
    main()
