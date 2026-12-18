"""Sensitivity of the narrow-band scenes to the minimum region size.

`min_size` is counted in grid cells, so its physical size already grows with the
step squared.  At thirteen cells (one per cent of the dry land at Delta_g = 1.85)
the small pockets that inflate the region count should disappear.  This prints
the count and boundary F1 for a few settings so the choice is not made blind.

    python _probe_minsize_v6.py --dg 1.85 --seeds 0 1 2 3 4 5 6 7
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
import barrier_metrics as bm               # noqa: E402
import barrier_scenes6 as BS6              # noqa: E402
import regions as rg                       # noqa: E402

CFG = dict(half=1.75, jitter=0.12, noise=0.0, ramp=(1.0, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dg", type=float, default=1.85)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--mins", type=int, nargs="+", default=[5, 14, 30, 60])
    args = ap.parse_args()

    grid = rg.Grid(step=BE.GRID_STEP)
    for case in BS6.SCENE_NAMES:
        print(f"\n=== {case}  (truth k)")
        head = f"  {'min_size':>8s}"
        for seed in args.seeds:
            head += f" {seed:>14d}"
        print(head)
        for ms in args.mins:
            line = f"  {ms:8d}"
            for seed in args.seeds:
                s = BS6.build(case, seed, CFG)
                zeros = BS6.BS5.barrier_zero_points(s, BS6.BS5.DB_FIXED)
                labels, polys = ad.run_izgc(
                    s["X"], s["k"], dict(grid_size=args.dg, R=30.0,
                                         min_size=ms, buffer=0),
                    manual_points=zeros, polygonise=True)
                met = bm.evaluate(s, labels, polys, grid)
                line += f"  k{met['k_pred']:d} BF{met['BF']:.2f}"
            print(line)


if __name__ == "__main__":
    main()
