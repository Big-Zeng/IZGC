"""Does the kernel radius control the standoff?

The contour boundary stands off into the water by one to two units whenever R
is 30: a kernel that wide averages over two dozen neighbours and pushes the
zero level set outward.  If that is the mechanism, shrinking R should raise
boundary precision without touching anything else, and R becomes a legitimate
axis of the parameter grid rather than a constant inherited from the main text.

    python _probe_v8_R.py
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE
import barrier_scenes8 as BS8

RADII = (12.0, 16.0, 20.0, 24.0, 30.0)
SEEDS = (0, 1)
DG = 1.85


def _init():
    import barrier_experiment as be
    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    case, seed, R = job
    s = BS8.build(case, seed)
    zeros = BS8.barrier_zero_points(s, BS8.DB_FIXED)
    lab, pol = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=DG, R=R, min_size=5, buffer=0),
                           manual_points=zeros, polygonise=True)
    met = bm.evaluate(s, lab, pol, rg.Grid(step=BE.GRID_STEP))
    return dict(case=case, seed=seed, R=R, BF=met["BF"], BPrec=met["BPrec"],
                BRec=met["BRec"], BOR=met["BOR"], HD95=met["HD95"],
                k_pred=met["k_pred"])


def main():
    jobs = [(c, sd, r) for c in BS8.SCENE_NAMES for sd in SEEDS for r in RADII]
    with mp.Pool(8, initializer=_init) as pool:
        rows = list(pool.imap_unordered(_task, jobs, chunksize=1))
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d.groupby(["case", "R"])[["BF", "BPrec", "BRec", "BOR", "HD95",
                                    "k_pred"]].mean().round(3).to_string())
    print()
    print(d.groupby("R")[["BF", "BPrec", "BRec", "BOR", "HD95"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
