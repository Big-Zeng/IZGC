"""How far the lattice spacing can move before the barrier stops working.

The paper claims the operating point sits an order of magnitude below the first
sign of failure.  That was measured on the v5 scenes; the compound scenes have
more shoreline per unit of dry land, so the claim is re-measured here rather than
inherited.  Every other setting is the selected one (Delta_g = 1.80).

    python _probe_db_v9.py --seeds 5 --workers 9
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes8 as BS8            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
SPACINGS = (0.03, 0.08, 0.17, 0.35, 0.7, 1.4)


def _init():
    import barrier_experiment as be
    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg

    case, seed, db = job
    s = BS8.build(case, seed)
    zeros = BS8.barrier_zero_points(s, db)
    grid = rg.Grid(step=BE.GRID_STEP)
    lab, pol = ad.run_izgc(s["X"], s["k"], dict(grid_size=1.80, R=30.0, min_size=5, buffer=0),
                           manual_points=zeros, polygonise=True)
    m = bm.evaluate(s, lab, pol, grid)
    return dict(case=case, seed=seed, db=db, n_zeros=len(zeros), BF=m["BF"],
                BOR=m["BOR"], HD95=m["HD95"], CVR=m["CVR"], k_pred=m["k_pred"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()

    jobs = [(c, sd, db) for c in BS8.SCENE_NAMES for sd in range(args.seeds)
            for db in SPACINGS]
    rows = []
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for r in pool.imap_unordered(_task, jobs, chunksize=1):
            rows.append(r)
    out = EXP / "results_v9_db_spacing.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    g = d.groupby(["case", "db"])[["n_zeros", "BF", "BOR", "CVR", "k_pred"]].mean().round(3)
    print(g.to_string())
    print()
    print(d.groupby("db")[["n_zeros", "BF", "BOR", "CVR"]].mean().round(3).to_string())
