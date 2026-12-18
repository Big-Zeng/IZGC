"""Coarse joint sweep: completes the ARI curve with the region metrics.

The 3,001-point sweep maximises ARI (boundary F1 on the passage case).  ARI sees
only the point labels, so it cannot tell a sharp contour from a smoothed one --
and the grid step controls both.  This sweep walks Delta_g at 0.05 for the same
five validation seeds and records ARI, BF, BOR, HD95, UCA and k_pred together,
so the selection can be made on the quantity the section reports rather than on
the one that happens to be cheapest to compute.

    python _sweep_bf5.py --workers 14          all four cases
    python _sweep_bf5.py --case river --workers 14
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes5 as BS5            # noqa: E402

EXP = "F:/科研/论文/分区论文/GeoInformatica/06_experiments"
GRID = np.round(np.arange(1.0, 4.0001, 0.05), 3)


def _init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0


def _task(task):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, dg = task
    s = BS5.build(case, seed)
    zeros = BS5.barrier_zero_points(s, BS5.DB_FIXED)
    p = dict(grid_size=dg, R=30.0, min_size=5, buffer=0, alpha=BE.ALPHA)
    t0 = time.perf_counter()
    try:
        labels, polys = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                                    polygonise=True)
        met = bm.evaluate(s, labels, polys, rg.Grid(step=BE.GRID_STEP))
        out = dict(case=case, seed=int(seed), dg=float(dg),
                   ARI=float(adjusted_rand_score(s["y"], labels)),
                   BF=float(met["BF"]), BOR=float(met["BOR"]),
                   UCA=float(met.get("UCA", np.nan)),
                   HD95=float(met["HD95"]), k_pred=int(met["k_pred"]),
                   secs=time.perf_counter() - t0)
    except Exception:
        out = dict(case=case, seed=int(seed), dg=float(dg), ARI=0.0, BF=0.0,
                   BOR=np.nan, UCA=np.nan, HD95=100.0, k_pred=0,
                   secs=time.perf_counter() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=BS5.SCENE_NAMES)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    cases = [args.case] if args.case else BS5.SCENE_NAMES
    for case in cases:
        tasks = [(case, sd, float(dg)) for sd in BE.VALID_SEEDS for dg in GRID]
        out = f"{EXP}/results_sweep5_bf_{case}.csv"
        fields = ["case", "seed", "dg", "ARI", "BF", "BOR", "UCA", "HD95",
                  "k_pred", "secs"]
        print(f"{case}: {len(tasks)} runs -> {out}", flush=True)
        rows, t0 = [], time.time()
        with mp.Pool(args.workers, initializer=_init) as pool:
            for rec in pool.imap_unordered(_task, tasks, chunksize=2):
                rows.append(rec)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        print(f"  wrote {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
