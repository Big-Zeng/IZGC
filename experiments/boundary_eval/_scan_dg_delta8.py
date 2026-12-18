"""Two-dimensional search: the step size and the zero-band offset together.

The one-dimensional sweeps said two things.  At Delta_g = 1.8 the offset that
maximises F1 is zero, and moving either way loses.  At offset zero the step is
also at its optimum, and below 1.6 the region count explodes because the level
sets stop being resolvable on a grid finer than the channel.

Neither is evidence that the pair is optimal: a finer grid shortens the standoff,
so it might tolerate -- or need -- a different offset.  This script sweeps the
two together, on the same scene instances, and reports the best cell per case
against the OD-DBSCAN configuration tuned for the same case.

Objective: boundary F1, with an ARI gate of 0.95 so that a cell cannot buy F1 by
fragmenting the map.

    python _scan_dg_delta8.py --seeds 5 --workers 9 --tag grid
    python _scan_dg_delta8.py --seeds 20 --workers 9 --tag confirm \
        --cells roads=1.8,0 river=1.8,0 lake=1.8,0 passage=1.8,0
"""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes8 as BS8            # noqa: E402
from _probe_zero_offset8 import shore_normals, shifted

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
DGS = (1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.90, 2.00, 2.10)
DELTAS = (-1.0, -0.5, -0.25, 0.0, 0.25)
FIELDS = ["scene", "seed", "dg", "delta", "BF", "BPrec", "BRec", "HD95",
          "BOR", "ARI", "CVR", "k_pred", "med_d", "area_ratio"]


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, dg, delta, pts = job
    s = BS8.build(case, seed)
    zeros = [(float(x), float(y)) for x, y in pts]
    lab, pol = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=float(dg), R=30.0, min_size=5,
                                buffer=0),
                           manual_points=zeros, polygonise=True)
    met = bm.evaluate(s, lab, pol, rg.Grid(step=BE.GRID_STEP))

    gt = np.vstack([rg.boundary_points(p, 1.0) for p in s["polys"]])
    pr = np.vstack([rg.boundary_points(p, 1.0) for p in pol])
    keep = s["y"] > 0
    return dict(scene=case, seed=int(seed), dg=float(dg), delta=float(delta),
                BF=float(met["BF"]), BPrec=float(met["BPrec"]),
                BRec=float(met["BRec"]), HD95=float(met["HD95"]),
                BOR=float(met["BOR"]),
                ARI=float(adjusted_rand_score(s["y"][keep], lab[keep])),
                CVR=float(met["CVR"]), k_pred=int(met["k_pred"]),
                med_d=float(np.median(rg.nn_distances(pr, gt))),
                area_ratio=float(sum(p.area for p in pol) / s["dry_land"].area))


def _parse_cells(text):
    out = {}
    for item in text.split():
        case, pair = item.split("=")
        a, b = pair.split(",")
        out[case] = (float(a), float(b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--tag", default="grid")
    ap.add_argument("--cells", default="", help="roads=1.8,0 river=1.8,0 ...")
    args = ap.parse_args()

    t0 = time.time()
    jobs = []
    for case in BS8.SCENE_NAMES:
        cells = (_parse_cells(args.cells)[case] if args.cells else None)
        for seed in range(args.seeds):
            s = BS8.build(case, seed)
            zeros = np.asarray(BS8.barrier_zero_points(s, BS8.DB_FIXED), float)
            nrm, _ = shore_normals(s, zeros)
            pairs = ([cells] if cells else list(itertools.product(DGS, DELTAS)))
            for dg, d in pairs:
                z = shifted(s, zeros, nrm, d)
                jobs.append((case, seed, dg, d, z.tolist()))
        print(f"  {case:8s} queued", flush=True)

    rows = []
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, jobs, chunksize=1), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["scene"], r["seed"], r["dg"], r["delta"]))

    out = EXP / f"results_v8_dg_delta_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {out}  ({len(rows)} rows, {time.time() - t0:.0f}s)")

    import pandas as pd

    d = pd.DataFrame(rows)
    g = d.groupby(["scene", "dg", "delta"])[
        ["BF", "BPrec", "BRec", "BOR", "ARI", "k_pred", "med_d"]].mean().round(3)
    for case in BS8.SCENE_NAMES:
        sub = g.loc[case]
        print(f"\n== {case}: BF by (Delta_g, delta)")
        print((sub["BF"].unstack()).to_string())
        ok = sub[sub["ARI"] >= 0.95]
        if len(ok):
            best = ok["BF"].idxmax()
            print(f"   best under ARI>=0.95: dg={best[0]:.2f} delta={best[1]:+.2f} "
                  f"BF={ok.loc[best, 'BF']:.3f} BOR={ok.loc[best, 'BOR']:.3f} "
                  f"k={ok.loc[best, 'k_pred']:.2f} med_d={ok.loc[best, 'med_d']:.2f}")
    return d


if __name__ == "__main__":
    main()
