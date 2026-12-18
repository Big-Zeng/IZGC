"""Grid-step sweep on the geometrically hard scenes of v7.

The step still has to be selected rather than inherited: the band is six units
wide as in v5, but the shoreline is three times longer, and the zeros sit on a
fixed 0.17 lattice, so the step at which the level set resolves a four-unit
distributary is a property of the new geometry.

Protocol is v5's: boundary F1 is the objective, the mean over the five
validation seeds and the four cases picks the step, ARI is reported untuned.

    python _sweep_v7.py --workers 8
    python _sweep_v7.py --lo 1.4 --hi 2.6 --step 0.1 --seeds 5
"""

from __future__ import annotations

import argparse
import csv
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
import barrier_scenes7 as BS7            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, dg = job
    s = BS7.build(case, seed)
    zeros = BS7.barrier_zero_points(s, BS7.DB_FIXED)
    t0 = time.perf_counter()
    labels, polys = ad.run_izgc(s["X"], s["k"],
                                dict(grid_size=float(dg), R=30.0, min_size=5,
                                     buffer=0),
                                manual_points=zeros, polygonise=True)
    met = bm.evaluate(s, labels, polys, rg.Grid(step=BE.GRID_STEP))
    keep = s["y"] > 0
    return dict(case=case, seed=int(seed), dg=float(dg),
                ARI=float(adjusted_rand_score(s["y"][keep], labels[keep])),
                BF=float(met["BF"]), BOR=float(met["BOR"]),
                UCA=float(met.get("UCA", np.nan)), HD95=float(met["HD95"]),
                k_pred=int(met["k_pred"]), k_true=int(s["k"]),
                secs=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="coarse")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lo", type=float, default=1.2)
    ap.add_argument("--hi", type=float, default=2.8)
    ap.add_argument("--step", type=float, default=0.1)
    args = ap.parse_args()

    grid = np.round(np.arange(args.lo, args.hi + 1e-9, args.step), 3)
    seeds = list(range(args.seeds)) if args.seeds <= 20 else list(BE.VALID_SEEDS)
    jobs = [(c, sd, float(g)) for c in BS7.SCENE_NAMES
            for sd in seeds for g in grid]
    print(f"{len(jobs)} runs on {len(grid)} steps", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for i, rec in enumerate(pool.imap_unordered(_task, jobs, chunksize=2)):
            rows.append(rec)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)} [{time.time() - t0:.0f}s]", flush=True)

    out = EXP / f"results_v7_sweep_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    print(f"\n{'case':7s} {'bestdg':>7s} {'BF':>6s} {'ARI':>6s} {'k':>4s} "
          f"{'BOR':>6s} {'HD95':>6s}")
    for c in BS7.SCENE_NAMES:
        sub = [r for r in rows if r["case"] == c]
        by = {}
        for r in sub:
            by.setdefault(r["dg"], []).append(r)
        means = {g: float(np.mean([x["BF"] for x in v])) for g, v in by.items()}
        best = min(means, key=lambda k: (-means[k], k))
        b = by[best]
        print(f"{c:7s} {best:7.2f} {means[best]:6.3f} "
              f"{np.mean([x['ARI'] for x in b]):6.3f} "
              f"{np.mean([x['k_pred'] for x in b]):4.1f} "
              f"{100 * np.mean([x['BOR'] for x in b]):6.1f} "
              f"{np.mean([x['HD95'] for x in b]):6.2f}")


if __name__ == "__main__":
    main()
