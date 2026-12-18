"""Joint step / minimum-area calibration for the narrow band.

`min_size` is counted in grid cells, so its physical size changes with the step:
five cells are 17 square units at Delta_g = 1.85 and 5 at Delta_g = 1.0.  That
couples two parameters that should be independent, and it is why the sweep at a
fine step fragments: the field gains detail while the merge threshold shrinks.

This probe fixes the minimum region as a share of the dry land (one per cent,
the usual cartographic minimum mapping unit) and asks whether a step that can
resolve the 3.5-unit band -- three cells across or more -- beats 1.85.

    python _probe_scale_v6.py --workers 10
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes6 as BS6            # noqa: E402

CFG = dict(half=1.75, jitter=0.12, noise=0.0, ramp=(1.0, 1.0))


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg

    case, seed, dg, frac = job
    s = BS6.build(case, seed, CFG)
    zeros = BS6.BS5.barrier_zero_points(s, BS6.BS5.DB_FIXED)
    ms = max(5, int(round(frac * s["dry_land"].area / dg ** 2)))
    labels, polys = ad.run_izgc(s["X"], s["k"],
                                dict(grid_size=dg, R=30.0, min_size=ms,
                                     buffer=0),
                                manual_points=zeros, polygonise=True)
    met = bm.evaluate(s, labels, polys, rg.Grid(step=BE.GRID_STEP))
    return dict(case=case, seed=seed, dg=dg, frac=frac, ms=ms,
                BF=met["BF"], BOR=met["BOR"], k=met["k_pred"],
                HD95=met["HD95"], ARI=met["ARI"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=float, nargs="+",
                    default=[0.8, 1.0, 1.2, 1.4, 1.6, 1.85])
    ap.add_argument("--frac", type=float, nargs="+", default=[0.005, 0.01, 0.02])
    args = ap.parse_args()

    jobs = [(c, sd, dg, fr) for c in BS6.SCENE_NAMES
            for sd in range(args.seeds) for dg in args.steps for fr in args.frac]
    print(f"{len(jobs)} runs", flush=True)
    rows, t0 = [], time.time()
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for i, rec in enumerate(pool.imap_unordered(_task, jobs, chunksize=4)):
            rows.append(rec)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)} [{time.time() - t0:.0f}s]", flush=True)

    print(f"\n{'case':7s} {'dg':>5s} {'mmu':>6s} {'ms':>4s} {'BF':>6s} "
          f"{'BOR':>6s} {'HD95':>6s} {'k':>4s} {'ARI':>6s}")
    for case in BS6.SCENE_NAMES:
        for dg in args.steps:
            for fr in args.frac:
                sub = [r for r in rows if r["case"] == case
                       and r["dg"] == dg and r["frac"] == fr]
                m = {k: float(np.mean([r[k] for r in sub]))
                     for k in ("BF", "BOR", "HD95", "k", "ARI")}
                print(f"{case:7s} {dg:5.2f} {fr:6.3f} {sub[0]['ms']:4d} "
                      f"{m['BF']:6.3f} {100 * m['BOR']:6.1f} "
                      f"{m['HD95']:6.2f} {m['k']:4.1f} {m['ARI']:6.3f}")


if __name__ == "__main__":
    main()
