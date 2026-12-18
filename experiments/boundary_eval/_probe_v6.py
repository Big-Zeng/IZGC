"""Smoke probe for the harder scenes of v6: does ARI leave the ceiling?

Three configurations per case -- IZGC with zeros, the blind control without
zeros, and OD-DBSCAN -- on a handful of seeds.  The question is not who wins
yet; it is whether the labels are still recoverable from geometry alone.  If the
blind control keeps ARI above 0.98 the scene is no harder than v5 and the
stressors have to be strengthened.

    python _probe_v6.py --seeds 3 --workers 6
    python _probe_v6.py --seeds 3 --jitter 0.9 --half 1.0
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes6 as BS6            # noqa: E402

DG = 1.85
OD = {"roads": dict(eps=6.0, min_samples=2),
      "river": dict(eps=8.0, min_samples=20),
      "lake": dict(eps=7.0, min_samples=8),
      "bridge": dict(eps=6.0, min_samples=2)}


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import metrics as MT
    import obstacle_dbscan as ob
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, cfg = job
    s = BS6.build(case, seed, cfg)
    zeros = BS6.BS5.barrier_zero_points(s, BS6.BS5.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)
    rows = []

    lab_c, pol_c = ad.run_izgc(s["X"], s["k"],
                               dict(grid_size=DG, R=30.0, min_size=5, buffer=0),
                               manual_points=zeros, polygonise=True)
    lab_b, pol_b = ad.run_izgc(s["X"], s["k"],
                               dict(grid_size=DG, R=30.0, min_size=5, buffer=0),
                               manual_points=None, polygonise=True)
    D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
    lab_o = ob.run_od_dbscan(s["X"], dict(OD[case]), s["band"], D=D)

    # ARI is scored on the points that belong to a class: the sporadic records
    # belong to none, and counting them as a class of their own would score a
    # single-region answer at 0 on the passage whatever it did
    keep = s["y"] > 0
    for tag, labels, polys in (("izgc", lab_c, pol_c), ("blind", lab_b, pol_b),
                               ("od", lab_o, ad._polygonise(s["X"], lab_o, 0.05))):
        met = MT.evaluate(s, polys, labels, grid)
        bor, _ = bm.barrier_overlap(polys, s.get("barrier_poly"))
        rows.append(dict(scene=case, seed=int(seed), config=tag,
                         ARI=float(adjusted_rand_score(s["y"][keep], labels[keep])),
                         CVR=float(bm.cvr_pairs(labels, s["side"])),
                         noise=float(100.0 * (labels < 0).mean()),
                         BF=met["BF"], HD95=met["HD95pct"], BOR=bor,
                         k_pred=met["k_pred"], k_true=s["k"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--jitter", type=float, default=None)
    ap.add_argument("--half", type=float, default=None)
    ap.add_argument("--noise", type=float, default=None)
    ap.add_argument("--ramp-lo", type=float, default=None)
    args = ap.parse_args()

    cfg = {}
    if args.jitter is not None:
        cfg["jitter"] = args.jitter
    if args.half is not None:
        cfg["half"] = args.half
    if args.noise is not None:
        cfg["noise"] = args.noise

    jobs = [(c, sd, cfg) for c in BS6.SCENE_NAMES for sd in range(args.seeds)]
    rows = []
    if args.workers <= 1:
        _init()
        for job in jobs:
            rows.extend(_task(job))
    else:
        with mp.Pool(args.workers, initializer=_init) as pool:
            for part in pool.imap_unordered(_task, jobs, chunksize=1):
                rows.extend(part)

    print(f"\ncfg overrides {cfg or '{} (defaults: half 1.25, jitter 0.60, noise 4%)'}")
    print(f"{'case':8s} {'cfg':6s} {'ARI':>6s} {'CVR%':>6s} {'noise%':>7s} "
          f"{'BF':>6s} {'HD95':>6s} {'BOR%':>6s} {'k':>5s}")
    for c in BS6.SCENE_NAMES:
        for tag in ("izgc", "blind", "od"):
            sub = [r for r in rows if r["scene"] == c and r["config"] == tag]
            m = {k: float(np.mean([r[k] for r in sub]))
                 for k in ("ARI", "CVR", "noise", "BF", "HD95", "BOR", "k_pred")}
            print(f"{c:8s} {tag:6s} {m['ARI']:6.3f} {m['CVR']:6.2f} "
                  f"{m['noise']:7.1f} {m['BF']:6.3f} {m['HD95']:6.2f} "
                  f"{m['BOR']:6.1f} {m['k_pred']:5.2f}")


if __name__ == "__main__":
    main()
