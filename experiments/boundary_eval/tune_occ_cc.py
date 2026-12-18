"""Tune the cell size of the occupancy-grid baseline (E2) on the validation seed.

The ablation in `mechanism_ablation.py` holds Delta_g fixed at the value the
full contour method selected, which is the right control for E1 (a mechanism is
removed, nothing else changes) but the wrong one for E2: the occupancy grid is
a method in its own right, and forcing it to use the contour method's cell size
would decide the comparison before it is run.  This script therefore searches
its single parameter, the cell size, on seed 9001 with ARI as the objective,
exactly as every other baseline in `run_boundary.py` is tuned.

The search grid is the same 0.5-5.0 interval used for Delta_g, at a step of
0.01 (451 settings).  The contour method uses 0.001, but its field is
interpolated, so a 0.001 change moves the isoline; the occupancy grid is a
step function of the cell size, and beyond 0.01 the extra resolution selects
the same partition.  The chosen value is written to `params_occ_cc.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

VAL_SEED = 9001
GRID = (0.5, 5.0, 0.001)


def _worker(task):
    from sklearn.metrics import adjusted_rand_score

    import adapters as ad
    import scene_gen as sg

    scene_name, g, seed = task
    scene = sg.build(scene_name, seed)
    try:
        labels, _ = ad.run_occ_cc(scene["X"], scene["k"],
                                 dict(grid_size=g, min_size=5),
                                 polygonise=False)
        k_hat = len(set(int(v) for v in labels) - {-1})
        if k_hat < 2:
            return (g, -1.0, k_hat)
        return (g, float(adjusted_rand_score(scene["y"], labels)), k_hat)
    except Exception:
        return (g, -1.0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="params_occ_cc.json")
    args = ap.parse_args()

    import multiprocessing as mp

    import scene_gen as sg

    scenes = args.scenes or list(sg.SCENE_NAMES)
    g0, g1, gs = GRID
    grid = [round(g0 + i * gs, 4) for i in range(int(round((g1 - g0) / gs)) + 1)]

    out = {}
    if os.path.exists(args.out):
        out = json.load(open(args.out, encoding="utf-8"))

    for sc in scenes:
        if sc in out:
            print(f"  {sc:13s} cached  {out[sc]}")
            continue
        t0 = time.time()
        tasks = [(sc, g, VAL_SEED) for g in grid]
        rows = []
        with mp.Pool(min(args.workers, len(tasks))) as pool:
            for rec in pool.imap_unordered(_worker, tasks, chunksize=8):
                rows.append(rec)
        best_ari = max(r[1] for r in rows)
        # tie-break towards the middle of the tied set, as in run_boundary.py
        tied = sorted(r[0] for r in rows if abs(r[1] - best_ari) < 1e-9)
        chosen = tied[len(tied) // 2]
        k_of = {r[0]: r[2] for r in rows}
        out[sc] = dict(grid_size=chosen, val_ARI=round(best_ari, 4),
                       val_k=int(k_of[chosen]), n_tied=len(tied),
                       n_grid=len(grid))
        json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
        print(f"  {sc:13s} Delta_g={chosen}  ARI={best_ari:.4f}  "
              f"k={k_of[chosen]}  ({len(tied)} tied of {len(grid)})  "
              f"[{time.time() - t0:.0f}s]", flush=True)

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
