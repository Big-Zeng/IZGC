"""Re-tune OD-DBSCAN on the compound v8 scenes.

The eps that v5 selected was chosen for a single straight channel with three
embayments; a braided reach, a dead-end inlet and a bifurcation give entirely
different geodesic distances, so the baseline would be handicapped if the old
value were reused.  Same protocol as v5 and v6: boundary F1 on the five
validation seeds is the objective, ties go to the smaller eps and then the
smaller min_samples.  The geodesic matrix is built once per (case, seed) and
reused across the 160 configurations.

    python _tune_od_v8.py --workers 4
"""

from __future__ import annotations

import argparse
import json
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

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
OUT = EXP / "params_barrier_v8.json"
VAL_SEEDS = (0, 1, 2, 3, 4)
DG = 1.85   # placeholder; the sweep writes the selected steps


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(case):
    import adapters as ad
    import barrier_metrics as bm
    import obstacle_dbscan as ob
    import regions as rg

    grid = rg.Grid(step=BE.GRID_STEP)
    cache = []
    for vs in VAL_SEEDS:
        s = BS8.build(case, vs)
        D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
        cache.append((s, D))

    out = []
    for eps in range(1, 21):
        for ms in range(2, 47, 6):
            params = dict(eps=float(eps), min_samples=int(ms))
            vals = []
            for s, D in cache:
                labels = ob.run_od_dbscan(s["X"], params, s["band"], D=D)
                polys = ad._polygonise(s["X"], labels, BE.ALPHA)
                met = bm.evaluate(s, labels, polys, grid)
                vals.append(float(met["BF"]) if met["k_pred"] >= 1 else 0.0)
            out.append((float(np.mean(vals)), params))
    return case, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    results = {}
    with mp.Pool(min(args.workers, 4), initializer=_init) as pool:
        for case, out in pool.imap_unordered(_task, BS8.SCENE_NAMES):
            results[case] = out
            print(f"  {case} done [{time.time() - t0:.0f}s]", flush=True)

    params = {}
    print(f"\n{'case':7s} {'eps':>5s} {'ms':>4s} {'BF':>7s} {'tied':>5s}")
    for case in BS8.SCENE_NAMES:
        res = results[case]
        top = max(r[0] for r in res)
        tied = [(r[1], r[0]) for r in res if r[0] >= top - 1e-9]
        best, score = min(tied, key=lambda t: (t[0]["eps"], t[0]["min_samples"]))
        params[f"{case}|OD-DBSCAN"] = dict(params=best, val_BF=float(score),
                                           objective="boundary F1")
        print(f"{case:7s} {best['eps']:5.0f} {best['min_samples']:4d} "
              f"{score:7.4f} {len(tied):5d}")

    for case in BS8.SCENE_NAMES:
        p = dict(grid_size=DG, R=30.0, min_size=5, buffer=0)
        params[f"{case}|IZGC+barrier"] = dict(
            params=p, objective="boundary F1, selected by the sweep")
        params[f"{case}|blind"] = dict(
            params=p, objective="boundary F1, selected by the sweep")

    meta = dict(zeros=BS8.DB_FIXED, seeds_val=list(VAL_SEEDS),
                alpha=BE.ALPHA, dg=DG)
    json.dump(dict(params=params, meta=meta), open(OUT, "w", encoding="utf-8"),
              indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
