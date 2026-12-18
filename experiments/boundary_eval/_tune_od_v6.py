"""Re-tune OD-DBSCAN on the narrow-band scenes.

The eps that v5 selected was chosen when the band was six units wide; the
obstructed distance across a 3.5-unit band is different, so the baseline would
be handicapped if the old value were reused.  Same protocol as v5: the objective
is boundary F1 on the five validation seeds, ties go to the smaller eps and then
the smaller min_samples.

The geodesic matrix is the expensive part, so it is computed once per
(case, seed) and reused across the 160 configurations.

    python _tune_od_v6.py --workers 10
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
import barrier_scenes6 as BS6            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
CFG = dict(half=2.0, jitter=0.12, noise=0.0, ramp=(1.0, 1.0))
OUT = EXP / "params_barrier_v6.json"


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
    for vs in BE.VALID_SEEDS:
        s = BS6.build(case, vs, CFG)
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
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    results = {}
    with mp.Pool(min(args.workers, 4), initializer=_init) as pool:
        for case, out in pool.imap_unordered(_task, BS6.SCENE_NAMES):
            results[case] = out
            print(f"  {case} done [{time.time() - t0:.0f}s]", flush=True)

    params = {}
    print(f"\n{'case':8s} {'eps':>5s} {'ms':>4s} {'BF':>7s} {'tied':>5s}")
    for case in BS6.SCENE_NAMES:
        res = results[case]
        top = max(r[0] for r in res)
        tied = [(r[1], r[0]) for r in res if r[0] >= top - 1e-9]
        best, score = min(tied, key=lambda t: (t[0]["eps"], t[0]["min_samples"]))
        params[f"{case}|OD-DBSCAN"] = dict(params=best, val_BF=float(score),
                                           objective="boundary F1")
        print(f"{case:8s} {best['eps']:5.0f} {best['min_samples']:4d} "
              f"{score:7.4f} {len(tied):5d}")

    # IZGC keeps the step the sweep selected; the zero spacing stays fixed
    for case in BS6.SCENE_NAMES:
        params[f"{case}|IZGC+barrier"] = dict(
            params=dict(grid_size=1.85, R=30.0, min_size=5, buffer=0),
            objective="boundary F1, selected by the sweep")
        params[f"{case}|blind"] = params[f"{case}|IZGC+barrier"]

    meta = dict(cfg=CFG, zeros=BS6.BS5.DB_FIXED, seeds_val=list(BE.VALID_SEEDS),
                alpha=BE.ALPHA)
    json.dump(dict(params=params, meta=meta), open(OUT, "w", encoding="utf-8"),
              indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
