"""Tune OD-DPC-FWSN on the four compound scenes, same protocol as everyone else.

DPC-FWSN takes two parameters: the number of density peaks KK and the
neighbourhood size k.  Neither is supplied from the ground truth -- KK is
searched over 1..6, which includes the single-region passage -- and the
selection rule is the one applied to every method in this experiment:

    boundary F1 maximised among configurations whose ARI is at least 0.95.

The metric is the geodesic one the four OD-* baselines use, scaled to the
normalisation the published wrapper applies to coordinates (see
`dpc_geodesic.geodesic_scaled`).  One worker per case: the geodesic matrix is
built once per validation seed and reused by all 48 configurations.

    python _tune_dpc9.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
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
VAL_SEEDS = (0, 1, 2, 3, 4)
ARI_MIN = 0.95
NAME = "OD-DPC-FWSN"

KK_GRID = (1, 2, 3, 4, 5, 6)
K_GRID = (6, 8, 10, 12, 16, 20, 26, 30)
GRID = [dict(n_clusters=kk, k=k) for kk in KK_GRID for k in K_GRID]


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _key(params):
    return (int(params["n_clusters"]), int(params["k"]))


def _task(case):
    import adapters as ad
    import barrier_metrics as bm
    import obstacle_dbscan as ob
    import regions as rg
    from dpc_geodesic import dpc_fwsn, geodesic_scaled

    grid = rg.Grid(step=BE.GRID_STEP)
    cache = []
    for vs in VAL_SEEDS:
        s = BS8.build(case, vs)
        D = geodesic_scaled(ob.geodesic_matrix(s["X"], s["band"],
                                              step=BE.GRID_STEP), s["X"])
        cache.append((s, D))

    rows = []
    for params in GRID:
        bfs, aris = [], []
        for s, D in cache:
            try:
                lab = dpc_fwsn(D, params["n_clusters"], params["k"])
            except Exception:
                bfs.append(0.0)
                aris.append(0.0)
                continue
            pol = ad._polygonise(s["X"], lab, BE.ALPHA)
            met = bm.evaluate(s, lab, pol, grid)
            ok = met["k_pred"] >= 1 and np.isfinite(met["BF"])
            bfs.append(float(met["BF"]) if ok else 0.0)
            aris.append(float(met["ARI"]))
        rows.append(dict(case=case, method=NAME, params=json.dumps(params),
                         val_BF=float(np.mean(bfs)), val_ARI=float(np.mean(aris)),
                         n_feasible=int(np.sum(np.array(aris) >= ARI_MIN))))
    return case, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    allrows = []
    with mp.Pool(min(args.workers, 4), initializer=_init) as pool:
        for case, rows in pool.imap_unordered(_task, BS8.SCENE_NAMES):
            allrows.extend(rows)
            print(f"[{case} done, {time.time() - t0:.0f}s, {len(rows)} configs]",
                  flush=True)

    out = EXP / "results_dpc9_tuning.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(allrows[0]))
        wr.writeheader()
        wr.writerows(allrows)
    print(f"wrote {out}")

    payload = json.loads((EXP / "params_barrier_v9.json").read_text(encoding="utf-8"))
    print(f"\n{'case':9s} {'params':28s} {'BF':>7s} {'ARI':>6s}")
    for case in BS8.SCENE_NAMES:
        rows = [r for r in allrows if r["case"] == case]
        ok = [r for r in rows if r["val_ARI"] >= ARI_MIN]
        pool = ok if ok else rows
        top = max(r["val_BF"] for r in pool)
        tied = [r for r in pool if r["val_BF"] >= top - 1e-9]
        best = min(tied, key=lambda r: _key(json.loads(r["params"])))
        payload["params"][f"{case}|{NAME}"] = dict(
            params=json.loads(best["params"]), val_BF=best["val_BF"],
            val_ARI=best["val_ARI"], feasible=bool(ok), n_tied=len(tied))
        print(f"{case:9s} {best['params']:28s} {best['val_BF']:7.4f} "
              f"{best['val_ARI']:6.4f}  feasible={bool(ok)} tied={len(tied)}")

    (EXP / "params_barrier_v9.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print("updated params_barrier_v9.json")


if __name__ == "__main__":
    main()
