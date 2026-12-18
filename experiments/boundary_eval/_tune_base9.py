"""Tune every baseline on the four compound scenes, same objective as IZGC.

The comparison is only as honest as the tuning, so each family is searched over
its own grid on the same five validation seeds with boundary F1 as the
objective -- exactly the protocol the contour method and OD-DBSCAN have been
given since v5 -- subject to one admissibility condition:

    boundary F1 is maximised among configurations whose ARI is at least 0.95.

The condition is not cosmetic.  A single land mass can always be cut in two,
and two alpha-hulls fit the shore better than one, so an unconstrained F1
search rewards over-segmentation: on the passage, spectral clustering with
k = 2 reaches F1 0.830 against 0.690 for the correct k = 1 while its ARI
collapses to about 0.5.  Every configuration is therefore judged at the same
admissibility bar, the contour method's step included.

One worker per case, because the geodesic matrix (the expensive object) is
built once per validation seed and shared by every configuration of every
geodesic method.

    python _tune_base9.py --workers 4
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
OUT = EXP / "params_barrier_v9.json"
VAL_SEEDS = (0, 1, 2, 3, 4)
ARI_MIN = 0.95

METHODS = ("OD-DBSCAN", "OD-OPTICS", "OD-Agglo", "OD-Spectral", "DBSCAN-Euclid")


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _key(params):
    """Canonical tie-break order: smaller first, lexicographic on the names."""
    items = [(k, v) for k, v in params.items()]
    return tuple((k, (v if isinstance(v, str) else float(v)))
                 for k, v in sorted(items))


def _task(case):
    import adapters as ad
    import barrier_metrics as bm
    import baselines_geodesic as BG
    import obstacle_dbscan as ob
    import regions as rg

    grid = rg.Grid(step=BE.GRID_STEP)
    cache = []
    for vs in VAL_SEEDS:
        s = BS8.build(case, vs)
        D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
        cache.append((s, D))

    rows = []
    for name in METHODS:
        for params in BG.GRIDS[name]:
            bfs, aris = [], []
            for s, D in cache:
                try:
                    lab = BG.run(name, s["X"], s["k"], params, D=D)
                except Exception:
                    bfs.append(0.0)
                    aris.append(0.0)
                    continue
                pol = ad._polygonise(s["X"], lab, BE.ALPHA)
                met = bm.evaluate(s, lab, pol, grid)
                ok = met["k_pred"] >= 1 and np.isfinite(met["BF"])
                bfs.append(float(met["BF"]) if ok else 0.0)
                aris.append(float(met["ARI"]))
            rows.append(dict(case=case, method=name, params=json.dumps(params),
                             val_BF=float(np.mean(bfs)),
                             val_ARI=float(np.mean(aris)),
                             n_feasible=int(np.sum(np.array(aris) >= ARI_MIN))))
    return case, rows


def _select(rows):
    """Best F1 among admissible configurations; ties to the smaller tuple."""
    ok = [r for r in rows if r["val_ARI"] >= ARI_MIN]
    pool = ok if ok else rows
    top = max(r["val_BF"] for r in pool)
    tied = [r for r in pool if r["val_BF"] >= top - 1e-9]
    best = min(tied, key=lambda r: _key(json.loads(r["params"])))
    return best, bool(ok), len(tied)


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

    with open(EXP / "results_v9_tuning.csv", "w", newline="",
              encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(allrows[0]))
        wr.writeheader()
        wr.writerows(allrows)

    payload = {}
    print(f"\n{'case':8s} {'method':13s} {'params':40s} {'BF':>7s} {'ARI':>6s}")
    for case in BS8.SCENE_NAMES:
        for name in METHODS:
            rows = [r for r in allrows if r["case"] == case and r["method"] == name]
            best, feasible, n_tied = _select(rows)
            payload[f"{case}|{name}"] = dict(
                params=json.loads(best["params"]), val_BF=best["val_BF"],
                val_ARI=best["val_ARI"], feasible=feasible, n_tied=n_tied)
            print(f"{case:8s} {name:13s} {best['params']:40s} "
                  f"{best['val_BF']:7.4f} {best['val_ARI']:6.3f}"
                  f"{'' if feasible else '  <<< no admissible config'}")

    # the contour configurations come from the step sweep, with the same bar
    sweep = EXP / "results_v9_sweep_grid.csv"
    if sweep.exists():
        import pandas as pd
        d = pd.read_csv(sweep)
        g = (d.groupby(["case", "config", "dg"])
             [["BF", "ARI"]].mean().reset_index())
        for case in BS8.SCENE_NAMES:
            for cfg in ("izgc", "izgc_a"):
                sub = g[(g.case == case) & (g.config == cfg)]
                ok = sub[sub.ARI >= ARI_MIN]
                pool = ok if len(ok) else sub
                top = pool.BF.max()
                best = pool[pool.BF >= top - 1e-9].sort_values("dg").iloc[0]
                payload[f"{case}|{cfg}"] = dict(
                    params=dict(grid_size=float(best.dg), R=30.0, min_size=5,
                                buffer=0),
                    val_BF=float(best.BF), val_ARI=float(best.ARI),
                    feasible=bool(len(ok)), n_tied=int((pool.BF >= top - 1e-9).sum()),
                    source="sweep")
                print(f"{case:8s} {cfg:13s} dg={best.dg:.2f} "
                      f"{best.BF:7.4f} {best.ARI:6.3f}")

    json.dump(dict(params=payload,
                   meta=dict(seeds_val=list(VAL_SEEDS), alpha=BE.ALPHA,
                             zeros=BS8.DB_FIXED, ari_min=ARI_MIN,
                             objective="boundary F1 subject to ARI >= 0.95")),
              open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
