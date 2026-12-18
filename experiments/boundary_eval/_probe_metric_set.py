"""Metric-set probe: BF, IoU, ARI, HD95 in one pass, plus the sensitivity numbers.

The paper currently reports BOR, UCA, BF, HD95.  This computes what the proposed
set (BF, IoU, ARI, HD95) would show for the same twelve case-configuration cells,
so the two sets can be compared cell by cell instead of argued about in the
abstract.  HD90 and HD99 come along for free: `HD95_alpha` in the request was
ambiguous between "the 95th percentile" and "some other alpha", so the script
emits the neighbours and the caption can pin whichever is meant.

Configurations per case, twenty seeds each:

  contour  IZGC + zeros, contour boundary, Delta_g = 1.85  (the paper's setting)
  izgc-a   IZGC labels, alpha-shape boundary at 0.05, Delta_g = selected
  od-a     OD-DBSCAN labels, the same alpha-shape boundary

    python _probe_metric_set.py --workers 14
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
import barrier_scenes5 as BS5            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
ALPHA = 0.05
DG_CONTOUR = 1.85
DG_ALPHA = {"roads": 2.140, "river": 2.095, "lake": 1.920, "bridge": 1.710}
CASES = list(BS5.SCENE_NAMES)


def _init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0


def _pct(scene, polys, grid, p):
    import regions as rg

    gt = np.vstack([rg.boundary_points(q, grid.step) for q in scene["polys"]])
    if not polys:
        return np.nan
    pr = np.vstack([rg.boundary_points(q, grid.step) for q in polys])
    d = np.r_[rg.nn_distances(pr, gt), rg.nn_distances(gt, pr)]
    return float(np.percentile(d, p) / grid.diag * 100.0)


def _ucas(scene, polys):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    land = scene.get("dry_land")
    if land is None:
        return np.nan
    rings = [p if hasattr(p, "area") else Polygon(p) for p in polys]
    got = unary_union(rings) if rings else land.difference(land)
    return float(100.0 * (1.0 - got.intersection(land).area / land.area))


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import metrics as MT
    import obstacle_dbscan as ob
    import regions as rg
    import barrier_scenes5 as bs5
    from sklearn.metrics import adjusted_rand_score

    case, seed = job
    s = bs5.build(case, seed)
    zeros = bs5.barrier_zero_points(s, bs5.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)
    par = dict(BE.OD_PARAMS[case]) if hasattr(BE, "OD_PARAMS") else None
    import json
    P = json.loads((EXP / "params_barrier_v5.json").read_text(encoding="utf-8"))

    runs = []

    lab_c, pol_c = ad.run_izgc(s["X"], s["k"],
                               dict(grid_size=DG_CONTOUR, R=30.0, min_size=5,
                                    buffer=0),
                               manual_points=zeros, polygonise=True)
    runs.append(("contour", lab_c, pol_c))

    lab_i, _ = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=DG_ALPHA[case], R=30.0, min_size=5,
                                buffer=0),
                           manual_points=zeros, polygonise=False)
    runs.append(("izgc-alpha", lab_i, ad._polygonise(s["X"], lab_i, ALPHA)))

    p = dict(P[f"{case}|OD-DBSCAN"]["params"])
    D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
    lab_o = ob.run_od_dbscan(s["X"], p, s["band"], D=D)
    runs.append(("od-alpha", lab_o, ad._polygonise(s["X"], lab_o, ALPHA)))

    rows = []
    for tag, labels, polys in runs:
        met = MT.evaluate(s, polys, labels, grid)
        bor, _ = bm.barrier_overlap(polys, s.get("barrier_poly"))
        rows.append(dict(
            scene=case, seed=int(seed), config=tag,
            BF=met["BF"], BPrec=met["BPrec"], BRec=met["BRec"],
            IoU=met["IoU_pen"], IoU_match=met["IoU_match"],
            ARI=float(adjusted_rand_score(s["y"], labels)),
            HD95=met["HD95pct"], HD90=_pct(s, polys, grid, 90),
            HD99=_pct(s, polys, grid, 99),
            BOR=bor, UCA=_ucas(s, polys),
            k_pred=met["k_pred"], n_polys=len(polys)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    jobs = [(c, sd) for c in CASES for sd in range(20)]
    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=1)):
            rows.extend(part)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(jobs)} [{time.time() - t0:.0f}s]", flush=True)

    out = EXP / "results_metricset_probe.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(sorted(rows, key=lambda r: (r["scene"], r["config"], r["seed"])))
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
