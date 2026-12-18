"""The compound-geometry comparison: four configurations on twenty seeds.

The four obstacle classes keep their names from Section 4.5 and are drawn as
compound shapes: a road network of three carriageways, a braided reach with an
island and a tributary, a meander past an irregular lake, and an S-bend channel
broken by a sixteen-unit opening.

Configurations, all on the same scene instance and at the same step:

  izgc      contour regions -- the boundary the method produces itself
  izgc_a    the same labels, alpha-shape boundary at alpha = 0.05
  od        OD-DBSCAN labels, alpha-shape boundary at alpha = 0.05
  blind     IZGC without the zeros, alpha-shape boundary

The step is the one the grid selected, 1.8 units on all four cases.

One task per (case, seed) so the geodesic matrix is built once and shared by the
OD configuration.

    python _main_v8.py --seeds 20 --workers 10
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
DG = 1.80
MS = 5
FIELDS = ["scene", "seed", "config", "BF", "BPrec", "BRec", "HD95", "BOR",
          "UCA", "ARI", "CVR", "SVR", "k_pred", "k_true", "IoU_pen",
          "n_noise", "nn", "band_half"]


def _params():
    raw = json.loads((EXP / "params_barrier_v8.json").read_text(encoding="utf-8"))
    return raw["params"]


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import obstacle_dbscan as ob
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, params = job
    s = BS8.build(case, seed)
    zeros = BS8.barrier_zero_points(s, BS8.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)
    keep = s["y"] > 0
    rows = []

    def add(tag, labels, polys):
        met = bm.evaluate(s, labels, polys, grid)
        rows.append(dict(
            scene=case, seed=int(seed), config=tag,
            BF=float(met["BF"]), BPrec=float(met["BPrec"]),
            BRec=float(met["BRec"]), HD95=float(met["HD95"]),
            BOR=float(met["BOR"]), UCA=float(met.get("UCA", np.nan)),
            ARI=float(adjusted_rand_score(s["y"][keep], labels[keep])),
            CVR=float(met["CVR"]), SVR=float(met["SVR"]),
            k_pred=int(met["k_pred"]), k_true=int(s["k"]),
            IoU_pen=float(met["IoU_pen"]), n_noise=int(s.get("n_noise", 0)),
            nn=float(s["nn"]), band_half=float(s["band_half"])))

    lab, pol = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=DG, R=30.0, min_size=MS, buffer=0),
                           manual_points=zeros, polygonise=True)
    add("izgc", lab, pol)

    add("izgc_a", lab, ad._polygonise(s["X"], lab, BE.ALPHA))

    lab_b, _ = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=DG, R=30.0, min_size=MS, buffer=0),
                           manual_points=[], polygonise=False)
    add("blind", lab_b, ad._polygonise(s["X"], lab_b, BE.ALPHA))

    p = params[f"{case}|OD-DBSCAN"]["params"]
    D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
    lab_o = ob.run_od_dbscan(s["X"], p, s["band"], D=D)
    add("od", lab_o, ad._polygonise(s["X"], lab_o, BE.ALPHA))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    params = _params()
    jobs = [(c, sd, params) for c in BS8.SCENE_NAMES for sd in range(args.seeds)]
    print(f"{len(jobs)} scenes x 4 configurations", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=1)):
            rows.extend(part)
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(jobs)} [{time.time() - t0:.0f}s]", flush=True)

    out = EXP / f"results_v8_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
