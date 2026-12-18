"""The full-range comparison: two contour configurations against five baselines.

Each configuration sits at the step (or parameter tuple) its own grid selected
on the five validation seeds, with boundary F1 as the objective for every
method, so no configuration is judged at a hand-picked setting.

  izgc           IZGC with the zero lattice, own contours
  izgc_a         the same, enclosed in an alpha-shape at alpha = 0.05
  OD-DBSCAN      geodesic DBSCAN
  OD-OPTICS      geodesic OPTICS, xi extraction
  OD-Agglo       average/complete/single link on the geodesic metric
  OD-Spectral    spectral cut on the geodesic kNN graph
  DBSCAN-Euclid  the same algorithm as OD-DBSCAN with the metric left alone

The geodesic matrix is built once per (case, seed) and shared by the four
geodesic baselines.

    python _main_v9.py --seeds 20 --workers 9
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
CONFIGS = ("izgc", "izgc_a", "OD-DBSCAN", "OD-OPTICS", "OD-Agglo",
           "OD-Spectral", "DBSCAN-Euclid")
FIELDS = ["scene", "seed", "config", "BF", "BPrec", "BRec", "HD95", "BOR",
          "UCA", "ARI", "CVR", "k_pred", "k_true", "n_polys", "noise", "secs"]


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import baselines_geodesic as BG
    import obstacle_dbscan as ob
    import regions as rg

    case, seed, params = job
    s = BS8.build(case, seed)
    zeros = BS8.barrier_zero_points(s, BS8.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)
    rows = []

    def record(tag, labels, polys, t0):
        met = bm.evaluate(s, labels, polys, grid)
        rows.append(dict(
            scene=case, seed=int(seed), config=tag,
            BF=float(met["BF"]), BPrec=float(met["BPrec"]),
            BRec=float(met["BRec"]), HD95=float(met["HD95"]),
            BOR=float(met["BOR"]), UCA=float(met.get("UCA", np.nan)),
            ARI=float(met["ARI"]), CVR=float(met["CVR"]),
            k_pred=int(met["k_pred"]), k_true=int(s["k"]),
            n_polys=int(len(polys)), noise=float(met["noise"]),
            secs=time.perf_counter() - t0))

    # -- the two contour configurations -------------------------------------
    for tag in ("izgc", "izgc_a"):
        rec = params.get(f"{tag}", params.get("izgc"))
        p = rec["params"]
        t0 = time.perf_counter()
        lab, pol = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                              polygonise=True)
        if tag == "izgc":
            record(tag, lab, pol, t0)
        else:
            record(tag, lab, ad._polygonise(s["X"], lab, BE.ALPHA), t0)

    # -- the baselines ------------------------------------------------------
    D = None
    for tag in CONFIGS[2:]:
        rec = params.get(tag)
        if rec is None:
            continue
        if tag != "DBSCAN-Euclid" and D is None:
            D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
        t0 = time.perf_counter()
        try:
            lab = BG.run(tag, s["X"], s["k"], rec["params"], D=D)
        except Exception:
            continue
        record(tag, lab, ad._polygonise(s["X"], lab, BE.ALPHA), t0)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    raw = json.loads((EXP / "params_barrier_v9.json").read_text(encoding="utf-8"))
    all_p = raw["params"]

    jobs = [(c, sd, {k.split("|")[1]: v for k, v in all_p.items()
                     if k.startswith(c + "|")})
            for c in BS8.SCENE_NAMES for sd in range(args.seeds)]
    print(f"{len(jobs)} scenes x {len(CONFIGS)} configurations", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=1)):
            rows.extend(part)
            if (i + 1) % 5 == 0:
                el = time.time() - t0
                print(f"  {i + 1}/{len(jobs)} [{el:.0f}s, "
                      f"{el / (i + 1) * (len(jobs) - i - 1):.0f}s left]",
                      flush=True)

    out = EXP / f"results_v9_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    import pandas as pd
    d = pd.DataFrame(rows)
    g = (d.groupby(["scene", "config"])
         [["BF", "BPrec", "BRec", "HD95", "BOR", "ARI", "k_pred"]]
         .mean().round(3))
    print(g.to_string())


if __name__ == "__main__":
    main()
