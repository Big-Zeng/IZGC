"""The partner control: OD-DBSCAN labels swept over the same alpha grid.

`_alpha_izgc5.py` gives IZGC an alpha-shape boundary.  This module gives
OD-DBSCAN the identical treatment, so the comparison holds the boundary rule
fixed on both sides and only the labels differ -- or, when both are allowed
their own best alpha, holds nothing fixed except the data.

The clustering parameters are the ones selected in `params_barrier_v5.json`
(eps and min_samples chosen by boundary F1), so nothing here re-tunes the
labels.

    python _alpha_od5.py --workers 12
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
import barrier_scenes5 as BS5            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
RADII = (4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24, 28, 34, 40)
N_MAIN = 20
SCENES = list(BS5.SCENE_NAMES)
METHOD = "OD-DBSCAN-alpha"

PARAMS = json.loads((EXP / "params_barrier_v5.json").read_text(encoding="utf-8"))


def _init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0


def _task(task):
    import adapters as ad
    import barrier_metrics as bm
    import obstacle_dbscan as ob
    import regions as rg
    import barrier_scenes5 as bs5

    case, seed = task
    s = bs5.build(case, seed)
    p = dict(PARAMS[f"{case}|OD-DBSCAN"]["params"])

    D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
    labels = ob.run_od_dbscan(s["X"], p, s["band"], D=D)
    grid = rg.Grid(step=BE.GRID_STEP)

    rows = []
    for r in RADII:
        polys = ad._polygonise(s["X"], labels, 1.0 / r)
        met = bm.evaluate(s, labels, polys, grid)
        rows.append(dict(
            scene=case, seed=int(seed), method=METHOD, radius=float(r),
            alpha=round(1.0 / r, 4),
            eps=p["eps"], min_samples=p["min_samples"],
            BF=met["BF"], BPrec=met["BPrec"], BRec=met["BRec"],
            HD95=met["HD95"], BOR=met["BOR"], UCA=met["UCA"],
            ARI=met["ARI"], CVR=met["CVR"], k_pred=met["k_pred"],
            n_polys=len(polys)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    tasks = [(c, sd) for c in SCENES for sd in range(N_MAIN)]
    print(f"{len(tasks)} scenes x seeds, {len(RADII)} radii each", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, tasks, chunksize=1)):
            rows.extend(part)
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]", flush=True)

    fields = ["scene", "seed", "method", "radius", "alpha", "eps",
              "min_samples", "BF", "BPrec", "BRec", "HD95", "BOR", "UCA",
              "ARI", "CVR", "k_pred", "n_polys"]
    out = EXP / "results_alpha5_od_all.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(sorted(rows, key=lambda r: (r["scene"], r["radius"],
                                                 r["seed"])))
    print(f"wrote {out} ({len(rows)} rows)")

    # the main table is alpha = 0.05 (radius 20), matching `results_alpha5_main.csv`;
    # filtering on the seed would be a no-op since every row is already a test seed
    picked = [r for r in rows if abs(r["alpha"] - 0.05) < 1e-9]
    main_out = EXP / "results_alpha5_od_main.csv"
    with open(main_out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(sorted(picked, key=lambda r: (r["scene"], r["seed"])))
    print(f"wrote {main_out} ({len(picked)} rows)")
    return rows


if __name__ == "__main__":
    main()
