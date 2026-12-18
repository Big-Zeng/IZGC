"""OD-DPC-FWSN on the four compound scenes, twenty seeds, one configuration.

Same protocol as `_main_v9_uniform.py`: the configuration is the one the
validation seeds selected in `_tune_dpc9.py`, landscape closed, seed only
changes the draw.  Written to its own file so the three-row table of
`results_v9_uniform.csv` is untouched and the new row can be merged beside it.

    python _main_dpc9.py --seeds 20 --workers 4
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
NAME = "OD-DPC-FWSN"
FIELDS = ["scene", "seed", "config", "BF", "BPrec", "BRec", "HD95", "BOR",
          "UCA", "ARI", "CVR", "k_pred", "k_true", "n_polys", "noise", "secs"]


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import obstacle_dbscan as ob
    import regions as rg
    from dpc_geodesic import dpc_fwsn, geodesic_scaled

    case, seed, params = job
    s = BS8.build(case, seed)
    D = geodesic_scaled(ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP),
                        s["X"])
    grid = rg.Grid(step=BE.GRID_STEP)
    t0 = time.perf_counter()
    lab = dpc_fwsn(D, params["n_clusters"], params["k"])
    pol = ad._polygonise(s["X"], lab, BE.ALPHA)
    met = bm.evaluate(s, lab, pol, grid)
    return [dict(
        scene=case, seed=int(seed), config=NAME,
        BF=float(met["BF"]), BPrec=float(met["BPrec"]), BRec=float(met["BRec"]),
        HD95=float(met["HD95"]), BOR=float(met["BOR"]),
        UCA=float(met.get("UCA", np.nan)), ARI=float(met["ARI"]),
        CVR=float(met["CVR"]), k_pred=int(met["k_pred"]), k_true=int(s["k"]),
        n_polys=int(len(pol)), noise=float(met["noise"]),
        secs=time.perf_counter() - t0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    raw = json.loads((EXP / "params_barrier_v9.json").read_text(encoding="utf-8"))
    jobs = []
    for c in BS8.SCENE_NAMES:
        rec = raw["params"].get(f"{c}|{NAME}")
        if rec is None:
            raise SystemExit(f"{c}|{NAME} missing: run _tune_dpc9.py first")
        pr = rec["params"]
        jobs += [(c, sd, pr) for sd in range(args.seeds)]

    rows, t0 = [], time.time()
    with mp.Pool(min(args.workers, 4), initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=1)):
            rows.extend(part)
            if (i + 1) % 4 == 0:
                el = time.time() - t0
                print(f"  {i + 1}/{len(jobs)} [{el:.0f}s]", flush=True)

    out = EXP / "results_dpc9_main.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    import pandas as pd
    d = pd.DataFrame(rows)
    g = (d.groupby("scene")[["BF", "BPrec", "BRec", "HD95", "BOR", "ARI", "k_pred"]]
         .mean().round(3))
    print(g.to_string())


if __name__ == "__main__":
    main()
