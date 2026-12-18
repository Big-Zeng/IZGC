"""The same comparison with one step for both representations.

In `_main_v9.py` each representation sits at the step its own grid selected, and
the two grids disagree on Roads (1.80 against 3.10) and River (1.80 against
2.20).  That is fair to each representation but it confounds the representation
with the step: the two IZGC rows then carry different partitions, so their ARI
differs even though only the envelope was supposed to change.

Here both IZGC rows use the contour's selected step, so the labels are the same
object and the only difference between the rows is the boundary rule.  The alpha
representation is flat above 2.2, so this costs it at most 0.021 F1 (Roads).

    python _main_v9_uniform.py --seeds 20 --workers 9
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes8 as BS8            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")


def _job(params):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg

    case, seed, p = params
    s = BS8.build(case, seed)
    zeros = BS8.barrier_zero_points(s, BS8.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)
    lab, pol = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros, polygonise=True)
    rows = []
    for tag, pl in (("izgc", pol), ("izgc_a", ad._polygonise(s["X"], lab, BE.ALPHA))):
        m = bm.evaluate(s, lab, pl, grid)
        rows.append(dict(scene=case, seed=int(seed), config=tag, step=float(p["grid_size"]),
                         BF=m["BF"], BPrec=m["BPrec"], BRec=m["BRec"], HD95=m["HD95"],
                         BOR=m["BOR"], ARI=m["ARI"], k_pred=m["k_pred"], n_polys=len(pl)))
    return rows


def _init():
    import barrier_experiment as be
    be.H_FACTOR = 1.0


if __name__ == "__main__":
    import argparse
    import csv
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()

    raw = json.loads((EXP / "params_barrier_v9.json").read_text(encoding="utf-8"))["params"]
    jobs = [(c, sd, raw[f"{c}|izgc"]["params"])
            for c in BS8.SCENE_NAMES for sd in range(args.seeds)]
    rows = []
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for part in pool.imap_unordered(_job, jobs, chunksize=1):
            rows.extend(part)
    rows.sort(key=lambda r: (r["scene"], r["config"], r["seed"]))
    out = EXP / "results_v9_uniform.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", out, len(rows))
