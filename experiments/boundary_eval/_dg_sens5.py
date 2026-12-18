"""Sensitivity of IZGC+barrier to the grid step, on the twenty test seeds.

The selection of Delta_g = 1.85 was made on five validation seeds, where the
boundary F1 curve moves by up to 0.06 between neighbouring steps.  A reviewer is
entitled to ask whether the choice survived its own noise, so the same five
steps are re-run on the seeds the table reports, and the spread is written out.

    python _dg_sens5.py --workers 14
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes5 as BS5            # noqa: E402

EXP = "F:/科研/论文/分区论文/GeoInformatica/06_experiments"
STEPS = (1.65, 1.75, 1.85, 1.95, 2.05)


def _init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0


def _task(task):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, dg = task
    s = BS5.build(case, seed)
    zeros = BS5.barrier_zero_points(s, BS5.DB_FIXED)
    p = dict(grid_size=dg, R=30.0, min_size=5, buffer=0, alpha=BE.ALPHA)
    labels, polys = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                                polygonise=True)
    met = bm.evaluate(s, labels, polys, rg.Grid(step=BE.GRID_STEP))
    return dict(case=case, seed=int(seed), dg=float(dg),
                ARI=float(adjusted_rand_score(s["y"], labels)),
                BF=float(met["BF"]), BOR=float(met["BOR"]),
                UCA=float(met["UCA"]), HD95=float(met["HD95"]),
                k_pred=int(met["k_pred"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    import pandas as pd

    tasks = [(c, sd, dg) for c in BS5.SCENE_NAMES for dg in STEPS
             for sd in range(args.seeds)]
    print(f"{len(tasks)} runs", flush=True)
    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for rec in pool.imap_unordered(_task, tasks, chunksize=4):
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(f"{EXP}/results_barrier_v5_dgsens.csv", index=False)
    print(f"wrote results_barrier_v5_dgsens.csv ({len(df)} rows) "
          f"in {time.time() - t0:.0f}s")

    g = df.groupby(["case", "dg"])[["CVR", "BF", "BOR", "UCA", "HD95", "ARI",
                                    "k_pred"]].mean() if "CVR" in df else \
        df.groupby(["case", "dg"])[["BF", "BOR", "UCA", "HD95", "ARI", "k_pred"]].mean()
    lines = ["# Grid-step sensitivity, twenty test seeds", "",
             "| case | Delta_g | BF | BOR (%) | UCA (%) | HD95 | ARI | k_pred |",
             "|---|---|---|---|---|---|---|---|"]
    for case in BS5.SCENE_NAMES:
        for dg in STEPS:
            r = g.loc[(case, dg)]
            lines.append(f"| {case} | {dg:.2f} | {r['BF']:.3f} | "
                         f"{100 * r['BOR']:.1f} | {r['UCA']:.1f} | "
                         f"{r['HD95']:.2f} | {r['ARI']:.3f} | {r['k_pred']:.1f} |")
        sub = g.loc[case]
        lines.append(f"| {case} | **spread** | "
                     f"{sub['BF'].max() - sub['BF'].min():.3f} | "
                     f"{100 * (sub['BOR'].max() - sub['BOR'].min()):.1f} | "
                     f"{sub['UCA'].max() - sub['UCA'].min():.1f} | "
                     f"{sub['HD95'].max() - sub['HD95'].min():.2f} | "
                     f"{sub['ARI'].max() - sub['ARI'].min():.3f} | - |")
    txt = "\n".join(lines) + "\n"
    open(f"{EXP}/summary_barrier_v5_dgsens.md", "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
