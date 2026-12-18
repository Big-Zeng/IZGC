"""Search the published step range on the four compound scenes.

Section 3.5 of the manuscript defines Delta_g on (0.5, 5.0); every earlier round
of this experiment searched a window around the expected optimum instead, which
invites the objection that the window was drawn around the answer.  This script
searches the whole published interval at 0.1, for both representations the
contour method can be drawn in:

  izgc     the contours the algorithm itself produces
  izgc_a   the same labels enclosed in an alpha-shape with alpha = 0.05

`min_size` stays at the paper's theta = 5.  The v8 sweep carried {5, 10, 20}
and found the three bit-identical in boundary F1, so it is not an axis here.

    python _sweep_v9.py --workers 9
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
import barrier_scenes8 as BS8            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
R_FIXED = 30.0
MS = 5


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, dg = job
    s = BS8.build(case, seed)
    zeros = BS8.barrier_zero_points(s, BS8.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)
    keep = s["y"] > 0
    p = dict(grid_size=float(dg), R=R_FIXED, min_size=MS, buffer=0)

    t0 = time.perf_counter()
    lab, pol = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                           polygonise=True)
    secs = time.perf_counter() - t0
    out = []
    for tag, labels, polys in (("izgc", lab, pol),
                               ("izgc_a", lab,
                                ad._polygonise(s["X"], lab, BE.ALPHA))):
        met = bm.evaluate(s, labels, polys, grid)
        out.append(dict(case=case, seed=int(seed), config=tag, dg=float(dg),
                        ms=MS, BF=float(met["BF"]),
                        BPrec=float(met["BPrec"]), BRec=float(met["BRec"]),
                        HD95=float(met["HD95"]), BOR=float(met["BOR"]),
                        UCA=float(met.get("UCA", np.nan)),
                        ARI=float(adjusted_rand_score(s["y"][keep],
                                                      labels[keep])),
                        k_pred=int(met["k_pred"]), n_polys=len(polys),
                        secs=secs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--tag", default="grid")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lo", type=float, default=1.0)
    ap.add_argument("--hi", type=float, default=5.0)
    ap.add_argument("--step", type=float, default=0.1)
    args = ap.parse_args()

    grid = np.round(np.arange(args.lo, args.hi + 1e-9, args.step), 2)
    seeds = list(range(args.seeds))
    jobs = [(c, sd, float(g)) for c in BS8.SCENE_NAMES
            for sd in seeds for g in grid]
    print(f"{len(jobs)} IZGC runs on {len(grid)} steps "
          f"({grid[0]:.1f}..{grid[-1]:.1f}), {args.seeds} seeds", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=4)):
            rows.extend(part)
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  {i + 1}/{len(jobs)} [{el:.0f}s, "
                      f"{el / (i + 1) * (len(jobs) - i - 1):.0f}s left]",
                      flush=True)

    out = EXP / f"results_v9_sweep_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    import pandas as pd
    d = pd.DataFrame(rows)
    g = (d.groupby(["case", "config", "dg"])
         [["BF", "BPrec", "BRec", "BOR", "HD95", "ARI", "k_pred"]]
         .mean().reset_index())
    print(f"\n{'case':8s} {'config':7s} {'dg':>5s} {'BF':>6s} {'BPrec':>6s} "
          f"{'BRec':>6s} {'BOR':>6s} {'HD95':>6s} {'ARI':>6s} {'k':>5s}")
    for case in BS8.SCENE_NAMES:
        for cfg in ("izgc", "izgc_a"):
            sub = g[(g.case == case) & (g.config == cfg)]
            best = sub.sort_values(["BF", "dg"], ascending=[False, True]).iloc[0]
            print(f"{case:8s} {cfg:7s} {best.dg:5.2f} {best.BF:6.3f} "
                  f"{best.BPrec:6.3f} {best.BRec:6.3f} {100 * best.BOR:6.1f} "
                  f"{best.HD95:6.2f} {best.ARI:6.3f} {best.k_pred:5.1f}")


if __name__ == "__main__":
    main()
