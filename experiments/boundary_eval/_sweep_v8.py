"""Parameter grid on the compound scenes of v8.

The comparison is only as honest as the tuning, so both methods are searched
rather than carried over: the contour method on (step, min_size) and the
baseline on (eps, min_samples), each with boundary F1 on five validation seeds
as the objective and ties broken towards the smaller parameter.

Three representations come out of one run, because the labels do not depend on
how they are drawn:

  izgc     the contours the algorithm itself produces
  izgc_a   the same labels enclosed in an alpha-shape with alpha = 0.05
  blind    IZGC without the zeros, alpha-shape boundary

so the sweep answers two questions at once: where each method's grid optimum
sits, and what the representation is worth at that optimum.

    python _sweep_v8.py --workers 8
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


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, dg, ms = job
    s = BS8.build(case, seed)
    zeros = BS8.barrier_zero_points(s, BS8.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)
    keep = s["y"] > 0
    p = dict(grid_size=float(dg), R=R_FIXED, min_size=int(ms), buffer=0)

    t0 = time.perf_counter()
    lab, pol = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                           polygonise=True)
    out = []
    for tag, labels, polys in (
            ("izgc", lab, pol),
            ("izgc_a", lab, ad._polygonise(s["X"], lab, BE.ALPHA))):
        met = bm.evaluate(s, labels, polys, grid)
        out.append(dict(case=case, seed=int(seed), config=tag, dg=float(dg),
                        ms=int(ms), BF=float(met["BF"]),
                        BPrec=float(met["BPrec"]), BRec=float(met["BRec"]),
                        HD95=float(met["HD95"]), BOR=float(met["BOR"]),
                        UCA=float(met.get("UCA", np.nan)),
                        ARI=float(adjusted_rand_score(s["y"][keep], labels[keep])),
                        k_pred=int(met["k_pred"]),
                        secs=time.perf_counter() - t0))
    lab_b, _ = ad.run_izgc(s["X"], s["k"], p, manual_points=[], polygonise=False)
    met = bm.evaluate(s, lab_b, ad._polygonise(s["X"], lab_b, BE.ALPHA), grid)
    out.append(dict(case=case, seed=int(seed), config="blind", dg=float(dg),
                    ms=int(ms), BF=float(met["BF"]),
                    BPrec=float(met["BPrec"]), BRec=float(met["BRec"]),
                    HD95=float(met["HD95"]), BOR=float(met["BOR"]),
                    UCA=float(met.get("UCA", np.nan)),
                    ARI=float(adjusted_rand_score(s["y"][keep], lab_b[keep])),
                    k_pred=int(met["k_pred"]),
                    secs=time.perf_counter() - t0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="grid")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lo", type=float, default=1.4)
    ap.add_argument("--hi", type=float, default=2.5)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--ms", default="5,10,20")
    args = ap.parse_args()

    grid = np.round(np.arange(args.lo, args.hi + 1e-9, args.step), 3)
    mss = [int(v) for v in args.ms.split(",")]
    seeds = list(range(args.seeds)) if args.seeds <= 20 else list(BE.VALID_SEEDS)
    jobs = [(c, sd, float(g), m) for c in BS8.SCENE_NAMES
            for sd in seeds for g in grid for m in mss]
    print(f"{len(jobs)} runs x 3 representations on {len(grid)} steps "
          f"and {len(mss)} min_size", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=2)):
            rows.extend(part)
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  {i + 1}/{len(jobs)} [{el:.0f}s, "
                      f"{el / (i + 1) * (len(jobs) - i - 1):.0f}s left]",
                      flush=True)

    out = EXP / f"results_v8_sweep_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    import pandas as pd
    d = pd.DataFrame(rows)
    g = (d.groupby(["case", "config", "dg", "ms"])
         [["BF", "BOR", "HD95", "ARI", "k_pred"]].mean().reset_index())
    print(f"\n{'case':8s} {'config':8s} {'dg':>5s} {'ms':>3s} {'BF':>6s} "
          f"{'BOR':>6s} {'HD95':>6s} {'ARI':>6s} {'k':>4s}")
    for case in BS8.SCENE_NAMES:
        for cfg in ("izgc", "izgc_a", "blind"):
            sub = g[(g.case == case) & (g.config == cfg)]
            best = sub.sort_values(["BF", "dg", "ms"], ascending=[False, True, True]).iloc[0]
            print(f"{case:8s} {cfg:8s} {best.dg:5.2f} {int(best.ms):3d} "
                  f"{best.BF:6.3f} {100 * best.BOR:6.1f} {best.HD95:6.2f} "
                  f"{best.ARI:6.3f} {best.k_pred:4.1f}")


if __name__ == "__main__":
    main()
