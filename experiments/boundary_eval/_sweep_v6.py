"""Grid-step sweep on the harder scenes of v6.

The step that Table 9 uses (1.85) was selected when the band was six units wide.
v6 narrows it, and the probe shows the contour fragmenting at 1.85 -- 4.5 regions
where the truth has three -- so the step has to be selected again before any
comparison is run.  Same protocol as v5: boundary F1 is the objective, the mean
over the four cases picks the step, ARI is reported untuned.

    python _sweep_v6.py --workers 8
    python _sweep_v6.py --half 1.75 --jitter 0.12 --noise 0 --workers 8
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
import barrier_scenes6 as BS6            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
GRID = np.round(np.arange(1.0, 4.0001, 0.05), 3)


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, dg, cfg = job
    s = BS6.build(case, seed, cfg)
    zeros = BS6.BS5.barrier_zero_points(s, BS6.BS5.DB_FIXED)
    t0 = time.perf_counter()
    labels, polys = ad.run_izgc(s["X"], s["k"],
                                dict(grid_size=float(dg), R=30.0, min_size=5,
                                     buffer=0),
                                manual_points=zeros, polygonise=True)
    met = bm.evaluate(s, labels, polys, rg.Grid(step=BE.GRID_STEP))
    keep = s["y"] > 0
    return dict(case=case, seed=int(seed), dg=float(dg),
                ARI=float(adjusted_rand_score(s["y"][keep], labels[keep])),
                BF=float(met["BF"]), BOR=float(met["BOR"]),
                UCA=float(met.get("UCA", np.nan)), HD95=float(met["HD95"]),
                k_pred=int(met["k_pred"]), k_true=int(s["k"]),
                secs=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="coarse")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--half", type=float, default=None)
    ap.add_argument("--jitter", type=float, default=None)
    ap.add_argument("--noise", type=float, default=None)
    ap.add_argument("--ramp-lo", type=float, default=None)
    args = ap.parse_args()

    cfg = {}
    for key, val in (("half", args.half), ("jitter", args.jitter),
                     ("noise", args.noise)):
        if val is not None:
            cfg[key] = val
    if args.ramp_lo is not None:
        cfg["ramp"] = (args.ramp_lo, 1.0)

    seeds = list(range(args.seeds)) if args.seeds <= 20 else list(BE.VALID_SEEDS)
    jobs = [(c, sd, float(g), cfg) for c in BS6.SCENE_NAMES
            for sd in seeds for g in GRID]
    print(f"{len(jobs)} runs, cfg {cfg or 'defaults'}", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, rec in enumerate(pool.imap_unordered(_task, jobs, chunksize=2)):
            rows.append(rec)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)} [{time.time() - t0:.0f}s]", flush=True)

    out = EXP / f"results_v6_sweep_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    print(f"\n{'case':8s} {'best dg':>7s} {'BF':>6s} {'ARI':>6s} {'k':>4s} | "
          f"BF@1.85 {'ARI@1.85':>9s} {'k@1.85':>7s}")
    for c in BS6.SCENE_NAMES:
        sub = [r for r in rows if r["case"] == c]
        by = {}
        for r in sub:
            by.setdefault(r["dg"], []).append(r)
        means = {g: float(np.mean([x["BF"] for x in v])) for g, v in by.items()}
        best = min(means, key=lambda k: (-means[k], k))
        b = by[best]
        at185 = [r for r in sub if abs(r["dg"] - 1.85) < 1e-9]
        print(f"{c:8s} {best:7.2f} {means[best]:6.3f} "
              f"{np.mean([x['ARI'] for x in b]):6.3f} "
              f"{np.mean([x['k_pred'] for x in b]):4.1f} | "
              f"{np.mean([x['BF'] for x in at185]):8.3f} "
              f"{np.mean([x['ARI'] for x in at185]):9.3f} "
              f"{np.mean([x['k_pred'] for x in at185]):7.1f}")


if __name__ == "__main__":
    main()
