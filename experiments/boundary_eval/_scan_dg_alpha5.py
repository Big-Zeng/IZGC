"""Delta_g sweep with the alpha-shape boundary.

The main table tunes Delta_g for the contour.  This run tunes it for the case
the reviewer will ask about: IZGC labels, alpha-shape boundary, no contour at
all.  alpha is held at 0.05 so the only difference to OD-DBSCAN is where the
labels come from.

Stage 1 is coarse (0.02); stage 2 refines around the best step of each case.
Selection uses the five validation seeds; the twenty test seeds are only used
for the final confirmation, so the choice is not made on the reported numbers.

    python _scan_dg_alpha5.py --step 0.02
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
ALPHA = 0.05
SCENES = list(BS5.SCENE_NAMES)
METHOD = "IZGC-alpha"


def _init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0


def _one(case, seed, dg):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    import barrier_scenes5 as bs5

    s = bs5.build(case, seed)
    zeros = bs5.barrier_zero_points(s, bs5.DB_FIXED)
    p = dict(grid_size=dg, R=30.0, min_size=5, buffer=0)
    labels, _ = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                            polygonise=False)
    polys = ad._polygonise(s["X"], labels, ALPHA)
    met = bm.evaluate(s, labels, polys, rg.Grid(step=BE.GRID_STEP))
    return dict(scene=case, seed=int(seed), dg=float(dg), alpha=ALPHA,
                BF=met["BF"], BPrec=met["BPrec"], BRec=met["BRec"],
                HD95=met["HD95"], BOR=met["BOR"], UCA=met["UCA"],
                ARI=met["ARI"], k_pred=met["k_pred"], n_polys=len(polys))


def _task(job):
    case, dgs, seeds = job
    out = []
    for dg in dgs:
        for sd in seeds:
            out.append(_one(case, sd, dg))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--lo", type=float, default=1.0)
    ap.add_argument("--hi", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--tag", default="coarse")
    ap.add_argument("--case", default=None)
    ap.add_argument("--seeds", type=int, default=0)
    args = ap.parse_args()

    grid = np.round(np.arange(args.lo, args.hi + 1e-9, args.step), 4)
    seeds = list(range(args.seeds)) if args.seeds else list(BE.VALID_SEEDS)
    cases = [args.case] if args.case else SCENES
    # one job per (case, chunk) to keep the queue short
    chunk = 10
    jobs = [(c, [float(g) for g in grid[i:i + chunk]], seeds)
            for c in cases for i in range(0, len(grid), chunk)]

    print(f"{len(cases)} cases x {len(grid)} steps x {len(seeds)} seeds "
          f"= {len(cases) * len(grid) * len(seeds)} runs", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=1)):
            rows.extend(part)
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(jobs)} [{time.time() - t0:.0f}s]",
                      flush=True)

    fields = list(rows[0].keys())
    out = EXP / f"results_scan_dga5_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(sorted(rows, key=lambda r: (r["scene"], r["dg"], r["seed"])))
    print(f"wrote {out} ({len(rows)} rows)")

    # per-case best on the validation seeds
    summary = {}
    print(f"\n{'case':8s} {'best dg':>8s} {'BF':>7s} {'BOR%':>6s} {'HD95':>6s}")
    for case in cases:
        rs = [r for r in rows if r["scene"] == case]
        if not rs:
            continue
        by = {}
        for r in rs:
            by.setdefault(r["dg"], []).append(r["BF"])
        means = {k: float(np.mean(v)) for k, v in by.items()}
        dg = max(means, key=means.get)
        sel = [r for r in rs if r["dg"] == dg]
        summary[case] = dict(dg=dg, BF=means[dg],
                             BOR=float(np.mean([r["BOR"] for r in sel])),
                             HD95=float(np.mean([r["HD95"] for r in sel])))
        print(f"{case:8s} {dg:8.3f} {means[dg]:7.3f} "
              f"{100 * summary[case]['BOR']:6.1f} {summary[case]['HD95']:6.2f}")

    mean_of_best = float(np.mean([v["BF"] for v in summary.values()]))
    print(f"\nmean BF over the four per-case optima: {mean_of_best:.3f}")
    (EXP / f"params_scan_dga5_{args.tag}.json").write_text(
        json.dumps(dict(alpha=ALPHA, step=args.step, seeds=seeds,
                        per_case=summary, mean_BF=mean_of_best), indent=1),
        encoding="utf-8")
    return rows


if __name__ == "__main__":
    main()
