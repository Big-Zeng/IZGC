"""Is the band width the knob that separates "constraint matters" from "grid
resolves the constraint"?

Two forces pull in opposite directions.  The band has to be narrow enough that a
naive DBSCAN bridges it, otherwise the zero lattice has nothing to do and the
crossing rate of the blind control falls to zero.  It also has to be wide enough
relative to the grid step, because the zero lattice puts three lines (two banks
and the axis) inside the band and a band thinner than two cells cannot hold
them; the contour then wanders into the water and BOR rises for IZGC alone.

This prints the three configurations against the band half-width at the step the
sweep selected, so the width can be chosen on evidence.

    python _probe_band_v6.py --halves 1.75 2.0 2.25 2.5 --seeds 10
"""

from __future__ import annotations

import argparse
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
import barrier_scenes6 as BS6            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
DG = 1.85


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import obstacle_dbscan as ob
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, half, p_od = job
    cfg = dict(half=half, jitter=0.12, noise=0.0, ramp=(1.0, 1.0))
    s = BS6.build(case, seed, cfg)
    zeros = BS6.BS5.barrier_zero_points(s, BS6.BS5.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)
    keep = s["y"] > 0
    out = []

    lab, pol = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=DG, R=30.0, min_size=28, buffer=0),
                           manual_points=zeros, polygonise=True)
    m = bm.evaluate(s, lab, pol, grid)
    out.append(dict(half=half, case=case, seed=seed, config="izgc",
                    BF=m["BF"], BOR=m["BOR"], HD95=m["HD95"], CVR=m["CVR"],
                    k=m["k_pred"],
                    ARI=adjusted_rand_score(s["y"][keep], lab[keep])))

    lab_b, _ = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=DG, R=30.0, min_size=5, buffer=0),
                           manual_points=[], polygonise=False)
    pol_b = ad._polygonise(s["X"], lab_b, BE.ALPHA)
    m = bm.evaluate(s, lab_b, pol_b, grid)
    out.append(dict(half=half, case=case, seed=seed, config="blind",
                    BF=m["BF"], BOR=m["BOR"], HD95=m["HD95"], CVR=m["CVR"],
                    k=m["k_pred"],
                    ARI=adjusted_rand_score(s["y"][keep], lab_b[keep])))

    D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
    lab_o = ob.run_od_dbscan(s["X"], p_od, s["band"], D=D)
    pol_o = ad._polygonise(s["X"], lab_o, BE.ALPHA)
    m = bm.evaluate(s, lab_o, pol_o, grid)
    out.append(dict(half=half, case=case, seed=seed, config="od",
                    BF=m["BF"], BOR=m["BOR"], HD95=m["HD95"], CVR=m["CVR"],
                    k=m["k_pred"],
                    ARI=adjusted_rand_score(s["y"][keep], lab_o[keep])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--halves", type=float, nargs="+",
                    default=[1.75, 2.0, 2.25, 2.5])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    raw = json.loads((EXP / "params_barrier_v6.json").read_text(encoding="utf-8"))
    jobs = [(c, sd, h, raw["params"][f"{c}|OD-DBSCAN"]["params"])
            for c in BS6.SCENE_NAMES for sd in range(args.seeds)
            for h in args.halves]
    print(f"{len(jobs)} scenes x 3 configurations", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(min(args.workers, 10), initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=1)):
            rows.extend(part)
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(jobs)} [{time.time() - t0:.0f}s]", flush=True)

    import csv
    out = EXP / "results_v6_band_probe.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    print(f"\n{'case':7s} {'half':>5s} {'cfg':>6s} {'BF':>6s} {'BOR':>6s} "
          f"{'HD95':>6s} {'ARI':>6s} {'CVR':>6s} {'k':>4s}")
    for case in BS6.SCENE_NAMES:
        for h in args.halves:
            for cfg in ("izgc", "od", "blind"):
                sub = [r for r in rows if r["case"] == case
                       and r["half"] == h and r["config"] == cfg]
                m = {k: float(np.mean([r[k] for r in sub]))
                     for k in ("BF", "BOR", "HD95", "ARI", "CVR", "k")}
                print(f"{case:7s} {h:5.2f} {cfg:>6s} {m['BF']:6.3f} "
                      f"{100 * m['BOR']:6.1f} {m['HD95']:6.2f} {m['ARI']:6.3f} "
                      f"{100 * m['CVR']:6.2f} {m['k']:4.1f}")


if __name__ == "__main__":
    main()
