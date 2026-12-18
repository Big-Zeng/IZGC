"""Resolution of the zero lattice at the selected grid step (Table 10 helper).

v5 fixes the zero spacing, so the sweep over Delta_g also sweeps r_b = Delta_b /
Delta_g from 0.17 down to 0.04 and every case keeps working.  That is evidence
the barrier is not marginal at the operating point, but it is not a study of the
lattice: here the grid step is held at 1.85 and only the spacing moves, from
0.03 to 1.0 of a step, on the twenty test seeds the table reports.

    python _rb_sens5.py --workers 14
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes5 as BS5            # noqa: E402

EXP = "F:/科研/论文/分区论文/GeoInformatica/06_experiments"
RB = (0.03, 0.05, 0.09, 0.16, 0.27, 0.50, 1.00, 2.00, 4.00, 8.00)


def _init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()

    import pandas as pd

    raw = json.load(open(f"{EXP}/params_barrier_v5.json", encoding="utf-8"))
    dg = float(raw["roads|IZGC+barrier"]["params"]["grid_size"])
    p = dict(raw["roads|IZGC+barrier"]["params"])
    p["alpha"] = BE.ALPHA

    tasks = [(c, sd, "IZGC+barrier", p, rb) for c in BS5.SCENE_NAMES
             for rb in RB for sd in range(args.seeds)]
    print(f"{len(tasks)} runs at Delta_g = {dg}", flush=True)
    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for rec in pool.starmap(BE.run_one, tasks):
            rec["rb"] = rec["rb"]
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(f"{EXP}/results_barrier_v5_rb.csv", index=False)
    print(f"wrote results_barrier_v5_rb.csv ({len(df)} rows) in {time.time() - t0:.0f}s")

    g = df.groupby(["scene", "rb"])[["CVR", "BOR", "BF", "HD95", "ARI",
                                     "k_pred", "n_barrier"]].mean()
    lines = ["# Barrier lattice resolution at the selected grid step", "",
             f"$\\Delta_g$ = {dg}, twenty seeds per cell. r_b = Delta_b / Delta_g.", "",
             "| r_b | zeros | Roads CVR | River CVR | Lake CVR | Passage CVR | "
             "BOR (%) | BF | ARI |",
             "|---|---|---|---|---|---|---|---|---|"]
    for rb in RB:
        sub = g.loc[(slice(None), rb), :]
        cvr = " | ".join(f"{100 * sub.loc[(c, rb), 'CVR']:.1f}" for c in BS5.SCENE_NAMES)
        lines.append(f"| {rb:.2f} | {sub['n_barrier'].mean():,.0f} | {cvr} | "
                     f"{100 * sub['BOR'].mean():.1f} | {sub['BF'].mean():.3f} | "
                     f"{sub['ARI'].mean():.3f} |")
    txt = "\n".join(lines) + "\n"
    open(f"{EXP}/summary_barrier_v5_rb.md", "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
