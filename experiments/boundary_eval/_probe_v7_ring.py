"""The ring case, recorded: a closed canal is a limit case, not a comparison.

A ring canal nests a positive core inside a positive ring, which is the one
configuration the contour hierarchy of the reference implementation resolves
for water only.  The probe fixes how wide the canal has to be before the level
set keeps it, and shows that no width does: at 1.6 the field fragments into
three or four regions, and from 1.8 up the canal is swallowed (BOR 38-100%).

    python _probe_v7_ring.py
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_scenes7 as BS7            # noqa: E402

WIDTHS = ((26.0, 20.0), (26.5, 18.5), (27.0, 18.0), (28.0, 18.0))
DGS = (1.6, 1.8, 2.0, 2.2)
SEEDS = (0, 1, 2)
OUT = r"F:/科研/论文/分区论文/GeoInformatica/06_experiments/results_v7_ring_probe.csv"


def _run(job):
    import adapters as ad
    import barrier_experiment as BE
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    out_, inn_, seed, dg = job
    BS7.RING_OUT, BS7.RING_IN = out_, inn_
    s = BS7.build("ring", seed)
    zeros = BS7.barrier_zero_points(s, BS7.DB_FIXED)
    lab, pol = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=float(dg), R=30.0, min_size=5,
                                buffer=0),
                           manual_points=zeros, polygonise=True)
    met = bm.evaluate(s, lab, pol, rg.Grid(step=1.0))
    return dict(width=out_ - inn_, seed=seed, dg=dg,
                ARI=adjusted_rand_score(s["y"], lab), BF=met["BF"],
                BOR=met["BOR"], k=met["k_pred"], UCA=met.get("UCA", np.nan))


def main():
    jobs = [(o, i, sd, dg) for o, i in WIDTHS for sd in SEEDS for dg in DGS]
    with mp.Pool(8) as pool:
        rows = list(pool.imap_unordered(_run, jobs, chunksize=1))
    rows.sort(key=lambda r: (r["width"], r["dg"], r["seed"]))
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")
    d = pd.DataFrame(rows)
    print(d.groupby(["width", "dg"])[["BF", "ARI", "BOR", "k"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
