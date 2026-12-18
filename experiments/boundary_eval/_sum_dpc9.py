"""Merge the DPC-FWSN row into the four-row barrier table and check the claims.

Reads the three rows of `results_v9_uniform.csv` and the new row in
`results_dpc9_main.csv`, prints the per-case means the manuscript table quotes,
and runs the paired comparisons the text makes claims about:

  * DPC-FWSN against OD-DBSCAN -- the same rule, two label sources; identical
    values tell whether the six families still collapse onto one another;
  * DPC-FWSN against the contour -- whether the strongest density baseline is
    in front of the isolines on the straight-shore cases and behind on the
    passage, as the four-row table must now report.

    python _sum_dpc9.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = r"F:/科研/论文/分区论文/GeoInformatica/06_experiments"
CASES = ("roads", "river", "lake", "passage")
METRICS = ("BF", "HD95", "BOR", "ARI")


def main():
    # the two contour rows come from the uniform-step run (both at 1.80); the
    # OD-* rows have no grid step, so they are taken from the own-optimum run
    a = pd.read_csv(os.path.join(EXP, "results_v9_uniform.csv"))
    od = pd.read_csv(os.path.join(EXP, "results_v9_main.csv"))
    od = od[od.config.str.startswith(("OD-", "DBSCAN-Euclid"))]
    b = pd.read_csv(os.path.join(EXP, "results_dpc9_main.csv"))
    cols = ["scene", "seed", "config"] + list(METRICS) + ["BPrec", "BRec"]
    d = pd.concat([a[cols], od[cols], b[cols]], ignore_index=True)
    d = d[d.config.isin(("izgc", "izgc_a", "OD-DBSCAN", "OD-DPC-FWSN"))]

    order = ("izgc", "izgc_a", "OD-DBSCAN", "OD-DPC-FWSN")
    print("per-case means (20 seeds)\n")
    g = (d.groupby(["scene", "config"])[list(METRICS) + ["BPrec", "BRec"]]
         .mean().round(3))
    for c in CASES:
        print(g.loc[c].reindex(order).to_string())
        print()

    print("paired DPC-FWSN vs OD-DBSCAN (80 pairs)\n")
    for m in METRICS:
        x = d[d.config == "OD-DPC-FWSN"].pivot(index=["scene", "seed"], columns="config", values=m)
        y = d[d.config == "OD-DBSCAN"].pivot(index=["scene", "seed"], columns="config", values=m)
        diff = (x["OD-DPC-FWSN"] - y["OD-DBSCAN"]).dropna()
        print(f"  {m:5s} mean diff {diff.mean():+.4f}  identical {int((diff.abs() < 5e-4).sum())}"
              f"/{len(diff)}  dpc better {int((diff > 0).sum()) if m in ('BF','ARI') else int((diff < 0).sum())}")

    print("\npaired DPC-FWSN vs IZGC contours (80 pairs)\n")
    for m in METRICS:
        x = d[d.config == "OD-DPC-FWSN"].pivot(index=["scene", "seed"], columns="config", values=m)
        y = d[d.config == "izgc"].pivot(index=["scene", "seed"], columns="config", values=m)
        diff = (x["OD-DPC-FWSN"] - y["izgc"]).dropna()
        win = (diff > 0).sum() if m in ("BF", "ARI") else (diff < 0).sum()
        print(f"  {m:5s} mean diff {diff.mean():+.4f}  dpc better {int(win)}/{len(diff)}")

    print("\npassage detail: BOR and HD95 by configuration")
    p = d[d.scene == "passage"].groupby("config")[["BF", "HD95", "BOR", "ARI"]].mean().round(2)
    print(p.reindex(order).to_string())

    d.to_csv(os.path.join(EXP, "results_v9_four_rows.csv"), index=False)
    print("\nwrote results_v9_four_rows.csv")


if __name__ == "__main__":
    main()
