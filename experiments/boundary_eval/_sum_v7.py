"""Summary tables for the v7 comparison.

    python _sum_v7.py [--tag main]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
ORDER = ["izgc", "izgc_mmu", "izgc_a", "od", "blind"]
LABEL = {"izgc": "IZGC + zeros (contour)", "izgc_mmu": "IZGC + zeros (MMU)",
         "izgc_a": "IZGC + zeros (alpha)", "od": "OD-DBSCAN (alpha)",
         "blind": "IZGC, no zeros (blind)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    d = pd.read_csv(EXP / f"results_v7_{args.tag}.csv")
    d["config"] = pd.Categorical(d["config"], ORDER, ordered=True)

    g = (d.groupby(["scene", "config"], observed=True)
         .agg(BF=("BF", "mean"), BPrec=("BPrec", "mean"), BRec=("BRec", "mean"),
              HD95=("HD95", "mean"), BOR=("BOR", "mean"), UCA=("UCA", "mean"),
              ARI=("ARI", "mean"), CVR=("CVR", "mean"), k=("k_pred", "mean"),
              IoU=("IoU_pen", "mean"))
         .reset_index())

    print(f"### {args.tag}: means over 20 seeds, Delta_g = 1.85\n")
    head = ("| Case | Config | BFa | BPrec | BRec | HD95a | BOR % | UCA % | "
            "ARI | CVR % | k |")
    print(head)
    print("|" + "---|" * 11)
    for scene in d["scene"].unique():
        sub = g[g["scene"] == scene]
        for _, r in sub.iterrows():
            print(f"| {scene:5s} | {LABEL[r['config']]:24s} | {r.BF:.3f} | "
                  f"{r.BPrec:.3f} | {r.BRec:.3f} | {r.HD95:.2f} | "
                  f"{100 * r.BOR:5.1f} | {r.UCA:5.1f} | {r.ARI:.3f} | "
                  f"{100 * np.nan_to_num(r.CVR):5.1f} | {r.k:4.2f} |")

    print("\n### means over the four cases\n")
    h = g.groupby("config", observed=True).agg(
        BF=("BF", "mean"), HD95=("HD95", "mean"), BOR=("BOR", "mean"),
        UCA=("UCA", "mean"), ARI=("ARI", "mean"), k=("k", "mean"),
        CVR=("CVR", "mean")).reset_index()
    print("| Config | BFa | HD95a | BOR % | UCA % | ARI | k | CVR % |")
    print("|" + "---|" * 8)
    for _, r in h.iterrows():
        print(f"| {LABEL[r['config']]:24s} | {r.BF:.3f} | {r.HD95:.2f} | "
              f"{100 * r.BOR:5.1f} | {r.UCA:5.1f} | {r.ARI:.3f} | "
              f"{r.k:4.2f} | {100 * np.nan_to_num(r.CVR):5.1f} |")

    print("\n### paired differences, IZGC (contour) minus OD-DBSCAN\n")
    piv = d.pivot_table(index=["scene", "seed"], columns="config",
                        values=["BF", "HD95", "BOR", "ARI"], observed=True)
    for metric in ("BF", "HD95", "BOR", "ARI"):
        a = piv[(metric, "izgc")]
        b = piv[(metric, "od")]
        diff = (a - b).dropna()
        print(f"{metric:5s} mean {diff.mean():+8.4f} "
              f"median {diff.median():+8.4f} "
              f"wins {(diff > 0).sum():2d}/{len(diff)}  "
              f"wins_scene {', '.join(sorted(d['scene'].unique())) if False else ''}")


if __name__ == "__main__":
    main()
