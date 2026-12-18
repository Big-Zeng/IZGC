"""Tables and paired tests for the full-range comparison.

Writes `summary_v9.md` beside the results: means per configuration, the
per-scene table, and a paired comparison of every configuration against
OD-DBSCAN over the 4 x N (case, seed) pairs, with an exact Wilcoxon test.

    python _sum_v9.py --tag main
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
ORDER = ("izgc", "izgc_a", "OD-DBSCAN", "OD-OPTICS", "OD-Agglo", "OD-Spectral",
         "DBSCAN-Euclid")
LABEL = {"izgc": "IZGC (contours)", "izgc_a": "IZGC + $\\alpha$",
         "OD-DBSCAN": "OD-DBSCAN", "OD-OPTICS": "OD-OPTICS",
         "OD-Agglo": "OD-Agglo", "OD-Spectral": "OD-Spectral",
         "DBSCAN-Euclid": "DBSCAN (Euclid)"}
HIGHER = ("BF", "BPrec", "BRec", "ARI")
LOWER = ("BOR", "HD95", "CVR")


def _stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    d = pd.read_csv(EXP / f"results_v9_{args.tag}.csv")
    scenes = list(dict.fromkeys(d.scene))
    configs = [c for c in ORDER if c in set(d.config)]
    lines = []

    lines.append(f"# v9 -- full step range, seven configurations\n")
    lines.append(f"{d.seed.nunique()} seeds x {len(scenes)} scenes, "
                 f"Delta_g searched on 1.0-5.0.\n")

    g = d.groupby("config")[[
        "BF", "BPrec", "BRec", "HD95", "BOR", "UCA", "ARI", "CVR",
        "k_pred"]].mean().loc[configs]
    lines.append("## Means over every scene and seed\n")
    lines.append("| configuration | BF | BPrec | BRec | HD95 | BOR % | ARI | "
                 "CVR % | k |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in configs:
        r = g.loc[c]
        lines.append(f"| {LABEL[c]} | {r.BF:.3f} | {r.BPrec:.3f} | "
                     f"{r.BRec:.3f} | {r.HD95:.2f} | {100 * r.BOR:.1f} | "
                     f"{r.ARI:.3f} | {100 * r.CVR:.1f} | {r.k_pred:.2f} |")
    lines.append("")

    lines.append("## Per scene (means over seeds)\n")
    hdr = "| scene | configuration | BF | HD95 | BOR % | ARI | k |"
    sep = "|---|---|---|---|---|---|---|"
    lines.append(hdr)
    lines.append(sep)
    for sc in scenes:
        sub = d[d.scene == sc].groupby("config")[
            ["BF", "HD95", "BOR", "ARI", "k_pred"]].mean()
        best_bf = sub.BF.idxmax()
        for c in configs:
            if c not in sub.index:
                continue
            r = sub.loc[c]
            mark = "**" if c == best_bf else ""
            lines.append(f"| {sc} | {LABEL[c]} | {mark}{r.BF:.3f}{mark} | "
                         f"{r.HD95:.2f} | {100 * r.BOR:.1f} | {r.ARI:.3f} | "
                         f"{r.k_pred:.2f} |")
    lines.append("")

    # -- paired tests against OD-DBSCAN -------------------------------------
    p = d.pivot_table(index=["scene", "seed"], columns="config",
                      values=["BF", "BPrec", "BRec", "BOR", "HD95", "ARI"])
    lines.append("## Paired comparison against OD-DBSCAN\n")
    lines.append("Mean difference (method minus OD-DBSCAN) over "
                 f"{len(p)} (scene, seed) pairs; exact Wilcoxon, two-sided. "
                 "Counts are better / tied / worse.\n")
    lines.append("| configuration | BF | BOR | HD95 | ARI |")
    lines.append("|---|---|---|---|---|")
    for c in configs:
        if c == "OD-DBSCAN":
            continue
        cells = []
        for m in ("BF", "BOR", "HD95", "ARI"):
            diff = (p[(m, c)] - p[(m, "OD-DBSCAN")]).dropna()
            good = diff > 1e-9 if m in HIGHER else diff < -1e-9
            bad = diff < -1e-9 if m in HIGHER else diff > 1e-9
            ties = (~good) & (~bad)
            try:
                pw = wilcoxon(diff, method="exact").pvalue if len(diff) < 200 \
                    else wilcoxon(diff).pvalue
            except ValueError:
                pw = 1.0
            cells.append(f"{diff.mean():+.3f} ({good.sum()}/{ties.sum()}/"
                         f"{bad.sum()}, {_stars(pw)})")
        lines.append(f"| {LABEL[c]} | " + " | ".join(cells) + " |")
    lines.append("")

    # -- the two representations, same labels -------------------------------
    both = p.dropna(subset=[("BF", "izgc"), ("BF", "izgc_a")])
    if len(both):
        lines.append("## Representation effect (same labels, different boundary)\n")
        for m in ("BF", "BOR", "HD95"):
            diff = (both[(m, "izgc_a")] - both[(m, "izgc")])
            good = diff > 1e-9 if m in HIGHER else diff < -1e-9
            lines.append(f"- {m}: $\\alpha$ minus contours = {diff.mean():+.3f}, "
                         f"$\\alpha$ better on {good.sum()}/{len(diff)} pairs")
        lines.append("")

    out = EXP / f"summary_v9.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
