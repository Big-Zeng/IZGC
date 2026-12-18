"""All metrics at the selected Delta_g, alpha = 0.05, paired against OD-DBSCAN.

The scan writes BOR, UCA, BF, HD95, BPrec and BRec per run; this reads them back
at the Delta_g chosen under the ARI >= 0.95 gate and puts the two methods side by
side on the same twenty seeds.  For every metric it also counts the cells where
the two values agree to 1e-12: with the same boundary rule and the same labels
that is the expected outcome, and it is the most direct evidence of what the
alpha envelope does to the comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
CASES = ["roads", "river", "lake", "bridge"]
LABEL = {"roads": "Roads", "river": "River", "lake": "Lake", "bridge": "Passage"}
ARI_GATE = 0.95
METRICS = [("BOR", "BOR (%)", 100.0, "low"), ("UCA", "UCA (%)", 1.0, "low"),
           ("BF", "BF", 1.0, "high"), ("BPrec", "precision", 1.0, "high"),
           ("BRec", "recall", 1.0, "high"), ("HD95", "HD95 (% diag)", 1.0, "low")]
BEST = Path(EXP / "summary_scan_dgafix.md")


def load(case):
    parts = [pd.read_csv(EXP / "results_scan_dgafix_coarse20.csv")]
    f = EXP / f"results_scan_dgafix_fine_{case}.csv"
    if f.exists():
        parts.append(pd.read_csv(f))
    d = pd.concat(parts, ignore_index=True)
    return d[d.scene == case].drop_duplicates(["seed", "dg"])


def main():
    od = pd.read_csv(EXP / "results_alpha5_od_main.csv").set_index(["scene", "seed"])
    picked = {}
    for case in CASES:
        d = load(case)
        g = d.groupby("dg").agg(BF=("BF", "mean"), ARI=("ARI", "mean"))
        ok = g[g.ARI >= ARI_GATE]
        picked[case] = min(ok.index, key=lambda k: (-ok.loc[k, "BF"], k))

    lines = ["# Boundary metrics at the selected step, alpha = 0.05", "",
             "Both methods use `adapters._polygonise(alpha=0.05)`; only the labels "
             "differ. Delta_g is the per-case optimum of boundary F1 under "
             "ARI >= 0.95 (the gate is needed: Passage reaches BF 0.709 at "
             "ARI 0.40 by merging both banks). Twenty seeds, paired.", ""]
    flat = []
    for case in CASES:
        d = load(case)
        sub = d[np.isclose(d.dg, picked[case])].set_index("seed").sort_index()
        ref = od.loc[case].sort_index()
        lines.append(f"## {LABEL[case]} (Delta_g = {picked[case]:.3f})")
        lines.append("")
        lines.append("| metric | IZGC-alpha | OD-DBSCAN | paired diff | "
                     "win / tie / lose | exact Wilcoxon p |")
        lines.append("|---|---|---|---|---|---|")
        for key, name, scale, sense in METRICS:
            a = sub[key].reindex(range(20)) * scale
            b = ref[key].reindex(range(20)) * scale
            diff = a - b
            ties = int(np.sum(np.abs(diff) < 1e-12))
            if sense == "high":
                w = int(np.sum(diff > 1e-12)); l = int(np.sum(diff < -1e-12))
            else:
                w = int(np.sum(diff < -1e-12)); l = int(np.sum(diff > 1e-12))
            nz = diff[np.abs(diff) >= 1e-12]
            try:
                p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else np.nan
            except Exception:
                p = np.nan
            lines.append(f"| {name} | {a.mean():.3f} | {b.mean():.3f} | "
                         f"{diff.mean():+.3f} | {w}/{ties}/{l} | {p:.3f} |")
            flat.append(dict(case=LABEL[case], dg=picked[case], metric=name,
                             izgc=a.mean(), od=b.mean(), diff=diff.mean(),
                             win=w, tie=ties, lose=l, p=p, sense=sense))
        lines.append("")
        # the contour version, for reference: same labels, different boundary
        lines.append(f"BOR of the contour boundary on this class (v5 table): see "
                     f"`RESULTS_barrier_v5.md`; the alpha envelope has no access "
                     f"to the zeros, so the water is not cut out at all.")
        lines.append("")

    df = pd.DataFrame(flat)
    lines += ["## Summary across the four classes", "",
              "| metric | IZGC-alpha | OD-DBSCAN | identical cells |",
              "|---|---|---|---|"]
    for name in df.metric.unique():
        s = df[df.metric == name]
        lines.append(f"| {name} | {s.izgc.mean():.3f} | {s.od.mean():.3f} | "
                     f"{int(s.tie.sum())}/80 |")
    (EXP / "summary_scan_dgafix_metrics.md").write_text("\n".join(lines) + "\n",
                                                       encoding="utf-8")
    df.to_csv(EXP / "summary_scan_dgafix_metrics.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
