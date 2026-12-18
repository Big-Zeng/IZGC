"""Merge the coarse and fine Delta_g sweeps at alpha = 0.05 and report.

The two stages overlap in range, so the per-case optimum is taken over the union
of both grids.  Selection is on the mean boundary F1 over the twenty seeds, and
the paired comparison against OD-DBSCAN uses the same twenty seeds -- the OD
rows come from `results_alpha5_od_main.csv`, produced with the same alpha and
the same `_polygonise` call, so "identical output" is a meaningful outcome and
is counted separately (seeds where the two boundary F1 values agree to 1e-12).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
CASES = ["roads", "river", "lake", "bridge"]
ARI_GATE = 0.95
LABEL = {"roads": "Roads", "river": "River", "lake": "Lake", "bridge": "Passage"}


def load(case):
    parts = [pd.read_csv(EXP / "results_scan_dgafix_coarse20.csv")]
    f = EXP / f"results_scan_dgafix_fine_{case}.csv"
    if f.exists():
        parts.append(pd.read_csv(f))
    d = pd.concat(parts, ignore_index=True)
    return d[d.scene == case].drop_duplicates(["seed", "dg"])


def main():
    od = pd.read_csv(EXP / "results_alpha5_od_main.csv")
    od = od.set_index(["scene", "seed"])["BF"]

    rows, detail = [], []
    for case in CASES:
        d = load(case)
        g = d.groupby("dg").agg(BF=("BF", "mean"), BF_std=("BF", "std"),
                                ARI=("ARI", "mean"), count=("BF", "count"))
        g = g[g["count"] == 20]
        # a boundary can look better while the labels collapse (Passage reaches
        # BF 0.709 at ARI 0.40 by merging everything into one region), so the
        # optimum is taken only where the labels are still sane
        ok = g[g["ARI"] >= ARI_GATE]
        best = min(ok.index, key=lambda k: (-ok.loc[k, "BF"], k))
        sub = d[np.isclose(d.dg, best)].set_index("seed")
        ref = od.loc[case]
        diff = (sub["BF"] - ref).reindex(range(20))
        ties = int(np.sum(np.abs(diff) < 1e-12))
        wins = int(np.sum(diff > 1e-12))
        losses = int(np.sum(diff < -1e-12))
        nz = diff[np.abs(diff) >= 1e-12]
        try:
            p_w = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else np.nan
        except Exception:
            p_w = np.nan
        p_s = float(binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else np.nan
        raw = min(g.index, key=lambda k: (-g.loc[k, "BF"], k))
        span = g.loc[g["BF"] >= g["BF"].max() - 0.005]
        rows.append(dict(
            case=LABEL[case], dg=best, BF=g.loc[best, "BF"], sd=g.loc[best, "BF_std"],
            raw_dg=raw, raw_BF=g.loc[raw, "BF"], raw_ARI=g.loc[raw, "ARI"],
            plateau=f"{span.index.min():.2f}-{span.index.max():.2f}",
            plateau_n=len(span),
            OD=ref.mean(), OD_sd=ref.std(), diff=diff.mean(), median=diff.median(),
            wins=wins, ties=ties, losses=losses, p_w=p_w, p_s=p_s,
            BOR=100 * sub["BOR"].mean(), OD_BOR=100 * pd.read_csv(
                EXP / "results_alpha5_od_main.csv").query("scene == @case")["BOR"].mean(),
            HD95=sub["HD95"].mean(), ARI=sub["ARI"].mean()))
        detail.append(g)

    lines = ["# Delta_g scan with the boundary fixed at alpha = 0.05", "",
             "The representation is frozen: both methods rebuild every region with "
             "the same `adapters._polygonise(alpha=0.05)`, the call OD-DBSCAN uses. "
             "Only the point labels differ. The scan is 1.0-4.0 at 0.02 over twenty "
             "seeds, refined at 0.001 around each plateau.", "",
             "| case | best dg | BF | OD BF | paired diff | median | W / T / L | "
             "exact Wilcoxon p | sign test p | BOR% (IZGC / OD) | HD95 | ARI | "
             "plateau (BF within 0.005) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['dg']:.3f} | {r['BF']:.3f} | {r['OD']:.3f} | "
            f"{r['diff']:+.4f} | {r['median']:+.4f} | {r['wins']}/{r['ties']}/"
            f"{r['losses']} | {r['p_w']:.3f} | {r['p_s']:.3f} | "
            f"{r['BOR']:.1f} / {r['OD_BOR']:.1f} | {r['HD95']:.2f} | {r['ARI']:.3f} | "
            f"{r['plateau']} |")

    mi = float(np.mean([r["BF"] for r in rows]))
    mo = float(np.mean([r["OD"] for r in rows]))
    total_ties = sum(r["ties"] for r in rows)
    lines += ["", "Ungated maxima (BF alone, no label-quality check): "
              + "; ".join(f"{r['case']} {r['raw_BF']:.3f} at $\\Delta_g$ = "
                          f"{r['raw_dg']:.3f} (ARI {r['raw_ARI']:.2f})"
                          for r in rows) + ".", ""]
    lines += [f"Selection is restricted to $\\Delta_g$ where ARI $\\geq$ {ARI_GATE}, "
              "because a collapsed labelling can raise boundary F1 while destroying "
              "the partition: Passage reaches BF 0.709 at ARI 0.40 by merging both "
              "banks into one region.", ""]
    lines += [f"Mean BF over the four per-case optima: IZGC-alpha {mi:.4f} vs "
                  f"OD-DBSCAN {mo:.4f} ({mi - mo:+.4f}). "
                  f"Identical boundary F1 on {total_ties}/80 case-seed cells."]
    (EXP / "summary_scan_dgafix.md").write_text("\n".join(lines) + "\n",
                                                encoding="utf-8")
    print("\n".join(lines))
    pd.concat([g.assign(case=c) for c, g in zip([LABEL[x] for x in CASES], detail)]) \
        .to_csv(EXP / "summary_scan_dgafix_curves.csv")


if __name__ == "__main__":
    main()
