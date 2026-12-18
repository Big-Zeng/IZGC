"""Merge the two alpha sweeps into one comparison table.

Three questions, in order:

1. With the boundary rule held fixed (alpha = 0.05, the value OD-DBSCAN uses),
   do the labels of IZGC beat those of OD-DBSCAN?
2. With each method allowed its own best alpha, does the answer change?
3. Where does the contour version sit between them?

    python _summary_alpha5.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_scenes5 as BS5            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
ALPHA_FIX = 0.05
COLS = ("BOR", "UCA", "ARI", "BF", "BPrec", "BRec", "HD95")
SCENES = list(BS5.SCENE_NAMES)


def load():
    import pandas as pd

    iz = pd.read_csv(EXP / "results_alpha5_all.csv")
    od = pd.read_csv(EXP / "results_alpha5_od_all.csv")
    v5 = pd.read_csv(EXP / "results_barrier_v5_main.csv")
    return iz, od, v5


def line(pd, df, case, name):
    d = df[df.scene == case]
    return (f"| {BS5.FAMILY_LABEL[case]} | {name} | "
            f"{100 * d.BOR.mean():.1f} | {d.UCA.mean():.1f} | "
            f"{d.ARI.mean():.3f} | {d.BF.mean():.3f} | "
            f"{d.BPrec.mean():.3f} | {d.BRec.mean():.3f} | "
            f"{d.HD95.mean():.2f} |")


def best_alpha(df, case):
    g = df[df.scene == case].groupby("alpha")["BF"].mean()
    top = g.max()
    tied = g[np.isclose(g, top, atol=1e-9)].index.to_numpy()
    return float(min(tied, key=lambda x: abs(np.log(x / ALPHA_FIX)))), float(top)


def main():
    import pandas as pd

    iz, od, v5 = load()
    out = ["# Alpha-shape boundary, both methods (representation control)", "",
           "IZGC and OD-DBSCAN share the clustering settings of the main table "
           "(IZGC: Delta_g = 1.85 with zeros at 0.17 units; OD-DBSCAN: the eps "
           "and min_samples selected in `params_barrier_v5.json`).  Only the "
           "labels-to-region rule is changed, from contour to alpha shape, and "
           "alpha is swept for both.  20 seeds per cell.", ""]

    # ---------------- table 1: fixed alpha ----------------
    out += ["## 1. Same boundary rule (alpha = 0.05)", "",
            "| case | method | BOR (%) | UCA (%) | ARI | BF | BPrec | BRec | HD95 |",
            "|---|---|---|---|---|---|---|---|---|"]
    wins = {c: 0 for c in SCENES}
    for case in SCENES:
        a = iz[(iz.scene == case) & np.isclose(iz.alpha, ALPHA_FIX)]
        b = od[(od.scene == case) & np.isclose(od.alpha, ALPHA_FIX)]
        out.append(line(pd, a, case, "IZGC-alpha"))
        out.append(line(pd, b, case, "OD-DBSCAN"))
        v = v5[(v5.scene == case) & (v5.method == "IZGC+barrier")]
        out.append(line(pd, v, case, "IZGC+barrier"))
        m = a.merge(b, on="seed", suffixes=("_i", "_o"))
        wins[case] = int((m.BF_i > m.BF_o).sum())
        out.append("")

    out += ["Per-seed wins on BF (of 20): "
            + ", ".join(f"{BS5.FAMILY_LABEL[c]} {wins[c]}" for c in SCENES) + ".", ""]

    # ---------------- table 2: each method at its own best alpha ----------
    out += ["## 2. Each method at its own best alpha (by mean BF)", "",
            "| case | method | 1/alpha | BOR (%) | BF | HD95 |",
            "|---|---|---|---|---|---|"]
    for case in SCENES:
        for df, name in ((iz, "IZGC-alpha"), (od, "OD-DBSCAN")):
            al, val = best_alpha(df, case)
            d = df[(df.scene == case) & np.isclose(df.alpha, al)]
            out.append(f"| {BS5.FAMILY_LABEL[case]} | {name} | {1 / al:.0f} | "
                       f"{100 * d.BOR.mean():.1f} | {d.BF.mean():.3f} | "
                       f"{d.HD95.mean():.2f} |")
        out.append("")

    # ---------------- table 3: the sweep itself ----------------
    out += ["## 3. Mean BF against the alpha radius (20 seeds, four cases)", "",
            "| 1/alpha | IZGC-alpha | OD-DBSCAN |", "|---|---|---|"]
    radii = sorted(iz.radius.unique())
    for r in radii:
        a = iz[iz.radius == r].BF.mean()
        b = od[od.radius == r].BF.mean()
        out.append(f"| {r:g} | {a:.3f} | {b:.3f} |")

    md = EXP / "summary_alpha5.md"
    md.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {md}")
    print("\n".join(out[:40]))


if __name__ == "__main__":
    main()
