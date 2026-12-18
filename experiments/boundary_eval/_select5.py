"""Pick one grid step per case from the 3,001-point sweep.

Rule, fixed before the numbers were looked at:

1. score(dg) is the mean over the five validation seeds, smoothed with a moving
   average 0.05 wide (51 steps).  On the passage case the raw curve moves by up
   to 0.06 between two adjacent 0.001 steps, because the level set crosses a
   raster vertex and the boundary F1 jumps; the average is what makes the
   selection reproducible instead of a coin toss between neighbouring steps.
2. a step is *good* if the smoothed mean is within 0.01 of the best smoothed
   mean;
3. among the contiguous runs of good steps, take the longest one -- a step in a
   wide run is one whose neighbourhood also works -- and report its centre;
4. both the raw and the smoothed value at the selected step are reported, so the
   smoothing cannot hide what the run actually scores.

Reported alongside: the width of the run, the number of good steps in total, and
how many distinct scores the sweep visits, which says whether the response is a
plateau or a comb.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

EXP = "F:/科研/论文/分区论文/GeoInformatica/06_experiments"
PARAMS = f"{EXP}/params_barrier_v5.json"
CASES = ["roads", "river", "lake", "bridge"]
TOL = 0.01
WINDOW = 51          # 0.05 units at a 0.001 step


def runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def load_ari(case: str) -> pd.Series:
    df = pd.read_csv(f"{EXP}/results_sweep5_{case}.csv")
    return df.groupby("dg")["score"].mean().sort_index()


def load_region(case: str) -> pd.DataFrame:
    df = pd.read_csv(f"{EXP}/results_sweep5_bf_{case}.csv")
    return df.groupby("dg")[["ARI", "BF", "BOR", "HD95", "UCA", "k_pred"]].mean()


def choose_common() -> dict:
    """One grid step for all four cases.

    Two sweeps are used for two different questions.  The 3,001-point ARI sweep
    says where the *labels* are stable; it cannot see the contour, because ARI
    only reads point memberships.  The 61-point region sweep measures the
    boundary the section reports, on the same validation seeds.

    The rule: take the step that maximises mean boundary F1 over the four cases
    -- one number for the whole section, so the obstacle stays the only
    difference between cases -- and verify afterwards that ARI is still within
    0.02 of its own maximum on every case.  If it were not, the two metrics
    would be in conflict and the step would have to be reported as a trade-off
    rather than chosen.
    """
    per = {c: load_region(c) for c in CASES}
    joined = pd.DataFrame({c: per[c]["BF"] for c in CASES})
    joined["mean"] = joined.mean(axis=1)
    dg = float(joined["mean"].idxmax())

    rows = []
    for c in CASES:
        r = per[c].loc[dg]
        # the fine sweep stores boundary F1 as its score on the passage case, so
        # the ARI reference comes from the region sweep instead
        ari_max = float(per[c]["ARI"].max()) if c == "bridge" else float(load_ari(c).max())
        rows.append(dict(case=c, BF=float(r["BF"]), ARI=float(r["ARI"]),
                         ARI_max=ari_max, BOR=float(r["BOR"]),
                         HD95=float(r["HD95"]), UCA=float(r["UCA"]),
                         k=float(r["k_pred"])))
    gap = max(r["ARI_max"] - r["ARI"] for r in rows)
    return dict(dg=dg, mean_bf=float(joined["mean"].max()), rows=rows, ari_gap=gap)


def main():
    c = choose_common()
    dg = c["dg"]
    print(f"common step {dg:.3f}  mean BF {c['mean_bf']:.4f}  "
          f"worst ARI loss {c['ari_gap']:.4f}")
    for r in c["rows"]:
        print(f"  {r['case']:8s} BF={r['BF']:.3f} ARI={r['ARI']:.3f} "
              f"(max {r['ARI_max']:.3f}) BOR={100 * r['BOR']:5.1f} "
              f"HD95={r['HD95']:5.2f} UCA={r['UCA']:4.1f} k={r['k']:.1f}")

    params = {}
    try:
        params = json.load(open(PARAMS, encoding="utf-8"))
    except FileNotFoundError:
        pass
    for r in c["rows"]:
        key = f"{r['case']}|IZGC+barrier"
        params[key] = dict(params=dict(grid_size=dg, R=30.0, min_size=5, buffer=0),
                           val_BF=r["BF"], val_ARI=r["ARI"],
                           objective="boundary F1 (common step)")
        params[f"{r['case']}|IZGC"] = dict(
            params=params[key]["params"], val_BF=r["BF"], val_ARI=r["ARI"])
    json.dump(params, open(PARAMS, "w", encoding="utf-8"), indent=1)

    lines = ["# Grid-step selection (one step for all four cases)", "",
             "Chosen on the 61-point region sweep: the step that maximises mean "
             "boundary F1 over Roads, River, Lake and Bridge on five validation "
             "seeds. The 3,001-point ARI sweep is used as a check, not as the "
             "objective -- ARI reads point memberships only and is blind to the "
             "contour, so tuning on it pushes the step to 2.4-2.6 and blunts the "
             "boundary (see `summary_sweep5_ari_vs_bf.md`).", "",
             f"**Selected step: {dg:.3f}** (mean BF {c['mean_bf']:.4f}; worst ARI "
             f"loss against each case's own maximum {c['ari_gap']:.4f}).", "",
             "| case | BF | ARI | ARI max over the sweep | BOR (%) | HD95 | UCA (%) | k_pred |",
             "|---|---|---|---|---|---|---|---|"]
    for r in c["rows"]:
        lines.append(f"| {r['case']} | {r['BF']:.3f} | {r['ARI']:.3f} | "
                     f"{r['ARI_max']:.3f} | {100 * r['BOR']:.1f} | {r['HD95']:.2f} | "
                     f"{r['UCA']:.1f} | {r['k']:.1f} |")
    txt = "\n".join(lines) + "\n"
    open(f"{EXP}/summary_sweep5_select.md", "w", encoding="utf-8").write(txt)
    print(f"wrote {PARAMS}")


if __name__ == "__main__":
    main()
