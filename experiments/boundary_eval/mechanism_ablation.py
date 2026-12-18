"""Mechanism ablation on the six controlled geometric scenes (E1 and E2).

Question
--------
The full IZGC pipeline has four stages: density estimation, background
zero-point masking, continuous field reconstruction, and isoline extraction.
Which of them actually produces the boundary quality reported in Table 7?

Protocol
--------
Two extra variants are added to the full method and to the no-zero-point
ablation, and all four are run on the same six scenes and the same twenty test
seeds used in `run_boundary.py`:

    IZGC-Full      density + zero-points + field + isolines
    IZGC-Uniform   zero-points + field + isolines, density term replaced by 1
    Occ-CC         occupancy grid + 8-connected components, no field at all
    IZGC-NoZP      density + field + isolines, zero-points removed

**The grid step is held fixed.**  Every variant uses the Delta_g that the full
method selected for that scene on the validation seed, so the four rows differ
only in the mechanism under test, never in tuning.  Spending the tuning budget
again per variant would confound the ablation with parameter luck.

The shared alpha-shape polygonisation (alpha from `alpha_selected.json`) is
applied to every variant, so BF and HD95 are compared in one representation
and the native contour output of the three IZGC rows is reported as well.

Usage
-----
    python mechanism_ablation.py --seeds 20 --workers 8
    python mechanism_ablation.py --seeds 2 --scenes gap_4 --workers 2   # smoke
    python mechanism_ablation.py --time-only                            # serial timing
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

GRID_STEP = 1.0
METHODS = ("IZGC-Full", "IZGC-Uniform", "Occ-CC", "Occ-CC-fixed", "IZGC-NoZP")
SHORT = {"IZGC-Full": "Full", "IZGC-Uniform": "Unif", "Occ-CC": "OccCC",
         "Occ-CC-fixed": "OccCC*", "IZGC-NoZP": "NoZP"}


# --------------------------------------------------------------------------- #
# one (scene, seed, method) run
# --------------------------------------------------------------------------- #
def _worker(task):
    from sklearn.metrics import adjusted_rand_score

    import adapters as ad
    import metrics as mt
    import regions as rg
    import scene_gen as sg

    scene_name, seed, method, params, alpha = task
    scene = sg.build(scene_name, seed)
    grid = rg.Grid(step=GRID_STEP)
    p = dict(params)
    name = "Occ-CC" if method == "Occ-CC-fixed" else method
    if name in ad.METHODS or name == "Occ-CC":
        p["alpha"] = alpha
    rec = dict(scene=scene_name, family=scene["family"], seed=seed, method=method,
               grid_size=p.get("grid_size"), n_points=len(scene["X"]))
    try:
        t0 = time.perf_counter()
        labels, polys = ad.run(name, scene["X"], scene["k"], p,
                               scene=scene, seed=seed, polygonise=True)
        rec["cluster_s"] = time.perf_counter() - t0

        base = mt.evaluate(scene, polys, labels, grid)
        rec.update(ARI=float(adjusted_rand_score(scene["y"], labels)),
                   BF_native=base["BF"], IoU_native=base["IoU_pen"],
                   HD95_native=base["HD95pct"], k_pred=base["k_pred"],
                   noise_frac=base["noise_frac"])

        alt = ad._polygonise(scene["X"], labels, alpha)
        uni = mt.evaluate(scene, alt, labels, grid)
        rec.update(BF=uni["BF"], BPrec=uni["BPrec"], BRec=uni["BRec"],
                   IoU_pen=uni["IoU_pen"], HD95=uni["HD95pct"])
    except Exception as exc:
        rec.update(cluster_s=np.nan, ARI=0.0, BF_native=0.0, IoU_native=0.0,
                   HD95_native=100.0, k_pred=0, noise_frac=1.0,
                   BF=0.0, BPrec=0.0, BRec=0.0, IoU_pen=0.0, HD95=100.0,
                   error=str(exc)[:160])
    return rec


def _summarise(df, out_md):
    import pandas as pd

    rows = []
    for m, g in df.groupby("method", sort=False):
        rows.append(dict(
            method=m, n=len(g),
            ARI=g["ARI"].mean(), ARI_sd=g["ARI"].std(ddof=1),
            BF=g["BF"].mean(), BF_sd=g["BF"].std(ddof=1),
            IoU=g["IoU_pen"].mean(), IoU_sd=g["IoU_pen"].std(ddof=1),
            HD95=g["HD95"].mean(), HD95_sd=g["HD95"].std(ddof=1),
            BF_native=g["BF_native"].mean(), t=g["cluster_s"].median(),
        ))
    tab = pd.DataFrame(rows)

    lines = ["# Mechanism ablation (6 scenes x 20 seeds)", "",
             "Delta_g fixed to the value selected by IZGC-Full per scene; "
             "BF / HD95 under the shared alpha-shape polygonisation.", "",
             "| variant | ARI | BF | IoU_pen | HD95 (%diag) | BF (native contours) | median time (s) |",
             "|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        lines.append(f"| {r.method} | {r.ARI:.3f}±{r.ARI_sd:.3f} | "
                     f"{r.BF:.3f}±{r.BF_sd:.3f} | {r.IoU:.3f}±{r.IoU_sd:.3f} | "
                     f"{r.HD95:.3f}±{r.HD95_sd:.3f} | {r.BF_native:.3f} | "
                     f"{r.t:.2f} |")
    txt = "\n".join(lines)

    # per-scene ARI / BF
    lines2 = ["", "## Per scene", "",
              "| scene | " + " | ".join(f"{SHORT[m]} ARI / BF" for m in METHODS) + " |",
              "|---" * (len(METHODS) + 1) + "|"]
    for sc, g in df.groupby("scene", sort=False):
        cells = []
        for m in METHODS:
            s = g[g["method"] == m]
            cells.append(f"{s['ARI'].mean():.3f} / {s['BF'].mean():.3f}"
                         if len(s) else "--")
        lines2.append(f"| {sc} | " + " | ".join(cells) + " |")
    txt = txt + "\n" + "\n".join(lines2) + "\n"
    open(out_md, "w", encoding="utf-8").write(txt)
    return tab, txt


def _paired(df, out_md):
    from scipy.stats import wilcoxon

    lines = ["", "## Paired comparisons against IZGC-Full", "",
             "Exact Wilcoxon signed-rank over the 120 scene-seed blocks; ties "
             "(identical output) are dropped by the signed-rank test and counted "
             "separately. Holm correction within each metric.", "",
             "| metric | contrast | Full better | variant better | tie | "
             "median diff (non-zero) | W | p (Holm) | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    out = []
    for metric, higher_better in (("ARI", True), ("BF", True), ("IoU_pen", True),
                                  ("HD95", False)):
        for other in ("IZGC-Uniform", "Occ-CC", "IZGC-NoZP"):
            a = df[df["method"] == "IZGC-Full"].set_index(["scene", "seed"])[metric]
            b = df[df["method"] == other].set_index(["scene", "seed"])[metric]
            idx = a.index.intersection(b.index)
            if len(idx) < 5:
                continue
            av = a.loc[idx].to_numpy(float)
            bv = b.loc[idx].to_numpy(float)
            d = av - bv
            nz = d[np.abs(d) > 1e-12]
            better_mask = (d > 1e-12) if higher_better else (d < -1e-12)
            worse_mask = (d < -1e-12) if higher_better else (d > 1e-12)
            n_better = int(better_mask.sum())
            n_worse = int(worse_mask.sum())
            n_tie = int(len(d) - n_better - n_worse)
            med = float(np.median(nz)) if len(nz) else 0.0
            if len(nz) >= 5:
                try:
                    w, p = wilcoxon(nz)
                except Exception:
                    w, p = np.nan, 1.0
            else:
                w, p = np.nan, 1.0
            out.append(dict(metric=metric, other=other, n_better=n_better,
                            n_worse=n_worse, n_tie=n_tie, med=med,
                            W=float(w) if w == w else np.nan, p=float(p),
                            higher_better=higher_better))
    for metric in sorted({r["metric"] for r in out}):
        block = [r for r in out if r["metric"] == metric]
        block.sort(key=lambda r: r["p"])
        m, prev = len(block), 0.0
        for i, r in enumerate(block):
            adj = min(1.0, (m - i) * r["p"])
            r["p_holm"] = max(adj, prev)
            prev = r["p_holm"]
    for r in out:
        if r["n_tie"] == 120:
            verdict = "identical"
        elif r["p_holm"] < 0.05:
            verdict = "Full" if r["n_better"] > r["n_worse"] else r["other"]
        else:
            verdict = "n.s."
        r["verdict"] = verdict
        wp = "—" if not np.isfinite(r["W"]) else f"{r['W']:.0f}"
        lines.append(f"| {r['metric']} | Full vs {r['other']} | {r['n_better']} | "
                     f"{r['n_worse']} | {r['n_tie']} | {r['med']:+.4f} | {wp} | "
                     f"{r['p_holm']:.3g} | {verdict} |")
    txt = "\n".join(lines) + "\n"
    open(out_md, "a", encoding="utf-8").write(txt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--params", default="_izgc0001_params.json",
                    help="IZGC parameters at 0.001 grid precision (the values "
                         "behind Table 7)")
    ap.add_argument("--occ-params", default="params_occ_cc.json",
                    help="cell size selected for the occupancy baseline (E2)")
    ap.add_argument("--alphas", default="alpha_selected.json")
    ap.add_argument("--out", default="results_mechanism.csv")
    ap.add_argument("--table", default="summary_mechanism.md")
    ap.add_argument("--time-only", action="store_true",
                    help="serial timing pass, no metrics")
    ap.add_argument("--from-csv", default=None,
                    help="re-aggregate an existing results csv, no clustering")
    args = ap.parse_args()

    import pandas as pd

    if args.from_csv:
        df = pd.read_csv(args.from_csv)
        if args.scenes:
            df = df[df["scene"].isin(args.scenes)]
        tab, txt = _summarise(df, args.table)
        tests = _paired(df, args.table)
        print(txt)
        n_sig = sum(1 for r in tests if r["verdict"] not in ("identical", "n.s."))
        print(f"wrote {args.table}  ({n_sig}/{len(tests)} contrasts decisive)")
        return

    import adapters as ad
    import scene_gen as sg

    scenes = args.scenes or list(sg.SCENE_NAMES)
    params_all = json.load(open(args.params, encoding="utf-8"))
    alphas = json.load(open(args.alphas, encoding="utf-8"))

    # the grid step of the full method, reused by every variant
    fixed = {}
    for sc in scenes:
        key = f"{sc}|IZGC-Full"
        if key not in params_all:
            raise SystemExit(f"no selected parameters for {key}")
        fixed[sc] = dict(params_all[key]["params"])

    occ = json.load(open(args.occ_params, encoding="utf-8")) if os.path.exists(args.occ_params) else {}

    def params_for(scene, method):
        if method == "Occ-CC":
            if scene in occ:
                return dict(grid_size=occ[scene]["grid_size"], min_size=5)
            return dict(grid_size=fixed[scene]["grid_size"], min_size=5)
        if method == "Occ-CC-fixed":
            return dict(grid_size=fixed[scene]["grid_size"], min_size=5)
        return dict(fixed[scene])

    seeds = list(range(args.seeds))

    if args.time_only:
        rows = []
        for sc in scenes:
            for m in METHODS:
                p = params_for(sc, m)
                p["alpha"] = alphas[sc]["alpha"]
                # warm-up
                _worker((sc, 0, m, p, alphas[sc]["alpha"]))
                ts = []
                for _ in range(3):
                    r = _worker((sc, 0, m, p, alphas[sc]["alpha"]))
                    ts.append(r["cluster_s"])
                rows.append(dict(scene=sc, method=m, median_s=float(np.median(ts)),
                                 min_s=float(np.min(ts)),
                                 n_points=r.get("n_points")))
                print(f"  {sc:13s} {m:13s} {np.median(ts):.2f}s", flush=True)
        pd.DataFrame(rows).to_csv("timing_mechanism.csv", index=False)
        print("wrote timing_mechanism.csv")
        return

    tasks = [(sc, sd, m, params_for(sc, m), alphas[sc]["alpha"])
             for sc in scenes for m in METHODS for sd in seeds]
    print(f"running {len(tasks)} jobs ({len(scenes)} scenes x {len(METHODS)} "
          f"variants x {len(seeds)} seeds)", flush=True)

    import multiprocessing as mp

    t0 = time.time()
    rows, done = [], 0
    with mp.Pool(min(args.workers, len(tasks))) as pool:
        for rec in pool.imap_unordered(_worker, tasks, chunksize=1):
            rows.append(rec)
            done += 1
            if done % max(1, len(tasks) // 8) == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)}  [{time.time() - t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows).sort_values(["scene", "method", "seed"])
    df.to_csv(args.out, index=False)
    n_err = int(df["error"].notna().sum()) if "error" in df.columns else 0
    print(f"\nwrote {args.out}  ({len(df)} rows, {n_err} failed)")

    tab, txt = _summarise(df, args.table)
    tests = _paired(df, args.table)
    print("\n" + txt)
    n_sig = sum(1 for r in tests if r["p_holm"] < 0.05)
    print(f"wrote {args.table}  ({n_sig}/{len(tests)} paired tests significant)")


if __name__ == "__main__":
    main()
