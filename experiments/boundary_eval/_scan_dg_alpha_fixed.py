"""Delta_g sweep with the boundary held at alpha = 0.05.

The representation is frozen: every run rebuilds the region from the IZGC point
labels with `adapters._polygonise(..., alpha=0.05)`, which is the same call
OD-DBSCAN gets.  Only Delta_g moves.

Two differences to `_scan_dg_alpha5.py`:

* the scene and its zero lattice are built once per (case, seed) instead of once
  per (case, seed, Delta_g), which is where most of the time went;
* every step is evaluated on all twenty test seeds, so the reported optimum is
  not chosen on five seeds and then confirmed on different ones.  The paired
  comparison against OD-DBSCAN uses `results_alpha5_od_main.csv`, which was
  produced on the same seeds with the same alpha.

    python _scan_dg_alpha_fixed.py --step 0.02 --tag coarse20
    python _scan_dg_alpha_fixed.py --lo 1.85 --hi 1.95 --step 0.001 --tag fine
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes5 as BS5            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
ALPHA = 0.05
SCENES = list(BS5.SCENE_NAMES)


def _init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0


def _task(job):
    """One scene, one seed, a list of Delta_g: build the scene once."""
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    import barrier_scenes5 as bs5

    case, seed, dgs = job
    s = bs5.build(case, seed)
    zeros = bs5.barrier_zero_points(s, bs5.DB_FIXED)
    grid = rg.Grid(step=BE.GRID_STEP)

    out = []
    for dg in dgs:
        p = dict(grid_size=float(dg), R=30.0, min_size=5, buffer=0)
        labels, _ = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                                polygonise=False)
        polys = ad._polygonise(s["X"], labels, ALPHA)
        met = bm.evaluate(s, labels, polys, grid)
        out.append(dict(
            scene=case, seed=int(seed), dg=float(dg), alpha=ALPHA,
            BF=met["BF"], BPrec=met["BPrec"], BRec=met["BRec"],
            HD95=met["HD95"], BOR=met["BOR"], UCA=met["UCA"],
            ARI=met["ARI"], CVR=met["CVR"],
            k_pred=met["k_pred"], n_polys=len(polys)))
    return out


def _od_reference():
    """Per-seed OD-DBSCAN rows at alpha = 0.05, same seeds, same metric."""
    path = EXP / "results_alpha5_od_main.csv"
    if not path.exists():
        return {}
    ref = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ref[(row["scene"], int(row["seed"]))] = float(row["BF"])
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--lo", type=float, default=1.0)
    ap.add_argument("--hi", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--case", default=None)
    ap.add_argument("--tag", default="coarse20")
    ap.add_argument("--chunk", type=int, default=40)
    args = ap.parse_args()

    grid = np.round(np.arange(args.lo, args.hi + 1e-9, args.step), 4)
    seeds = list(range(args.seeds))
    cases = [args.case] if args.case else SCENES

    jobs = [(c, sd, [float(g) for g in grid[i:i + args.chunk]])
            for c in cases for sd in seeds
            for i in range(0, len(grid), args.chunk)]
    print(f"{len(cases)} cases x {len(grid)} steps x {len(seeds)} seeds "
          f"= {len(cases) * len(grid) * len(seeds)} runs in {len(jobs)} jobs",
          flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, part in enumerate(pool.imap_unordered(_task, jobs, chunksize=1)):
            rows.extend(part)
            if (i + 1) % 40 == 0:
                print(f"  {i + 1}/{len(jobs)} jobs "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)

    fields = ["scene", "seed", "dg", "alpha", "BF", "BPrec", "BRec", "HD95",
              "BOR", "UCA", "ARI", "CVR", "k_pred", "n_polys"]
    out = EXP / f"results_scan_dgafix_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(sorted(rows, key=lambda r: (r["scene"], r["dg"], r["seed"])))
    print(f"wrote {out} ({len(rows)} rows)")

    # ---------------- per-case optimum and paired test vs OD ----------------
    od = _od_reference()
    from scipy.stats import wilcoxon

    lines = [f"# Delta_g sweep at alpha = {ALPHA} ({args.tag})", "",
             f"Range {args.lo}-{args.hi}, step {args.step}, "
             f"{len(seeds)} seeds, boundary rebuilt with the same "
             f"`_polygonise(alpha=0.05)` call OD-DBSCAN uses.", "",
             "| case | best dg | BF | BPrec | BRec | BOR (%) | HD95 | ARI | "
             "OD BF | diff | wins/20 | p (exact Wilcoxon) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    print(f"\n{'case':8s} {'best dg':>8s} {'BF':>7s} {'OD':>7s} {'diff':>7s} "
          f"{'wins':>6s} {'p':>7s}")
    for case in cases:
        rs = [r for r in rows if r["scene"] == case]
        if not rs:
            continue
        by = {}
        for r in rs:
            by.setdefault(r["dg"], []).append(r)
        means = {k: float(np.mean([x["BF"] for x in v])) for k, v in by.items()}
        # ties are common on the plateau: break them towards the finer grid
        dg = min(means, key=lambda k: (-means[k], k))
        sel = by[dg]
        bf = np.array([x["BF"] for x in sel])
        odv = np.array([od.get((case, x["seed"]), np.nan) for x in sel])
        ok = ~np.isnan(odv)
        wins = int(np.sum(bf[ok] > odv[ok]))
        try:
            pval = float(wilcoxon(bf[ok], odv[ok]).pvalue) if ok.sum() >= 6 else np.nan
        except Exception:
            pval = np.nan
        m = lambda k: float(np.mean([x[k] for x in sel]))
        diff = float(np.mean(bf[ok] - odv[ok]))
        summary[case] = dict(dg=dg, BF=float(m("BF")), OD=float(np.mean(odv[ok])),
                             diff=diff, wins=wins, n=int(ok.sum()), p=pval,
                             BOR=float(m("BOR")), HD95=float(m("HD95")))
        lines.append(
            f"| {BS5.FAMILY_LABEL[case]} | {dg:.3f} | {m('BF'):.3f} | "
            f"{m('BPrec'):.3f} | {m('BRec'):.3f} | {100 * m('BOR'):.1f} | "
            f"{m('HD95'):.2f} | {m('ARI'):.3f} | {np.mean(odv[ok]):.3f} | "
            f"{diff:+.3f} | {wins}/{int(ok.sum())} | {pval:.3f} |")
        print(f"{case:8s} {dg:8.3f} {m('BF'):7.3f} {np.mean(odv[ok]):7.3f} "
              f"{diff:+7.3f} {wins:3d}/{int(ok.sum()):<2d} {pval:7.3f}")

    if len(summary) == len(SCENES):
        mi = float(np.mean([v["BF"] for v in summary.values()]))
        mo = float(np.mean([v["OD"] for v in summary.values()]))
        lines += ["", f"Mean BF over the four per-case optima: IZGC-alpha "
                      f"{mi:.3f} vs OD-DBSCAN {mo:.3f} ({mi - mo:+.3f}). "
                      f"Cases won: {sum(v['diff'] > 0 for v in summary.values())}/4."]
    (EXP / f"summary_scan_dgafix_{args.tag}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    (EXP / f"params_scan_dgafix_{args.tag}.json").write_text(
        json.dumps(dict(alpha=ALPHA, lo=args.lo, hi=args.hi, step=args.step,
                        seeds=seeds, per_case=summary), indent=1),
        encoding="utf-8")
    return rows


if __name__ == "__main__":
    main()
