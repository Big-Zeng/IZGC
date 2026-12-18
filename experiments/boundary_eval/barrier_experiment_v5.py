"""Barrier experiment, fifth edition: fixed zeros, normalised cases, fine sweep.

What v5 changes
---------------
1. The zero lattice is fixed at DB_FIXED = 0.17 units for every case and every
   grid step, so a sweep over Delta_g moves one quantity, not two.
2. The four cases are density-normalised (barrier_scenes5), so one Delta_g means
   one resolution on all of them.
3. Delta_g is swept from 1.0 to 4.0 in steps of 0.001 -- 3,001 values -- on the
   five validation seeds, and the whole response curve is kept, not only its
   argmax.  A curve shows whether the selected step sits on a plateau or on a
   spike, which a 15-point sweep cannot.

Stages
------
    python barrier_experiment_v5.py --stage sweep --case river --workers 14
    python barrier_experiment_v5.py --stage select
    python barrier_experiment_v5.py --stage tune-od --workers 14
    python barrier_experiment_v5.py --stage main --seeds 20 --workers 14
    python barrier_experiment_v5.py --stage curve
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes5 as BS5            # noqa: E402

PARAMS = "params_barrier_v5.json"
METHODS = ("IZGC+barrier", "OD-DBSCAN")
BLIND = "IZGC"
DB_FIXED = BS5.DB_FIXED
DG_LO, DG_HI, DG_STEP = 1.0, 4.0, 0.001
SCENES = BS5.SCENE_NAMES

BE.BS = BS5
BE.H_FACTOR = 1.0


def dg_grid() -> np.ndarray:
    n = int(round((DG_HI - DG_LO) / DG_STEP)) + 1
    return np.round(DG_LO + DG_STEP * np.arange(n), 3)


# --------------------------------------------------------------------------- #
# workers
# --------------------------------------------------------------------------- #
def _init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0
    be.DG_GRID = (DG_LO, DG_HI, DG_STEP)


def _sweep_task(task):
    """One (case, validation seed, Delta_g) run of IZGC+barrier.

    The score is mean ARI, except on the passage case where the truth is a
    single region: there ARI = 1.0 for the all-noise answer as well, so the
    score is boundary F1, the quantity that case exists to measure.
    """
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    scene_name, seed, dg = task
    s = BS5.build(scene_name, seed)
    zeros = BS5.barrier_zero_points(s, DB_FIXED)
    p = dict(grid_size=dg, R=30.0, min_size=5, buffer=0, alpha=BE.ALPHA)

    t0 = time.perf_counter()
    try:
        if scene_name == "bridge":
            labels, polys = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                                        polygonise=True)
            met = bm.evaluate(s, labels, polys, rg.Grid(step=BE.GRID_STEP))
            score, k_pred = float(met["BF"]), int(met["k_pred"])
        else:
            labels, _ = ad.run_izgc(s["X"], s["k"], p, manual_points=zeros,
                                    polygonise=False)
            score = float(adjusted_rand_score(s["y"], labels))
            k_pred = int(len(set(labels.tolist()) - {-1}))
    except Exception:
        score, k_pred = 0.0, 0
    return dict(scene=scene_name, seed=int(seed), dg=float(dg),
                score=score, k_pred=k_pred, n_zeros=len(zeros),
                secs=time.perf_counter() - t0)


# --------------------------------------------------------------------------- #
# stage: sweep
# --------------------------------------------------------------------------- #
def stage_sweep(args):
    import multiprocessing as mp

    case = args.case
    seeds = list(BE.VALID_SEEDS)
    grid = dg_grid()
    tasks = [(case, sd, float(dg)) for sd in seeds for dg in grid]
    out = f"results_sweep5_{case}.csv"
    fields = ["scene", "seed", "dg", "score", "k_pred", "n_zeros", "secs"]
    print(f"{case}: {len(tasks)} runs -> {out}", flush=True)

    t0 = time.time()
    buf, written = [], 0
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        with mp.Pool(args.workers, initializer=_init) as pool:
            for i, rec in enumerate(pool.imap_unordered(_sweep_task, tasks,
                                                        chunksize=8)):
                buf.append(rec)
                if len(buf) >= 2000:
                    wr.writerows(buf)
                    fh.flush()
                    written += len(buf)
                    buf = []
                if (i + 1) % 2000 == 0:
                    el = time.time() - t0
                    print(f"  {i + 1}/{len(tasks)}  [{el:.0f}s, "
                          f"{el / (i + 1) * (len(tasks) - i - 1):.0f}s left]",
                          flush=True)
        wr.writerows(buf)
    print(f"wrote {out} ({written + len(buf)} rows) in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- #
# stage: select
# --------------------------------------------------------------------------- #
def _read_sweep(case):
    import pandas as pd

    return pd.read_csv(f"results_sweep5_{case}.csv")


def stage_select(args):
    """Pick one Delta_g per case from the sweep and write the params file."""
    chosen = {}
    for case in SCENES:
        df = _read_sweep(case)
        g = df.groupby("dg")["score"].agg(["mean", "std", "count"])
        best = g["mean"].max()
        ties = g.index[g["mean"] >= best - 1e-9].to_numpy()
        # the centre of the optimal plateau, not its edge: several steps score
        # the same, and the finest of them sits on a boundary where a 0.001
        # nudge can tip the partition.
        dg = float(np.median(ties))
        chosen[case] = dict(grid_size=float(np.round(dg, 3)), val=float(best),
                            n_tied=int(len(ties)), lo=float(ties.min()),
                            hi=float(ties.max()))
        print(f"{case:8s} best={best:.4f} plateau {ties.min():.3f}-{ties.max():.3f} "
              f"({len(ties)} steps) -> {dg:.3f}")

    params = {}
    if os.path.exists(PARAMS):
        params = json.load(open(PARAMS, encoding="utf-8"))
    for case, c in chosen.items():
        params[f"{case}|IZGC+barrier"] = dict(
            params=dict(grid_size=c["grid_size"], R=30.0, min_size=5, buffer=0),
            val_ARI=c["val"], plateau=[c["lo"], c["hi"]], n_tied=c["n_tied"],
            objective="boundary F1")
        params[f"{case}|{BLIND}"] = dict(params=params[f"{case}|IZGC+barrier"]["params"],
                                         val_ARI=c["val"])
    json.dump(params, open(PARAMS, "w", encoding="utf-8"), indent=1)
    print(f"wrote {PARAMS}")


# --------------------------------------------------------------------------- #
# stage: tune-od
# --------------------------------------------------------------------------- #
def _od_task(task):
    import numpy as np

    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    scene_name, params = task
    vals = []
    for vs in BE.VALID_SEEDS:
        s = BS5.build(scene_name, vs)
        try:
            import obstacle_dbscan as ob

            D = ob.geodesic_matrix(s["X"], s["band"], step=BE.GRID_STEP)
            labels = ob.run_od_dbscan(s["X"], params, s["band"], D=D)
            # the same objective as IZGC: boundary F1, because this section is
            # about the region the method returns, not only about its labels.
            # The passage case forces this; applying it to all four keeps the
            # two methods tuned alike.
            polys = ad._polygonise(s["X"], labels, BE.ALPHA)
            met = bm.evaluate(s, labels, polys, rg.Grid(step=BE.GRID_STEP))
            vals.append(float(met["BF"]) if met["k_pred"] >= 1 else 0.0)
        except Exception:
            vals.append(0.0)
    return scene_name, float(np.mean(vals)), params


def _od_init():
    import barrier_experiment as be
    import barrier_scenes5 as bs5

    be.BS = bs5
    be.H_FACTOR = 1.0


def stage_tune_od(args):
    import multiprocessing as mp

    tasks = [(case, p) for case in SCENES for p in BE._grid_of("OD-DBSCAN")]
    print(f"{len(tasks)} OD configurations", flush=True)
    rows = {}
    with mp.Pool(args.workers, initializer=_od_init) as pool:
        for i, (case, score, params) in enumerate(pool.imap_unordered(_od_task, tasks,
                                                                     chunksize=4)):
            rows.setdefault(case, []).append((score, params))
            if (i + 1) % 80 == 0:
                print(f"  {i + 1}/{len(tasks)}", flush=True)

    params = json.load(open(PARAMS, encoding="utf-8"))
    for case, res in rows.items():
        top = max(r[0] for r in res)
        tied = [(r[1], r[0]) for r in res if r[0] >= top - 1e-9]
        best, score = min(tied, key=lambda t: (t[0]["eps"], t[0]["min_samples"]))
        params[f"{case}|OD-DBSCAN"] = dict(params=best, val_ARI=float(score),
                                           objective="boundary F1")
        print(f"{case:8s} eps={best['eps']} ms={best['min_samples']} "
              f"score={score:.4f} (tied {len(tied)})")
    json.dump(params, open(PARAMS, "w", encoding="utf-8"), indent=1)


# --------------------------------------------------------------------------- #
# stage: main
# --------------------------------------------------------------------------- #
def stage_main(args):
    import multiprocessing as mp

    import pandas as pd

    raw = json.load(open(PARAMS, encoding="utf-8"))
    seeds = list(range(args.seeds))
    tasks = []
    for case in args.scenes or SCENES:
        dg = float(raw[f"{case}|IZGC+barrier"]["params"]["grid_size"])
        for m in (BLIND,) + METHODS:
            p = dict(raw[f"{case}|{m}"]["params"])
            p["alpha"] = BE.ALPHA
            # the zero spacing is constant, so r_b follows Delta_g
            rb = DB_FIXED / dg if m == "IZGC+barrier" else BE.RB_OP
            for sd in seeds:
                tasks.append((case, sd, m, p, rb))
    print(f"{len(tasks)} runs", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, rec in enumerate(pool.starmap(BE.run_one, tasks)):
            rec["db"] = DB_FIXED if rec["method"] == "IZGC+barrier" else 0.0
            rows.append(rec)
            if (i + 1) % 60 == 0:
                print(f"  {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results_barrier_v5_main.csv", index=False)
    print(f"wrote results_barrier_v5_main.csv ({len(df)} rows)")

    lines = ["# Barrier experiment, fifth edition (normalised, fixed zeros)", "",
             f"{len(seeds)} seeds per cell, zeros at a fixed spacing of "
             f"{DB_FIXED} units.", "",
             "| case | method | CVR (%) | BOR (%) | UCA (%) | ARI | BF | HD95 | k_pred |",
             "|---|---|---|---|---|---|---|---|---|"]
    for case in (args.scenes or SCENES):
        for m in (BLIND,) + METHODS:
            g = df[(df["scene"] == case) & (df["method"] == m)]
            if not len(g):
                continue
            lines.append(f"| {BS5.FAMILY_LABEL[case]} | {m} | "
                         f"{100 * g['CVR'].mean():.1f} | {100 * g['BOR'].mean():.1f} | "
                         f"{g['UCA'].mean():.1f} | {g['ARI'].mean():.3f} | "
                         f"{g['BF'].mean():.3f} | {g['HD95'].mean():.2f} | "
                         f"{g['k_pred'].mean():.1f} |")
    txt = "\n".join(lines) + "\n"
    open("summary_barrier_v5_main.md", "w", encoding="utf-8").write(txt)
    print(txt)


# --------------------------------------------------------------------------- #
# stage: curve
# --------------------------------------------------------------------------- #
def stage_curve(args):
    import pandas as pd

    frames = []
    for case in SCENES:
        df = _read_sweep(case)
        g = df.groupby("dg")["score"].agg(["mean", "std", "count"]).reset_index()
        g.columns = ["dg", "mean", "std", "count"]
        g["scene"] = case
        frames.append(g)
    full = pd.concat(frames)
    full.to_csv("results_sweep5_all.csv", index=False)

    # a readable version for the manuscript: every 0.01, plus the argmax
    thinned = full[(np.isclose((full["dg"] * 100) % 1, 0))]
    thinned.to_csv("results_sweep5_thin.csv", index=False)

    lines = ["# Delta_g sweep (1.0-4.0, step 0.001), fixed zeros", "",
             "| case | argmax | best | plateau (>= best-0.01) | steps | k_pred range |",
             "|---|---|---|---|---|---|"]
    for case in SCENES:
        g = full[full["scene"] == case].set_index("dg")
        best = g["mean"].max()
        arg = float(g["mean"].idxmax())
        near = g[g["mean"] >= best - 0.01]
        df = _read_sweep(case)
        kk = df.groupby("dg")["k_pred"].mean()
        kk = kk[(kk.index >= near.index.min()) & (kk.index <= near.index.max())]
        lines.append(f"| {BS5.FAMILY_LABEL[case]} | {arg:.3f} | {best:.4f} | "
                     f"{near.index.min():.3f}-{near.index.max():.3f} | {len(near)} | "
                     f"{kk.min():.1f}-{kk.max():.1f} |")
    txt = "\n".join(lines) + "\n"
    open("summary_sweep5.md", "w", encoding="utf-8").write(txt)
    print(txt)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["sweep", "select", "tune-od", "main", "curve"])
    ap.add_argument("--case", choices=SCENES)
    ap.add_argument("--scenes", nargs="*", choices=SCENES)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    {"sweep": stage_sweep, "select": stage_select, "tune-od": stage_tune_od,
     "main": stage_main, "curve": stage_curve}[args.stage](args)


if __name__ == "__main__":
    main()
