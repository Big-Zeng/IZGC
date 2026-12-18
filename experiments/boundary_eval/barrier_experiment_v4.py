"""Barrier experiment on the four obstacle classes (E3, fourth edition).

The runner itself is the one from barrier_experiment.py -- same tuning rule,
same metrics, same seeds -- but the scene module is swapped for
barrier_scenes4 and the comparison is restricted to the two methods that can
use a barrier at all: IZGC with the zero-valued constraint, and the
barrier-aware distance baseline OD-DBSCAN.

The blind reference (IZGC without the constraint) is run on the same scenes and
the same parameters, so the table can state what the constraint is worth.

Windows note: the pool uses spawn, so each worker re-imports this module; the
initializer re-points barrier_experiment at the new scene module inside every
worker process.

    python barrier_experiment_v4.py --stage tune  --workers 8
    python barrier_experiment_v4.py --stage main  --workers 8
    python barrier_experiment_v4.py --stage sens  --workers 8
    python barrier_experiment_v4.py --stage merge --workers 8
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

import barrier_scenes4 as BS4            # noqa: E402
import barrier_experiment as BE          # noqa: E402

PARAMS = "params_barrier_v4.json"
METHODS = ("IZGC+barrier", "OD-DBSCAN")
BLIND = "IZGC"
DG_GRID = (1.2, 2.6, 0.1)   # 15 steps; IZGC gets the same sweep as the baseline

# redirect the shared runner at the new scene set, in this process and (via
# _init) in every worker: the parent builds the task grid from these values
BE.BS = BS4
BE.DG_GRID = DG_GRID
BE.H_FACTOR = 1.0
_tune_task = BE._tune_task


def _bf_task(task):
    """Score a configuration by boundary F1 instead of ARI.

    On the passage case the ground truth is a single region, and a single region
    is what every configuration returns -- including the one that labels all 800
    points as noise, which also scores ARI = 1.0.  ARI cannot rank the sweep
    there, so the passage is tuned on how closely the region boundary follows
    the shoreline, which is the quantity the case exists to measure.
    """
    import numpy as np

    scene_name, method, params = task
    vals = []
    for vs in BE.VALID_SEEDS:
        rec = BE.run_one(scene_name, vs, method, params, BE.RB_OP)
        vals.append(float(rec["BF"]) if rec["k_pred"] >= 1 else 0.0)
    return float(np.mean(vals)), params


def _tune_dispatch(task):
    if task[0] == "bridge":
        return _bf_task(task)
    return _tune_task(task)


def _init():
    """Worker initialiser: redirect the shared runner at the new scenes."""
    import barrier_experiment as be
    import barrier_scenes4 as bs2
    be.BS = bs2
    be.DG_GRID = DG_GRID
    be.H_FACTOR = 1.0
    be._tune_task = _tune_dispatch


def _params_key(scene, method):
    return f"{scene}|{method if method != BLIND else 'IZGC+barrier'}"


def _grid_of(method):
    if method == BLIND:
        method = "IZGC+barrier"
    return BE._grid_of(method)


def _load_params():
    with open(PARAMS, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {k: dict(v["params"]) for k, v in raw.items()}


# --------------------------------------------------------------------------- #
# tuning
# --------------------------------------------------------------------------- #
def stage_tune(args):
    import multiprocessing as mp

    scenes = args.scenes or BS4.SCENE_NAMES
    existing = {}
    if os.path.exists(PARAMS):
        with open(PARAMS, encoding="utf-8") as fh:
            existing = json.load(fh)

    tasks = []
    for sc in scenes:
        for m in METHODS:
            if f"{sc}|{m}" in existing:
                v = existing[f"{sc}|{m}"]["val_ARI"]
                print(f"  {sc}|{m} cached (val ARI={v if v is None else round(v, 3)})",
                      flush=True)
                continue
            for params in _grid_of(m):
                tasks.append((sc, m, params))
    print(f"tuning: {len(tasks)} configurations", flush=True)

    rows: dict[str, list] = {}
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, (sc, method, score, params) in enumerate(
                pool.imap_unordered(BE._tune_task_tagged, tasks, chunksize=8)):
            rows.setdefault(f"{sc}|{method}", []).append((score, params))
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]", flush=True)

    # deterministic tie-break: among the configurations that reach the maximum
    # validation ARI, keep the finest grid.  The arrival order of an unordered
    # pool is arbitrary, and on these scenes several steps score exactly 1.000;
    # without a rule the selected step would be an artefact of scheduling.
    best: dict[str, tuple] = {}
    for key, res in rows.items():
        top = max(r[0] for r in res)
        tied = [(r[1], r[0]) for r in res if r[0] >= top - 1e-9]
        if key.endswith("IZGC+barrier"):
            params, score = min(tied, key=lambda t: t[0].get("grid_size", 0.0))
        else:
            # same rule for the baseline: among the configurations that reach
            # the maximum, keep the smallest neighbourhood.  Several eps values
            # score exactly 1.000 here, and picking by arrival order would make
            # the reported run depend on pool scheduling.
            params, score = min(tied, key=lambda t: (t[0].get("eps", 0.0),
                                                     t[0].get("min_samples", 0)))
        best[key] = (score, params)
        print(f"  {key:22s} best={top:.3f} chosen={score:.3f} "
              f"tied={len(tied)} {params}", flush=True)

    out = dict(existing)
    for key, (score, params) in best.items():
        out[key] = dict(params=params, val_ARI=float(score))
    with open(PARAMS, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for key in sorted(best):
        print(f"  {key:22s} ARI={out[key]['val_ARI']:.3f}  {out[key]['params']}")
    print(f"wrote {PARAMS}")


# --------------------------------------------------------------------------- #
# main / sensitivity
# --------------------------------------------------------------------------- #
def _run_grid(scenes, seeds, methods, rb_of, workers, out_csv):
    import multiprocessing as mp
    import pandas as pd

    params = _load_params()
    tasks = []
    for sc in scenes:
        for m in methods:
            p = dict(params.get(_params_key(sc, m), {}))
            for sd in seeds:
                tasks.append((sc, sd, m, p, rb_of(m)))
    print(f"{len(tasks)} runs", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(min(workers, len(tasks)), initializer=_init) as pool:
        for i, rec in enumerate(pool.starmap(BE.run_one, tasks)):
            rows.append(rec)
            if (i + 1) % max(1, len(tasks) // 6) == 0:
                print(f"  {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(df)} rows)")
    return df


def stage_main(args):
    seeds = list(range(args.seeds))
    methods = (BLIND,) + METHODS
    df = _run_grid(args.scenes or BS4.SCENE_NAMES, seeds, methods,
                   lambda m: BE.RB_OP, args.workers, "results_barrier_v4_main.csv")
    _summarise_main(df)


def stage_sens(args):
    import pandas as pd

    seeds = list(range(args.seeds))
    frames = []
    for rb in BE.RB_LIST:
        frames.append(_run_grid(args.scenes or BS4.SCENE_NAMES, seeds,
                                ("IZGC+barrier",), lambda m, r=rb: r,
                                args.workers, f"_sens4_rb{rb:g}.csv"))
    df = pd.concat(frames)
    df.to_csv("results_barrier_v4_sens.csv", index=False)
    _summarise_sens(df)


def _summarise_main(df):
    scenes = BS4.SCENE_NAMES
    labels = BS4.FAMILY_LABEL
    params = json.load(open(PARAMS, encoding="utf-8"))

    lines = ["# Barrier constraint experiment, four obstacle classes", "",
             f"{len(scenes)} cases x {df['seed'].nunique()} seeds, "
             f"r_b = {BE.RB_OP} (zeros laid along the obstacle, spacing "
             f"0.1 Delta_g).", "",
             "CVR = share of intra-cluster point pairs on different banks;",
             "BOR = share of the obstacle covered by a reconstructed region;",
             "UCA = share of the dry land that falls in no region at all.",
             "",
             "| case | k | IZGC Delta_g | OD eps/ms |",
             "|---|---|---|---|"]
    for sc in scenes:
        pi = params.get(f"{sc}|IZGC+barrier", {}).get("params", {})
        po = params.get(f"{sc}|OD-DBSCAN", {}).get("params", {})
        lines.append(f"| {labels[sc]} | {BS4.K_TRUE[sc]} | {pi.get('grid_size')} | "
                     f"eps={po.get('eps')}, ms={po.get('min_samples')} |")
    lines += ["", "## Main table", "",
              "| case | method | CVR (%) | BOR (%) | UCA (%) | ARI | BF | HD95 | k_pred |",
              "|---|---|---|---|---|---|---|---|---|"]
    order = [m for m in (BLIND,) + METHODS if m in set(df["method"])]
    for sc in scenes:
        for m in order:
            g = df[(df["scene"] == sc) & (df["method"] == m)]
            if not len(g):
                continue
            lines.append(f"| {labels[sc]} | {m} | {100 * g['CVR'].mean():.1f} | "
                         f"{100 * g['BOR'].mean():.1f} | "
                         f"{g['UCA'].mean():.1f} | {g['ARI'].mean():.3f} | "
                         f"{g['BF'].mean():.3f} | {g['HD95'].mean():.2f} | "
                         f"{g['k_pred'].mean():.1f} |")
    txt = "\n".join(lines) + "\n"
    open("summary_barrier_v4_main.md", "w", encoding="utf-8").write(txt)
    print(txt)


def _summarise_sens(df):
    scenes = BS4.SCENE_NAMES
    lines = ["# Barrier sampling ratio r_b = Delta_b / Delta_g (bay set)", "",
             "| r_b | " + " | ".join(BS4.FAMILY_LABEL[s] for s in scenes)
             + " | BOR (%) | ARI | BF | barrier points |",
             "|---" * (len(scenes) + 5) + "|"]
    for rb, g in df.groupby("rb", sort=True):
        cells = [f"{100 * g[g['scene'] == sc]['CVR'].mean():.1f}" for sc in scenes]
        lines.append(f"| {rb:g} | " + " | ".join(cells) + f" | "
                     f"{100 * g['BOR'].mean():.1f} | {g['ARI'].mean():.3f} | "
                     f"{g['BF'].mean():.3f} | {g['n_barrier'].mean():.0f} |")
    txt = "\n".join(lines) + "\n"
    open("summary_barrier_v4_sens.md", "w", encoding="utf-8").write(txt)
    print(txt)


# --------------------------------------------------------------------------- #
# consolidation audit
# --------------------------------------------------------------------------- #
def stage_merge(args):
    import multiprocessing as mp
    import pandas as pd

    params = _load_params()
    scenes = args.scenes or BS4.SCENE_NAMES
    seeds = list(range(args.seeds))
    tasks = [(sc, sd, th, BE.RB_OP, dict(params[f"{sc}|IZGC+barrier"]))
             for sc in scenes for sd in seeds for th in (5, 25)]
    with mp.Pool(min(args.workers, len(tasks)), initializer=_init) as pool:
        rows = pool.map(BE._audit_task, tasks)
    df = pd.DataFrame(rows)
    df.to_csv("results_barrier_v4_merge.csv", index=False)

    lines = ["# Consolidation audit (Section 3.6, bay set)", "",
             "| theta | stage | CVR (%) | straddling (%) | moved by merge | onto straddling |",
             "|---|---|---|---|---|---|"]
    for th in (5, 25):
        g = df[df["theta"] == th]
        for tag in ("contour", "merge", "final"):
            lines.append(f"| {th} | {tag} | {100 * g[f'CVR_{tag}'].mean():.2f} | "
                         f"{100 * g[f'SVR_{tag}'].mean():.2f} | "
                         f"{g['moved_merge'].mean():.1f} | "
                         f"{g['moved_crossing'].mean():.1f} |")
    txt = "\n".join(lines) + "\n"
    open("summary_barrier_v4_merge.md", "w", encoding="utf-8").write(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=("tune", "main", "sens", "merge"))
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {"tune": stage_tune, "main": stage_main,
     "sens": stage_sens, "merge": stage_merge}[args.stage](args)


if __name__ == "__main__":
    main()
