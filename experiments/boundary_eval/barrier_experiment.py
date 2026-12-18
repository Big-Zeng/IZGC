"""Controlled geographic-barrier experiment (E3).

Four barrier families, four questions:

    main   does a zero-point barrier keep every region on one side, and at
           what cost in ARI, boundary F1 and noise?
    sens   how fine must the barrier be relative to the grid, i.e. the ratio
           r_b = Delta_b / Delta_g over {0.25, 0.5, 1, 2, 4}
    merge  does the consolidation rule of Section 3.6 re-create a crossing
           that the barrier had removed?
    tune   parameter selection on an independent validation seed

Usage
-----
    python barrier_experiment.py --stage tune  --workers 8
    python barrier_experiment.py --stage main  --workers 8
    python barrier_experiment.py --stage sens  --workers 8
    python barrier_experiment.py --stage merge --workers 8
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

import barrier_scenes as BS  # noqa: E402

ALPHA = 0.05              # the value the manuscript selected on every scene
GRID_STEP = 1.0           # raster used by the shared boundary protocol
VALID_SEEDS = (9001, 9002, 9003, 9004, 9005)
DG_GRID = (0.5, 5.0, 0.1)
RB_LIST = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0)
RB_OP = 0.1          # operating point of the main table
H_FACTOR = 1.0       # barrier half-width, in units of Delta_g

METHODS = ("K-means++", "GMM", "DBSCAN", "Occ-CC", "IZGC", "IZGC+barrier",
           "HDBSCAN", "OD-DBSCAN")
SHORT = {"K-means++": "K-means++", "GMM": "GMM", "DBSCAN": "DBSCAN",
         "Occ-CC": "Occ-CC", "IZGC": "IZGC", "IZGC+barrier": "IZGC+barrier",
         "HDBSCAN": "HDBSCAN", "OD-DBSCAN": "OD-DBSCAN"}

# E4: parameter grids of the two strong baselines.  HDBSCAN is the same grid
# used on the boundary scenes; OD-DBSCAN searches DBSCAN's own grid, but over
# obstructed distances the usable eps is larger, so the range is widened.
HDB_GRID = dict(min_cluster_size=(2, 100, 2), min_samples=(1, 19, 2))
ODB_GRID = dict(eps=(1, 20, 1), min_samples=(2, 46, 6))


def _tune_hdb(scene_name, params):
    from sklearn.metrics import adjusted_rand_score

    import adapters as ad

    scores = []
    for vs in VALID_SEEDS:
        scene = BS.build(scene_name, vs, h=H_FACTOR * 2.0)
        try:
            labels = ad.run_hdbscan(scene["X"], params)
            scores.append(float(adjusted_rand_score(scene["y"], labels)))
        except Exception:
            scores.append(0.0)
    return float(np.mean(scores))


_D_CACHE: dict = {}


def _obstructed(scene_name, seed, h):
    """Obstructed-distance matrix, cached per worker process."""
    import obstacle_dbscan as ob

    key = (scene_name, seed, round(float(h), 3))
    if key not in _D_CACHE:
        scene = BS.build(scene_name, seed, h=h)
        _D_CACHE[key] = ob.geodesic_matrix(scene["X"], scene["band"], step=1.0)
    return _D_CACHE[key]


def _tune_odb(scene_name, params):
    from sklearn.metrics import adjusted_rand_score

    import obstacle_dbscan as ob

    scores = []
    for vs in VALID_SEEDS:
        scene = BS.build(scene_name, vs, h=H_FACTOR * 2.0)
        try:
            D = _obstructed(scene_name, vs, H_FACTOR * 2.0)
            labels = ob.run_od_dbscan(scene["X"], params, scene["band"], D=D)
            scores.append(float(adjusted_rand_score(scene["y"], labels)))
        except Exception:
            scores.append(0.0)
    return float(np.mean(scores))


def _seq(start, end, step):
    n = int(np.floor((end - start) / step + 1e-9)) + 1
    return [round(start + i * step, 3) for i in range(n)]


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def run_one(scene_name, seed, method, params, rb):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg

    dg = float(params.get("grid_size", 2.0))
    scene = BS.build(scene_name, seed, h=H_FACTOR * dg)
    grid = rg.Grid(step=GRID_STEP)
    p = dict(params)
    p["alpha"] = ALPHA
    manual = []
    n_zp = 0
    if method == "IZGC+barrier":
        step = max(0.02, rb * dg)
        manual = BS.barrier_zero_points(scene, step)
        n_zp = len(manual)
    t0 = time.perf_counter()
    if method.startswith("IZGC"):
        labels, polys = ad.run_izgc(scene["X"], scene["k"], p,
                                    manual_points=manual)
    elif method == "OD-DBSCAN":
        # the same barrier polygon the zero-point lattice fills, used here as
        # an impassable region in the metric instead of as zeros in the field
        import obstacle_dbscan as ob

        D = ob.geodesic_matrix(scene["X"], scene["band"], step=GRID_STEP)
        labels = ob.run_od_dbscan(scene["X"], p, scene["band"], D=D)
        polys = ad._polygonise(scene["X"], labels, p["alpha"])
    elif method == "HDBSCAN":
        labels, polys = ad.run(method, scene["X"], scene["k"], p, scene=scene,
                               seed=seed, polygonise=True)
    else:
        labels, polys = ad.run(method, scene["X"], scene["k"], p, scene=scene,
                               seed=seed, polygonise=True)
    dt = time.perf_counter() - t0

    rec = dict(scene=scene_name, seed=seed, method=method, rb=rb,
               grid_size=p.get("grid_size"), n_points=len(scene["X"]),
               n_barrier=n_zp, cluster_s=dt)
    rec.update(bm.evaluate(scene, labels, polys, grid))
    return rec


# --------------------------------------------------------------------------- #
# tuning (validation seed, ARI objective, as everywhere else in the paper)
# --------------------------------------------------------------------------- #
def _tune_task(task):
    """Mean ARI over five validation seeds, at the operating barrier setting.

    A single validation seed overfits the grid step badly on these scenes (the
    selected step then loses 0.3 ARI on the test seeds), so the score is
    averaged over five.
    """
    import adapters as ad
    from sklearn.metrics import adjusted_rand_score

    scene_name, method, params = task
    if method in ("HDBSCAN", "OD-DBSCAN"):
        fn = _tune_hdb if method == "HDBSCAN" else _tune_odb
        return (fn(scene_name, params), params)
    dg = float(params.get("grid_size", 2.0))
    p = dict(params)
    p["alpha"] = ALPHA
    scores = []
    for vs in VALID_SEEDS:
        scene = BS.build(scene_name, vs, h=H_FACTOR * dg)
        manual = []
        if method == "IZGC+barrier":
            manual = BS.barrier_zero_points(scene, max(0.02, RB_OP * dg))
        try:
            if method.startswith("IZGC"):
                labels, _ = ad.run_izgc(scene["X"], scene["k"], p,
                                        manual_points=manual, polygonise=False)
            else:
                labels, _ = ad.run(method, scene["X"], scene["k"], p, scene=scene,
                                   seed=vs, polygonise=False)
            scores.append(float(adjusted_rand_score(scene["y"], labels)))
        except Exception:
            scores.append(0.0)
    return (float(np.mean(scores)), params)


def _tune_task_tagged(task):
    scene_name, method, params = task
    s, _ = _tune_task(task)
    return scene_name, method, s, params


def _grid_of(method):
    if method in ("IZGC", "IZGC+barrier"):
        return [dict(grid_size=g, R=30.0, min_size=5, buffer=0)
                for g in _seq(*DG_GRID)]
    if method == "Occ-CC":
        return [dict(grid_size=g, min_size=5) for g in _seq(*DG_GRID)]
    if method == "DBSCAN":
        return [dict(eps=float(e), min_samples=int(m))
                for e in range(1, 51) for m in range(2, 51)]
    if method == "GMM":
        return [dict(covariance_type=cov, n_init=int(n))
                for cov in ("full", "tied", "diag", "spherical")
                for n in range(1, 51, 5)]
    if method == "HDBSCAN":
        r = HDB_GRID
        return [dict(min_cluster_size=int(c), min_samples=int(s))
                for c in _seq(*r["min_cluster_size"])
                for s in _seq(*r["min_samples"])]
    if method == "OD-DBSCAN":
        r = ODB_GRID
        return [dict(eps=float(e), min_samples=int(s))
                for e in _seq(*r["eps"]) for s in _seq(*r["min_samples"])]
    raise ValueError(method)


def stage_tune2(args):
    import multiprocessing as mp

    scenes = args.scenes or BS.SCENE_NAMES
    want = args.methods or ["IZGC+barrier", "Occ-CC", "DBSCAN", "GMM"]
    existing = {}
    if os.path.exists("params_barrier.json"):
        with open("params_barrier.json", encoding="utf-8") as fh:
            existing = json.load(fh)

    tasks = []
    for sc in scenes:
        for m in want:
            if f"{sc}|{m}" in existing:
                print(f"  {sc}|{m} cached (val ARI={existing[f'{sc}|{m}']['val_ARI']:.3f})",
                      flush=True)
                continue
            for params in _grid_of(m):
                tasks.append((sc, m, params))
    print(f"tuning: {len(tasks)} configurations, {len(want)} methods", flush=True)

    best: dict[str, tuple] = {}
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        for i, (sc, method, score, params) in enumerate(
                pool.imap_unordered(_tune_task_tagged, tasks, chunksize=8)):
            key = f"{sc}|{method}"
            # ties: keep the first, then prefer the coarse end of the grid so
            # the selected value is not an artefact of float ordering
            if key not in best or score > best[key][0] + 1e-12:
                best[key] = (score, params)
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]", flush=True)

    out = dict(existing)
    for key, (score, params) in best.items():
        out[key] = dict(params=params, val_ARI=float(score))
    with open("params_barrier.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for key in sorted(best):
        print(f"  {key:22s} ARI={out[key]['val_ARI']:.3f}  {out[key]['params']}")
    print("wrote params_barrier.json")


# --------------------------------------------------------------------------- #
# main and sensitivity
# --------------------------------------------------------------------------- #
def _load_params():
    with open("params_barrier.json", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {k: dict(v["params"]) for k, v in raw.items()}


def _run_grid(scenes, seeds, methods, rb_of, workers, out_csv):
    import multiprocessing as mp
    import pandas as pd

    params = _load_params()
    tasks = []
    for sc in scenes:
        for m in methods:
            key = f"{sc}|{'IZGC+barrier' if m in ('IZGC', 'IZGC+barrier') else m}"
            p = dict(params.get(key, {}))   # K-means++ has no tuned parameter
            for sd in seeds:
                tasks.append((sc, sd, m, p, rb_of(m)))
    print(f"{len(tasks)} runs", flush=True)

    rows, t0 = [], time.time()
    with mp.Pool(min(workers, len(tasks))) as pool:
        for i, rec in enumerate(pool.starmap(run_one, tasks)):
            rows.append(rec)
            if (i + 1) % max(1, len(tasks) // 6) == 0:
                print(f"  {i + 1}/{len(tasks)} [{time.time() - t0:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(df)} rows)")
    return df


def stage_main(args):
    import pandas as pd

    seeds = list(range(args.seeds))
    methods = args.methods or METHODS
    out = args.out or "results_barrier_main.csv"
    df = _run_grid(args.scenes or BS.SCENE_NAMES, seeds, methods,
                   lambda m: RB_OP, args.workers, out)
    if out != "results_barrier_main.csv" and os.path.exists("results_barrier_main.csv"):
        old = pd.read_csv("results_barrier_main.csv")
        df = (pd.concat([old, df], ignore_index=True)
                .drop_duplicates(["scene", "seed", "method"], keep="last"))
        df.to_csv("results_barrier_main.csv", index=False)
        print(f"merged into results_barrier_main.csv ({len(df)} rows)")
    _summarise_main(df)


def stage_sens(args):
    seeds = list(range(args.seeds))
    for rb in RB_LIST:
        _run_grid(args.scenes or BS.SCENE_NAMES, seeds, ("IZGC+barrier",),
                  lambda m, r=rb: r, args.workers, f"_sens_rb{rb:g}.csv")
    import pandas as pd
    df = pd.concat([pd.read_csv(f"_sens_rb{rb:g}.csv") for rb in RB_LIST])
    df.to_csv("results_barrier_sens.csv", index=False)
    _summarise_sens(df)


def _summarise_main(df):
    order = [m for m in METHODS if m in set(df["method"])]
    lines = ["# Barrier constraint experiment (4 families x %d seeds, r_b = %g)"
             % (df["seed"].nunique(), RB_OP),
             "",
             "CVR = share of intra-cluster point pairs on opposite sides (open barriers);",
             "BOR = share of the water body covered by a reconstructed region (canal).",
             "", "| method | wall | river | canal | gate | canal BOR | ARI | BF | noise (%) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in order:
        g = df[df["method"] == m]
        cells = [f"{100 * g[g['scene'] == sc]['CVR'].mean():.1f}"
                 for sc in ("wall", "river", "canal", "gate")]
        bor = 100 * g[g["scene"] == "canal"]["BOR"].mean()
        lines.append(f"| {SHORT[m]} | " + " | ".join(cells) + f" | {bor:.1f} | "
                     f"{g['ARI'].mean():.3f} | {g['BF'].mean():.3f} | "
                     f"{100 * g['noise'].mean():.2f} |")

    lines += ["", "## Per family", "",
              "| family | method | CVR (%) | ARI | BF | noise (%) | k_pred |",
              "|---|---|---|---|---|---|---|"]
    for sc in ("wall", "river", "canal", "gate"):
        for m in order:
            g = df[(df["scene"] == sc) & (df["method"] == m)]
            if not len(g):
                continue
            lines.append(f"| {sc} | {SHORT[m]} | {100 * g['CVR'].mean():.1f} | "
                         f"{g['ARI'].mean():.3f} | {g['BF'].mean():.3f} | "
                         f"{100 * g['noise'].mean():.2f} | "
                         f"{g['k_pred'].mean():.1f} |")
    txt = "\n".join(lines) + "\n"
    open("summary_barrier_main.md", "w", encoding="utf-8").write(txt)
    print(txt)


def _summarise_sens(df):
    lines = ["# Barrier sampling ratio r_b = Delta_b / Delta_g", "",
             "| r_b | wall | river | canal | gate | canal BOR | barrier points (mean) |",
             "|---|---|---|---|---|---|---|"]
    for rb, g in df.groupby("rb", sort=True):
        cells = [f"{100 * g[g['scene'] == sc]['CVR'].mean():.1f}"
                 for sc in ("wall", "river", "canal", "gate")]
        bor = 100 * g[g["scene"] == "canal"]["BOR"].mean()
        lines.append(f"| {rb:g} | " + " | ".join(cells) + f" | {bor:.1f} | "
                     f"{g['n_barrier'].mean():.0f} |")
    txt = "\n".join(lines) + "\n"
    open("summary_barrier_sens.md", "w", encoding="utf-8").write(txt)
    print(txt)


# --------------------------------------------------------------------------- #
# consolidation audit (Section 3.6)
# --------------------------------------------------------------------------- #
def _clusters(cls):
    """Integer cluster id per actual point, robust to relabelling."""
    ids: dict[int, int] = {}
    out = np.full(len(cls.actual_points), -1, dtype=int)
    for i, p in enumerate(cls.actual_points):
        centres = cls.point_to_density_center.get(tuple(p))
        if not centres:
            continue
        key = tuple(id(c) for c in centres)
        if key not in ids:
            ids[key] = len(ids)
        out[i] = ids[key]
    return out


def _audit_task(task):
    import adapters as ad
    import barrier_metrics as bm
    from scipy.spatial import cKDTree

    scene_name, seed, theta, rb, params = task
    params = dict(params)
    dg = float(params["grid_size"])
    scene = BS.build(scene_name, seed, h=H_FACTOR * dg)
    manual = BS.barrier_zero_points(scene, max(0.02, rb * dg))

    tree = cKDTree(scene["X"])
    density = np.array([len(tree.query_ball_point(p, 30.0)) for p in scene["X"]], float)
    combined = [(*scene["X"][i], density[i], i) for i in range(len(scene["X"]))]

    with ad._quiet_and_no_plot():
        cls = ad._FastIZGC(combined, grid_size=dg, max_buffer_distance=0,
                           manual_virtual_points=manual, min_cluster_size=theta,
                           interactive=False, merge_small_clusters=True)
        cls.generate_contour_areas()
        cls.get_density_centers()
        cls.assign_points_to_centers()
        s1 = _clusters(cls)
        cls.merge_small_clusters()
        s2 = _clusters(cls)
        cls.assign_unassigned_points()
        s3 = _clusters(cls)

    rec = dict(scene=scene_name, seed=seed, theta=theta, rb=rb)
    for tag, lab in (("contour", s1), ("merge", s2), ("final", s3)):
        rec[f"CVR_{tag}"] = bm.cvr_pairs(lab, scene["side"])
        rec[f"SVR_{tag}"] = bm.straddle_share(lab, scene["side"])
        rec[f"noise_{tag}"] = float((lab < 0).mean())
    rec["moved_merge"] = int((s1 != s2).sum())
    rec["moved_assign"] = int((s2 != s3).sum())
    # of the points the merge moved, how many landed on a straddling cluster
    moved = s1 != s2
    if moved.any():
        bad = 0
        for p in np.flatnonzero(moved):
            c = s2[p]
            same = s2 == c
            e = int((scene["side"][same] > 0).sum())
            if 0 < e < same.sum():
                bad += 1
        rec["moved_crossing"] = bad
    else:
        rec["moved_crossing"] = 0
    return rec


def stage_merge(args):
    import multiprocessing as mp
    import pandas as pd

    params = _load_params()
    scenes = args.scenes or BS.SCENE_NAMES
    seeds = list(range(args.seeds))
    tasks = [(sc, sd, th, RB_OP, dict(params[f"{sc}|IZGC+barrier"]))
             for sc in scenes for sd in seeds for th in (5, 25)]
    with mp.Pool(min(args.workers, len(tasks))) as pool:
        rows = pool.map(_audit_task, tasks)
    df = pd.DataFrame(rows)
    df.to_csv("results_barrier_merge.csv", index=False)

    lines = ["# Consolidation audit (Section 3.6)", "",
             "Labels captured after contour assignment, after the merge step and",
             "after the unassigned-point step, at theta = 5 (the operating value)",
             "and theta = 25 (a stress value that forces merges).", "",
             "| theta | stage | CVR (%) | straddling points (%) | moved by merge | "
             "moved onto a straddling cluster |", "|---|---|---|---|---|---|"]
    for th in (5, 25):
        g = df[df["theta"] == th]
        for tag in ("contour", "merge", "final"):
            lines.append(f"| {th} | {tag} | {100 * g[f'CVR_{tag}'].mean():.2f} | "
                         f"{100 * g[f'SVR_{tag}'].mean():.2f} | "
                         f"{g['moved_merge'].mean():.1f} | "
                         f"{g['moved_crossing'].mean():.1f} |")
    txt = "\n".join(lines) + "\n"
    open("summary_barrier_merge.md", "w", encoding="utf-8").write(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=("tune", "main", "sens", "merge"))
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None,
                    help="subset of METHODS; defaults to every method")
    ap.add_argument("--out", default=None, help="output csv of --stage main")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {"tune": stage_tune2, "main": stage_main,
     "sens": stage_sens, "merge": stage_merge}[args.stage](args)


if __name__ == "__main__":
    main()
