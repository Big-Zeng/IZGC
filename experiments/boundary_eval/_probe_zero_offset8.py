"""What happens when the zero band is pushed slightly into the obstacle?

The contour boundary stands off into the water by roughly one unit: boundary
precision is 0.63 against 0.84 for an alpha envelope, while recall runs the
other way (0.84 against 0.72).  The zeros sit exactly on the shoreline, and the
region is read off a grid of step 1.8, so a cell whose centre is waterward of
the shore can still carry a positive density and be labelled land.  If that
quantisation is the cause, then moving the zeros outward -- into the water, by a
fraction of a cell -- should pull the boundary back toward the shore and raise
precision.

The offset is measured along the local normal of the shoreline.  The direction
is taken from the gradient of the distance-to-land field: distance to land grows
as one walks into the water, so its gradient points outward.  Each moved point is
clamped to stay inside the water body, so no zero is ever left standing on dry
land.

    python _probe_zero_offset8.py --seeds 5 --workers 8
    python _probe_zero_offset8.py --seeds 5 --workers 8 --tag fine
"""

from __future__ import annotations

import argparse
import csv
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
import barrier_scenes8 as BS8            # noqa: E402

EXP = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments")
DG = 1.80
MS = 5
OFFSETS = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
HAT = 0.20          # resolution of the distance field, in scene units
FIELDS = ["scene", "seed", "delta", "BF", "BPrec", "BRec", "HD95", "BOR",
          "UCA", "ARI", "CVR", "k_pred", "med_d", "in_water", "n_zeros",
          "moved", "on_land", "area_ratio"]


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


# --------------------------------------------------------------------------- #
# normals
# --------------------------------------------------------------------------- #
def shore_normals(scene, zeros, n_ang=72, radii=(0.12, 0.24, 0.36)):
    """Unit vectors pointing from the shoreline into the water, one per zero.

    A raster distance field is not usable here: at the boundary the nearest cell
    is land about six times in ten, the field is flat there, and the gradient
    vanishes.  Instead each zero is asked which direction leaves the most of its
    own probe points inside the water body.  Only zeros that actually sit on the
    shoreline get a vector; the axis chain is left where it is, since the medial
    axis of a channel has no shoreline normal.
    """
    import shapely

    band = scene["band"]
    shore = band.boundary
    d = shapely.distance(shapely.points(zeros), shore)
    is_shore = d < 0.06

    th = np.arange(n_ang) * (2.0 * np.pi / n_ang)
    ux, uy = np.cos(th), np.sin(th)
    score = np.zeros((len(zeros), n_ang), dtype=np.int8)
    for r in radii:
        px = zeros[:, 0:1] + r * ux[None, :]
        py = zeros[:, 1:2] + r * uy[None, :]
        score += shapely.contains_xy(band, px, py).astype(np.int8)

    best = score.max(axis=1)
    n = np.zeros_like(zeros, dtype=float)
    ok = is_shore & (best >= 2)
    for i in np.nonzero(ok)[0]:
        m = score[i] == best[i]
        vx, vy = ux[m].mean(), uy[m].mean()
        nm = np.hypot(vx, vy)
        if nm > 1e-9:
            n[i] = (vx / nm, vy / nm)
    return n, float(ok.mean())


def shifted(scene, zeros, normals, delta):
    """Zeros moved by delta along the outward normal, kept inside the water."""
    import shapely

    if abs(delta) < 1e-12:
        return zeros
    moved = zeros + delta * normals
    if delta > 0:                     # outward: a zero may not enter the land
        water = scene["band"].buffer(0.02)
        inside = shapely.contains_xy(water, moved[:, 0], moved[:, 1])
        moved = np.where(inside[:, None], moved, zeros)
    return moved


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _task(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    import shapely
    from sklearn.metrics import adjusted_rand_score

    case, seed, delta, pts, moved, on_land = job
    s = BS8.build(case, seed)
    zeros = [(float(x), float(y)) for x, y in pts]
    lab, pol = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=DG, R=30.0, min_size=MS, buffer=0),
                           manual_points=zeros, polygonise=True)
    met = bm.evaluate(s, lab, pol, rg.Grid(step=BE.GRID_STEP))

    gt = np.vstack([rg.boundary_points(p, 1.0) for p in s["polys"]])
    pr = np.vstack([rg.boundary_points(p, 1.0) for p in pol])
    med = float(np.median(rg.nn_distances(pr, gt)))
    inw = float(shapely.contains_xy(s["band"], pr[:, 0], pr[:, 1]).mean())
    area_ratio = float(sum(p.area for p in pol) / s["dry_land"].area)
    keep = s["y"] > 0
    return dict(
        scene=case, seed=int(seed), delta=float(delta),
        BF=float(met["BF"]), BPrec=float(met["BPrec"]),
        BRec=float(met["BRec"]), HD95=float(met["HD95"]),
        BOR=float(met["BOR"]), UCA=float(met.get("UCA", np.nan)),
        ARI=float(adjusted_rand_score(s["y"][keep], lab[keep])),
        CVR=float(met["CVR"]), k_pred=int(met["k_pred"]),
        med_d=med, in_water=inw, n_zeros=len(zeros),
        moved=float(moved), on_land=float(on_land),
        area_ratio=area_ratio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--offsets", default="",
                    help="comma separated, e.g. -0.5,0,0.5,1.0")
    args = ap.parse_args()

    import shapely

    offsets = ([float(v) for v in args.offsets.split(",")] if args.offsets
               else list(OFFSETS))
    t0 = time.time()
    jobs = []
    for case in BS8.SCENE_NAMES:
        for seed in range(args.seeds):
            s = BS8.build(case, seed)
            zeros = np.asarray(BS8.barrier_zero_points(s, BS8.DB_FIXED), dtype=float)
            nrm, share = shore_normals(s, zeros)
            print(f"  {case:8s} seed {seed}  zeros {len(zeros)}  "
                  f"shore-anchored {share:.2f}", flush=True)
            for d in offsets:
                z = shifted(s, zeros, nrm, d)
                step = np.hypot(*(z - zeros).T)
                land = shapely.contains_xy(s["dry_land"], z[:, 0], z[:, 1])
                jobs.append((case, seed, d, z.tolist(),
                             float((step > 1e-6).mean()), float(land.mean())))

    rows = []
    with mp.Pool(args.workers, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, jobs, chunksize=1), 1):
            rows.append(r)
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["scene"], r["seed"], r["delta"]))

    out = EXP / f"results_v8_zero_offset_{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {out}  ({len(rows)} rows, {time.time() - t0:.0f}s)")

    import pandas as pd

    d = pd.DataFrame(rows)
    g = d.groupby(["scene", "delta"])[
        ["BF", "BPrec", "BRec", "HD95", "BOR", "ARI", "k_pred", "med_d",
         "in_water", "area_ratio", "on_land"]].mean().round(3)
    for case in BS8.SCENE_NAMES:
        print(f"\n== {case}")
        print(g.loc[case].to_string())
    print("\n== all cases")
    print(d.groupby("delta")[["BF", "BPrec", "BRec", "HD95", "BOR", "ARI",
                              "k_pred", "med_d", "in_water", "area_ratio",
                              "on_land"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
