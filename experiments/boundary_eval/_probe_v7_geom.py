"""Geometry probe: how wide does a closed canal / a peninsula have to be?

Two of the four v7 scenes put a land or water strip at the width the level set
can just resolve.  At six units the ring canal is swallowed at every step where
the field does not fragment, which makes the scene a limit case rather than a
comparison; at ten units the peninsula is severed at the step boundary F1
prefers.  This probe sweeps the two widths against the grid step, on three
seeds, and reports the four metrics plus the region count, so the widths can be
fixed before the main comparison.

    python _probe_v7_geom.py
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes7 as BS7            # noqa: E402

DGS = (1.6, 1.8, 2.0, 2.2)
RINGS = ((26.0, 20.0), (26.5, 18.5), (27.0, 18.0), (28.0, 18.0))
SPITS = (10.0, 12.0, 14.0)
SEEDS = (0, 1, 2)


def _init():
    import barrier_experiment as be

    be.H_FACTOR = 1.0


def _run(job):
    import adapters as ad
    import barrier_metrics as bm
    import regions as rg
    from sklearn.metrics import adjusted_rand_score

    case, seed, dg, over = job
    for k, v in over.items():                 # a worker re-imports the module,
        setattr(BS7, k, v)                    # so the override travels with the job
    s = BS7.build(case, seed)
    zeros = BS7.barrier_zero_points(s, BS7.DB_FIXED)
    lab, pol = ad.run_izgc(s["X"], s["k"],
                           dict(grid_size=float(dg), R=30.0, min_size=5, buffer=0),
                           manual_points=zeros, polygonise=True)
    met = bm.evaluate(s, lab, pol, rg.Grid(step=BE.GRID_STEP))
    return dict(case=case, seed=seed, dg=dg, over=over,
                ARI=adjusted_rand_score(s["y"], lab), BF=met["BF"],
                BOR=met["BOR"], k=met["k_pred"], UCA=met.get("UCA", np.nan))


def _table(jobs, over, workers=8):
    jobs = [(c, sd, dg, over) for c, sd, dg in jobs]
    rows = []
    with mp.Pool(workers, initializer=_init) as pool:
        for r in pool.imap_unordered(_run, jobs, chunksize=1):
            rows.append(r)
    return rows


def _line(tag, rows, dg):
    sub = [r for r in rows if r["dg"] == dg]
    return (f"  {tag:22s} dg={dg:4.2f}  ARI {np.mean([r['ARI'] for r in sub]):5.3f}  "
            f"BF {np.mean([r['BF'] for r in sub]):5.3f}  "
            f"BOR {100 * np.mean([r['BOR'] for r in sub]):5.1f}%  "
            f"k {np.mean([r['k'] for r in sub]):4.1f}")


def main():
    print("ring: outer/inner radius -> canal width", flush=True)
    for out, inn in RINGS:
        jobs = [("ring", sd, dg) for sd in SEEDS for dg in DGS]
        rows = _table(jobs, dict(RING_OUT=out, RING_IN=inn))
        for dg in DGS:
            print(_line(f"{out:.1f}/{inn:.1f} = {out - inn:.0f} wide", rows, dg),
                  flush=True)

    print("\nspit: peninsula width", flush=True)
    for w in SPITS:
        jobs = [("spit", sd, dg) for sd in SEEDS for dg in DGS]
        rows = _table(jobs, dict(SPIT_W=w))
        for dg in DGS:
            print(_line(f"{w:.0f} wide", rows, dg), flush=True)


if __name__ == "__main__":
    main()
