"""Does the Python transcription reproduce the MATLAB DPC-FWSN?

The barrier experiment needs DPC-FWSN on a distance matrix, which the MATLAB
wrapper cannot accept, so the algorithm was transcribed in `dpc_geodesic.py`.
The transcription is verified the only way that does not beg the question:
against results the MATLAB wrapper already produced and stored, on the six
synthetic scenes of Section 4, at the parameters those runs used.

The wrapper normalises coordinates with `libsvmscale` before `pdist`; the same
normalisation is applied here, so the port sees exactly the matrix the wrapper
saw.  Agreement is then a property of the algorithm, not of the metric.

    python _check_dpc_port.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import adapters as ad          # noqa: E402
import metrics as MT           # noqa: E402
import regions as rg           # noqa: E402
import scene_gen as SG         # noqa: E402
from dpc_geodesic import dpc_fwsn   # noqa: E402

EXP = r"F:/科研/论文/分区论文/GeoInformatica/06_experiments"


def libsvm_scale(X):
    """`libsvmscale(B1, 0, 1)`: each column to [0, 1], independently."""
    X = np.asarray(X, float)
    lo, hi = X.min(axis=0), X.max(axis=0)
    return (X - lo) / np.where(hi > lo, hi - lo, 1.0)


def main():
    ref = pd.read_csv(os.path.join(HERE, "results_dpc.csv"))
    rows = []
    for scene in SG.SCENE_NAMES:
        sub = ref[ref.scene == scene].sort_values("seed")
        params = json.loads(sub.iloc[0]["params"])
        k_nb = int(params["k"])
        alpha = float(params["alpha"])
        for _, r in sub.iterrows():
            s = SG.build(scene, int(r["seed"]))
            Xn = libsvm_scale(s["X"])
            D = np.linalg.norm(Xn[:, None, :] - Xn[None, :, :], axis=2)
            lab = dpc_fwsn(D, int(s["k"]), k_nb)
            pol = ad._polygonise(s["X"], lab, alpha)
            grid = rg.Grid(step=1.0)
            met = MT.evaluate(s, pol, lab, grid)
            from sklearn.metrics import adjusted_rand_score
            rows.append(dict(scene=scene, seed=int(r["seed"]), k_nb=k_nb,
                             ref_ARI=float(r["ARI"]), ref_BF=float(r["BF"]),
                             port_ARI=adjusted_rand_score(s["y"], lab),
                             port_BF=float(met["BF"])))
    d = pd.DataFrame(rows)
    g = d.groupby("scene")[["ref_ARI", "port_ARI", "ref_BF", "port_BF"]].mean().round(4)
    print(g.to_string())
    print("\nmax |dARI| = %.4f,  max |dBF| = %.4f"
          % ((d.ref_ARI - d.port_ARI).abs().max(),
             (d.ref_BF - d.port_BF).abs().max()))
    n_exact = int(((d.ref_ARI - d.port_ARI).abs() < 1e-9).sum())
    print("exact ARI match: %d/%d" % (n_exact, len(d)))
    d.to_csv(os.path.join(HERE, "results_dpc_port_check.csv"), index=False)
    print("wrote results_dpc_port_check.csv")


if __name__ == "__main__":
    main()
