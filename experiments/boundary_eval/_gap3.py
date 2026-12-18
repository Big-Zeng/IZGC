"""Limit case: the trunk with a twelve-unit opening (not part of the table)."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes3 as BS3            # noqa: E402

BE.BS = BS3
def _build_any(name, seed, h=None):
    return BS3.build_any(name, seed)


BS3.build = _build_any   # allow the limit case through the shared runner

P_IZ = dict(grid_size=1.7, R=30.0, min_size=5, buffer=0)
P_OD = dict(eps=6.0, min_samples=2)

rows = []
for seed in range(5):
    for m, p in (("IZGC+barrier", P_IZ), ("OD-DBSCAN", P_OD)):
        rows.append(BE.run_one("gap", seed, m, p, 0.1))
df = pd.DataFrame(rows)
print(df[["seed", "method", "CVR", "BOR", "ARI", "BF", "HD95", "k_pred"]].round(3).to_string(index=False))
print()
print(df.groupby("method")[["CVR", "BOR", "ARI", "BF", "HD95"]].mean().round(3).to_string())
df.to_csv("results_barrier_v3_gap.csv", index=False)
