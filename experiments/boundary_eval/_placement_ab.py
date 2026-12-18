"""Fill vs along-obstacle zero placement, same scenes, same step, 20 seeds."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_scenes3 as BS3            # noqa: E402
import barrier_scenes4 as BS4            # noqa: E402

BE.BS = BS4
BE.H_FACTOR = 1.0

RING = BS4.barrier_zero_points
FILL = BS3.barrier_zero_points

P = dict(grid_size=1.7, R=30.0, min_size=5, buffer=0)
rows = []
for sc in ("river", "roads"):
    for tag, fn in (("ring", RING), ("fill", FILL)):
        BS4.barrier_zero_points = fn
        for sd in range(20):
            r = BE.run_one(sc, sd, "IZGC+barrier", P, 0.1)
            rows.append(dict(scene=sc, placement=tag, seed=sd, **{
                k: r[k] for k in ("CVR", "BOR", "UCA", "ARI", "BF", "HD95",
                                  "k_pred", "n_barrier", "cluster_s")}))

df = pd.DataFrame(rows)
BS4.barrier_zero_points = RING
df.to_csv("results_barrier_v4_placement.csv", index=False)
print(df.groupby(["scene", "placement"])[
    ["n_barrier", "BOR", "UCA", "ARI", "BF", "HD95", "k_pred", "cluster_s"]
].mean().round(3).to_string())
