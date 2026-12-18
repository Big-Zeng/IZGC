"""Band-width sensitivity: h / Delta_g in {0.5, 0.75, 1, 1.5}."""
import json, multiprocessing as mp
import numpy as np, pandas as pd
import adapters as ad, barrier_metrics as bm, barrier_scenes as BS
from sklearn.metrics import adjusted_rand_score as ari

P = json.load(open("params_barrier.json", encoding="utf-8"))
RB = 0.1


def job(t):
    sc, sd, hf = t
    p = dict(P[f"{sc}|IZGC+barrier"]["params"])
    dg = float(p["grid_size"])
    s = BS.build(sc, sd, h=hf * dg)
    man = BS.barrier_zero_points(s, RB * dg)
    lab, pol = ad.run_izgc(s["X"], s["k"], p, manual_points=man, polygonise=False)
    return dict(scene=sc, seed=sd, hf=hf, CVR=bm.cvr_pairs(lab, s["side"]),
                ARI=ari(s["y"], lab))


if __name__ == "__main__":
    tasks = [(sc, sd, hf) for sc in BS.SCENE_NAMES for sd in range(10)
             for hf in (0.5, 0.75, 1.0, 1.5)]
    with mp.Pool(8) as pool:
        rows = pool.map(job, tasks)
    df = pd.DataFrame(rows)
    df.to_csv("results_barrier_band.csv", index=False)
    out = df.pivot_table(index="hf", columns="scene", values="CVR", aggfunc="mean") * 100
    print(out.round(1).to_string())
    print(df.pivot_table(index="hf", columns="scene", values="ARI", aggfunc="mean").round(3).to_string())
