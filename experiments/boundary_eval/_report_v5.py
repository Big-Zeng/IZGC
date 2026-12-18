"""Summary and paired tests for the four obstacle classes (E3, v5)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import barrier_scenes5 as BS5

MAIN = "results_barrier_v5_main.csv"
df = pd.read_csv(MAIN)
scenes = BS5.SCENE_NAMES
lab = BS5.FAMILY_LABEL

print("rows", len(df), "methods", sorted(df["method"].unique()))
print()
head = f"{'method':14s} " + " ".join(f"{lab[s]:>9s}" for s in scenes) + \
       f" {'BOR':>6s} {'ARI':>6s} {'BF':>6s} {'IoU':>6s} {'HD95':>6s} {'noise':>6s} {'k':>5s} {'s':>5s}"
print(head)
for m in ("IZGC", "IZGC+barrier", "OD-DBSCAN"):
    g = df[df["method"] == m]
    if not len(g):
        continue
    cells = " ".join(f"{100 * g[g['scene'] == s]['CVR'].mean():9.1f}" for s in scenes)
    print(f"{m:14s} {cells} {100 * g['BOR'].mean():6.1f} {g['ARI'].mean():6.3f} "
          f"{g['BF'].mean():6.3f} {g['IoU_pen'].mean():6.3f} {g['HD95'].mean():6.2f} "
          f"{100 * g['noise'].mean():6.2f} {g['k_pred'].mean():5.1f} {g['cluster_s'].mean():5.2f}")
print()

print("per family")
print(f"{'scene':10s} {'method':14s} {'CVR':>6s} {'BOR':>6s} {'ARI':>6s} {'BF':>6s} {'IoU':>6s} {'HD95':>6s} {'k':>5s}")
for s in scenes:
    for m in ("IZGC", "IZGC+barrier", "OD-DBSCAN"):
        g = df[(df["scene"] == s) & (df["method"] == m)]
        if not len(g):
            continue
        print(f"{s:10s} {m:14s} {100 * g['CVR'].mean():6.1f} {100 * g['BOR'].mean():6.1f} "
              f"{g['ARI'].mean():6.3f} {g['BF'].mean():6.3f} {g['IoU_pen'].mean():6.3f} "
              f"{g['HD95'].mean():6.2f} {g['k_pred'].mean():5.1f}")
print()

a = df[df["method"] == "IZGC+barrier"].set_index(["scene", "seed"])
b = df[df["method"] == "OD-DBSCAN"].set_index(["scene", "seed"])
idx = a.index.intersection(b.index)
print("paired blocks", len(idx))
for met, higher in (("CVR", False), ("BOR", False), ("UCA", False), ("ARI", True),
                    ("BF", True), ("IoU_pen", True), ("HD95", False)):
    d = a.loc[idx, met].to_numpy() - b.loc[idx, met].to_numpy()
    nz = d[np.abs(d) > 1e-12]
    p = wilcoxon(nz).pvalue if len(nz) >= 5 else float("nan")
    better = int((d > 1e-12).sum()) if higher else int((d < -1e-12).sum())
    worse = int((d < -1e-12).sum()) if higher else int((d > 1e-12).sum())
    print(f"{met:8s} IZGC better {better:2d} worse {worse:2d} tie {len(idx) - better - worse:2d} "
          f"median {np.median(nz):+.4f} p={p:.3g}")

print()
for sc in scenes:
    ia = a.loc[sc]
    ib = b.loc[sc]
    blocks = ia.index.intersection(ib.index)
    line = [f"{lab[sc]:8s} n={len(blocks)}"]
    for met, higher in (("BOR", False), ("HD95", False), ("BF", True), ("ARI", True)):
        d = ia.loc[blocks, met].to_numpy() - ib.loc[blocks, met].to_numpy()
        nz = d[np.abs(d) > 1e-12]
        p = wilcoxon(nz).pvalue if len(nz) >= 5 else float("nan")
        better = int((d > 1e-12).sum()) if higher else int((d < -1e-12).sum())
        line.append(f"{met} {better}:{len(blocks) - better}+p={p:.1e}")
    print("  ".join(line))

print()
print("tuned parameters")
raw = json.load(open("params_barrier_v5.json", encoding="utf-8"))
for k in sorted(raw):
    v = raw[k]["val_ARI"]
    print(f"  {k:22s} {raw[k]['params']}  val ARI={v}")
