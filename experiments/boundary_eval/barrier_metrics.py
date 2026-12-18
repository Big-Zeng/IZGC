"""Barrier-specific metrics for the constraint experiment (E3).

Three quantities are reported on top of the usual ARI / boundary F1 / noise:

CVR   Constraint Violation Rate, in the same currency as Table 8 of the
      manuscript: the share of unordered intra-cluster point pairs that lie on
      opposite sides of the barrier.  Defined for open barriers only.
SVR   the point-level companion, i.e. the share of clustered points whose own
      region contributes members to both sides (Table 8's "straddling").
BOR   Barrier Overlap Ratio, for the closed (areal) obstacle: the share of the
      obstacle's area that is covered by a reconstructed region.
"""

from __future__ import annotations

import numpy as np
from shapely.ops import unary_union

import metrics as MT
import regions as rg


def cvr_pairs(labels, side) -> float:
    """Share of intra-cluster point pairs separated by the barrier.

    Written for an arbitrary number of banks: a pair violates the constraint
    when its two points carry different bank labels.  For two banks this is the
    familiar 2*e*w / (n*(n-1)).
    """
    labels = np.asarray(labels)
    side = np.asarray(side)
    if not np.any(side):
        return float("nan")
    num = 0.0
    den = 0.0
    for c in np.unique(labels):
        if c < 0:
            continue
        m = labels == c
        n = int(m.sum())
        if n < 2:
            continue
        counts = np.array([int((side[m] == s).sum()) for s in np.unique(side[m])],
                          float)
        num += n * n - float((counts ** 2).sum())
        den += n * (n - 1)
    return float(num / den) if den else float("nan")


def straddle_share(labels, side, min_frac: float = 0.05) -> float:
    """Share of clustered points in a region that both sides contribute to."""
    labels = np.asarray(labels)
    side = np.asarray(side)
    if not np.any(side):
        return float("nan")
    share = np.zeros(len(labels))
    for c in np.unique(labels):
        if c < 0:
            continue
        m = labels == c
        n = int(m.sum())
        if n == 0:
            continue
        vals = np.unique(side[m])
        smallest = min(int((side[m] == v).sum()) for v in vals)
        if len(vals) > 1 and smallest >= max(2, min_frac * n):
            share[m] = 1.0
    clustered = labels >= 0
    return float(share[clustered].mean()) if clustered.any() else float("nan")


def barrier_overlap(polys, obstacle) -> tuple[float, float]:
    """(share of the obstacle covered, share of the regions inside it)."""
    if obstacle is None or obstacle.is_empty or not polys:
        return float("nan"), float("nan")
    U = unary_union([p for p in polys if not p.is_empty])
    if U.is_empty or U.area <= 0:
        return float("nan"), float("nan")
    inter = U.intersection(obstacle).area
    return float(inter / obstacle.area), float(inter / U.area)


def evaluate(scene, labels, polys, grid) -> dict:
    from sklearn.metrics import adjusted_rand_score

    out = dict(ARI=float(adjusted_rand_score(scene["y"], labels)))
    met = MT.evaluate(scene, polys, labels, grid)
    out.update(BF=met["BF"], BPrec=met["BPrec"], BRec=met["BRec"],
               IoU_pen=met["IoU_pen"], HD95=met["HD95pct"],
               noise=met["noise_frac"], k_pred=met["k_pred"])
    out["CVR"] = cvr_pairs(labels, scene["side"])
    out["SVR"] = straddle_share(labels, scene["side"])
    bor, _ = barrier_overlap(polys, scene.get("barrier_poly"))
    out["BOR"] = bor
    out["n_polys"] = len(polys)

    # dry land that ends up in no region: the standoff a zero band leaves on
    # both sides of itself, which is the cost a linear obstacle cannot absorb
    if scene.get("dry_land") is not None:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union

        land = scene["dry_land"]
        rings = [Polygon(p) if not hasattr(p, "area") else p for p in polys]
        got = unary_union(rings) if rings else land.difference(land)
        out["UCA"] = float(100.0 * (1.0 - got.intersection(land).area / land.area))
    return out
