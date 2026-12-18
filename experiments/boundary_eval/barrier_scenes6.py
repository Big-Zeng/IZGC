"""The same four obstacle classes, made hard enough that labels stop being trivial.

Why a sixth edition
-------------------
In v5 the four classes all reach ARI 0.89-1.00, on both methods.  The reason is
geometric and it is not a property of the methods: a band six units wide, on a
cloud whose nearest-neighbour distance is 1.2, is an empty strip that any
density method resolves without knowing what the obstacle is.  The crossing rate
of the blind control falls to 0.1-0.3 per cent, so the constraint has nothing
left to do, and the comparison degenerates into a comparison of boundary rules.

v6 keeps the four classes and the normalisation of v5, and adds three
conditions that every field survey has and that the v5 scenes did not:

*Measurement error.*  A coordinate is an address, not a location.  Each sampled
point keeps the class of the dry land it was drawn in -- that is its true
membership -- and is then displaced by a Gaussian with sigma = 0.6 units before
it is observed.  Points near a shoreline therefore land in the water or on the
other bank while remaining, in truth, on their own side.  The obstacle is
narrowed to 2.5 units at the same time, so the displacement is comparable to the
band and the ambiguity is real rather than nominal.

*Unequal density.*  Banks do not hold the same number of observations.  Each
class is sampled with a fixed weight per part (1.0, 2.2, 1.4 by part index), and
inside every part with a linear ramp from 0.25 to 1.0 across the domain, so a
cluster has a dense core and a sparse rim.  This is what makes a single global
eps or grid step cost something.

*Sporadic observations.*  A fraction of the points (4 per cent) is drawn
uniformly over the dry land and belongs to no class: they are the isolated
records a regional dataset always carries, and both methods are expected to mark
them as noise.

Nothing else changes: same 800 points, same dry-land area (4,775 square units),
same zero lattice along the obstacle (Delta_b = 0.17), same grid step when the
comparison is run.

The scene is a *harder* one in the sense that the truth is no longer recoverable
from geometry alone -- a point three units inside the channel may truly belong to
either bank -- so a method that ignores the obstacle or that trusts the
coordinates blindly loses ARI, and the two things the paper compares (labels and
regions) separate instead of saturating.
"""

from __future__ import annotations

import numpy as np
import shapely
from scipy.spatial import cKDTree

import barrier_scenes4 as BS4
import barrier_scenes5 as BS5
from scene_gen import sample_in

SCENE_NAMES = BS5.SCENE_NAMES
FAMILY_LABEL = BS5.FAMILY_LABEL
K_TRUE = BS4.K_TRUE
REF_AREA = BS5.REF_AREA

HARD = dict(
    half=1.25,        # obstacle half-width: a 2.5-unit band
    jitter=0.60,      # displacement between truth and observation
    weights=(1.0, 2.2, 1.4),
    ramp=(0.25, 1.0),  # acceptance at the sparse and the dense end of a part
    noise=0.04,       # share of points belonging to no class
    n=800,
)


def _ramp_density(poly, lo, hi):
    """Acceptance rising linearly across the part, so a core and a rim coexist."""
    minx, _, maxx, _ = poly.bounds
    span = max(maxx - minx, 1e-9)

    def density(x, y):
        return lo + (hi - lo) * np.clip((x - minx) / span, 0.0, 1.0)

    return density


def _sample(s, rng, cfg):
    """Draw the observations: weighted parts, ramped interior, displaced, noisy."""
    parts = list(s["polys"])
    w = np.asarray(cfg["weights"][: len(parts)], dtype=float)
    share = np.asarray([p.area for p in parts]) * w
    share = share / share.sum()
    n_all = int(cfg["n"])
    n_noise = int(round(cfg["noise"] * n_all))
    n_class = n_all - n_noise
    counts = np.maximum(4, np.round(share * n_class).astype(int))
    counts[-1] += n_class - counts.sum()

    X, y = [], []
    for i, (poly, cnt) in enumerate(zip(parts, counts)):
        pts = sample_in(poly, int(cnt), rng,
                        density=_ramp_density(poly, *cfg["ramp"]))
        X.append(pts)
        y.append(np.full(len(pts), i + 1, dtype=int))
    X = np.vstack(X).astype(float)
    y = np.concatenate(y)

    # displacement: the truth is where the point was drawn, the observation is
    # where the coordinate says it is.  A record cannot fall inside a water body
    # -- there are no observations there in the first place -- so a displacement
    # that lands in the band is redrawn from the same class.  Without this the
    # two per cent of points that cross into the channel are scored as label
    # errors on both sides, which is a property of the generator, not of the
    # methods.
    X = X + rng.normal(0.0, cfg["jitter"], size=X.shape)
    X[:, 0] = np.clip(X[:, 0], 0.02, 99.98)
    X[:, 1] = np.clip(X[:, 1], 0.02, 99.98)

    if cfg.get("land_lock", True) and cfg["jitter"] > 0:
        band = s["band"]
        for _ in range(40):
            wet = shapely.contains_xy(band, X[:, 0], X[:, 1])
            if not wet.any():
                break
            for j in np.flatnonzero(wet):
                src = parts[y[j] - 1] if y[j] > 0 else s["dry_land"]
                X[j] = sample_in(src, 1, rng)[0]
        else:
            wet = shapely.contains_xy(band, X[:, 0], X[:, 1])
            if wet.any():                       # give up and drop the stragglers
                keep = ~wet
                X, y = X[keep], y[keep]

    if n_noise:
        land = s["dry_land"]
        iso = sample_in(land, n_noise, rng)
        X = np.vstack([X, iso])
        y = np.concatenate([y, np.full(len(iso), -1, dtype=int)])
    return X, y


def build(name: str, seed: int, cfg: dict | None = None) -> dict:
    cfg = dict(HARD, **(cfg or {}))
    keep = (BS4.ROAD_HALF, BS4.RIVER_HALF)
    try:
        BS4.ROAD_HALF = float(cfg["half"])
        BS4.RIVER_HALF = float(cfg["half"])
        s = BS4.build(name, seed)
    finally:
        BS4.ROAD_HALF, BS4.RIVER_HALF = keep
    s = BS5._normalise(s)

    rng = np.random.default_rng(seed * 1000 + 17)
    X, y = _sample(s, rng, cfg)
    s["X"] = X
    s["y"] = y
    s["side"] = y.copy()
    s["counts"] = [int((y == i + 1).sum()) for i in range(len(s["polys"]))]
    s["n_noise"] = int((y < 0).sum())
    s["cfg"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    s["band_half"] = float(cfg["half"]) * float(s.get("scale", 1.0))
    s["nn"] = float(np.mean(cKDTree(X).query(X, k=2)[0][:, 1]))
    return s


def manifest(cfg: dict | None = None) -> list[dict]:
    rows = []
    for nm in SCENE_NAMES:
        s = build(nm, 0, cfg)
        rows.append(dict(
            scene=nm, k=len(s["polys"]), n=len(s["X"]), noise=s["n_noise"],
            band_half=round(s["band_half"], 2),
            water=round(float(s["band"].area), 1),
            zeros=len(BS5.barrier_zero_points(s, BS5.DB_FIXED)),
            nn=round(s["nn"], 2), counts=s["counts"]))
    return rows


if __name__ == "__main__":
    for r in manifest():
        print(r)
