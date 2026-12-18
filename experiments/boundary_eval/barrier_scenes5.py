"""Four obstacle classes, density-normalised (E3, fifth edition).

Two changes from v4, both requested by the analysis rather than by the method.

*The zero lattice is fixed.*  In v4 the zero spacing was r_b * Delta_g, so a
sweep over Delta_g moved the barrier itself as well as the density grid, and the
two effects could not be separated.  Here the spacing is a constant,
DB_FIXED = 0.17 units, for every case and every Delta_g: the same zeros are fed
to every run of the sweep, and the grid step is the only quantity that varies.
The ratio r_b = DB_FIXED / Delta_g therefore drifts from 0.17 to 0.04 across the
1-4 sweep, which is inside the range where v3 found the barrier saturated.

*The cases are normalised.*  The four cases carry the same 800 points but
different amounts of water (612 to 1477 square units), so their dry-land areas
differ by 20% and the same Delta_g is a finer grid on one case than on another.
Each scene is scaled about the domain centre until its dry land has the area of
the reference disc, which equalises the point density: the mean nearest-neighbour
distance is then the same in all four, and one Delta_g means one resolution
everywhere.  The scale factors are close to 1 (1.04-1.15), so the geometry --
six-unit carriageways, a fifteen-unit bay -- keeps its proportions.

Everything else, including the scene geometry, is inherited from barrier_scenes4.
"""

from __future__ import annotations

import numpy as np
from shapely.affinity import scale as _scale
from shapely.geometry import LineString

import barrier_scenes4 as BS4
from barrier_scenes4 import (K_TRUE, N_POINTS, RIVER_HALF, ROAD_HALF,  # noqa: F401
                             SCENES as _SCENES4, barrier_zero_points,
                             scene_bridge, scene_lake, scene_roads, scene_river)

REF_AREA = float(BS4.DISC.area)     # dry-land area of the reference disc
DB_FIXED = 0.17                     # zero spacing, constant across the sweep
ORIGIN = (50.0, 50.0)

SCENE_NAMES = ["roads", "river", "lake", "bridge"]
FAMILY_LABEL = {"roads": "Roads", "river": "River", "lake": "Lake",
                "bridge": "Bridge"}


def _nn_distance(X: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    d, _ = cKDTree(X).query(X, k=2)
    return float(d[:, 1].mean())


def _normalise(s: dict, ref: float = REF_AREA) -> dict:
    """Scale the scene about the centre until its dry land has area `ref`."""
    land = s["dry_land"].area
    k = float(np.sqrt(ref / land))
    s["nn_before"] = _nn_distance(s["X"])
    s["scale"] = k
    s["land_area"] = float(land)
    if abs(k - 1.0) < 1e-9:
        s["nn_after"] = s["nn_before"]
        return s

    s["X"] = (s["X"] - np.asarray(ORIGIN)) * k + np.asarray(ORIGIN)
    for key in ("band", "barrier_band", "barrier_poly", "dry_land"):
        if s.get(key) is not None:
            s[key] = _scale(s[key], xfact=k, yfact=k, origin=ORIGIN)
    # the ground-truth polygons are scored against, so they scale with the
    # points; leaving them at the pre-normalisation size would compare a 1.043x
    # point cloud with a 1.0x truth and depress BF by construction
    s["polys"] = [_scale(p, xfact=k, yfact=k, origin=ORIGIN) for p in s["polys"]]
    if "skeleton" in s:
        moved = []
        for line in s["skeleton"]:
            coords = [((x - ORIGIN[0]) * k + ORIGIN[0],
                       (y - ORIGIN[1]) * k + ORIGIN[1]) for x, y in line.coords]
            moved.append(LineString(coords))
        s["skeleton"] = moved
    s["h"] = float(s.get("h", RIVER_HALF)) * k
    s["water_area"] = float(s["band"].area)
    s["nn_after"] = _nn_distance(s["X"])
    return s


def build(name: str, seed: int, h: float | None = None) -> dict:
    s = BS4.build(name, seed, h=h)
    return _normalise(s)


def build_raw(name: str, seed: int, h: float | None = None) -> dict:
    """Un-normalised scene, for the before/after table only."""
    return BS4.build(name, seed, h=h)


def manifest() -> list[dict]:
    rows = []
    for nm in SCENE_NAMES:
        raw = build_raw(nm, 0)
        s = build(nm, 0)
        # the zeros are laid on the normalised geometry, at the fixed spacing
        rows.append(dict(
            scene=nm, k_true=K_TRUE[nm], scale=round(s["scale"], 3),
            land_raw=round(float(raw["dry_land"].area), 1),
            land_norm=round(float(s["dry_land"].area), 1),
            nn_raw=round(raw and _nn_distance(raw["X"]), 2),
            nn_norm=round(s["nn_after"], 2),
            water=round(float(s["band"].area), 1),
            zeros=len(barrier_zero_points(s, DB_FIXED))))
    return rows


if __name__ == "__main__":
    for r in manifest():
        print(r)
