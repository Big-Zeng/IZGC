"""D-family barrier scenes for the constraint experiment (E3, revised).

Design
------
Two properties have to hold at once, and they pull in opposite directions.

*The trunk must be narrow.*  If the water body is wide, the density dip alone
already separates the banks: the automatic zero-point mask fills the empty
cells, the field never bridges, and a constraint that is worth measuring has
nothing left to do.  The trunk is therefore 2.8 units wide, i.e. narrower than
the kernel radius, and on these scenes IZGC *without* the constraint leaves
about half of the intra-cluster pairs on opposite banks (measured, not assumed).

*The arms must be wide.*  A reconstructed region that is a hull cuts across a
concavity, so the arms are 8 units wide and 20--22 long: an alpha shape over
point labels closes their mouths and counts the water as territory, while a
level set has to detour into them.

Four families, each an areal water body with a crenellated shoreline inside the
same 800-point domain:

    reservoir  a 2.8-unit trunk with three arms into each bank
    bay        a trunk with one 20 x 18 bay and one inlet
    junction   a T-junction, three banks, one arm into each
    delta      an asymmetric dendritic trunk with five arms

The ground truth is the bank a point was drawn on -- the connected component of
the dry land -- never a clustering result.  Everything lives in the same 0-100
frame as the rest of the paper.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from scene_gen import disk, sample_in

TRUNK = 1.4             # trunk half-width: 2.8 units, narrower than the kernel
ARM = 4.0               # arm half-width: 8 units, wide enough for a hull to bridge
MIN_PART_AREA = 200.0   # a bank smaller than this is a sliver, not a region


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _jitter(X, rng):
    X = X + rng.normal(0.0, 0.12, size=X.shape)
    X[:, 0] = np.clip(X[:, 0], 0.02, 99.98)
    X[:, 1] = np.clip(X[:, 1], 0.02, 99.98)
    return X


def _land(cloud, water):
    land = cloud.difference(water)
    geoms = list(land.geoms) if hasattr(land, "geoms") else [land]
    parts = [g for g in geoms if g.geom_type == "Polygon"
             and g.area >= MIN_PART_AREA]
    if not parts:
        raise RuntimeError("no land left")
    return sorted(parts, key=lambda g: -g.area), land


def _pack(name, cloud, water, rng, n, **meta):
    parts, land = _land(cloud, water)
    X = _jitter(sample_in(land, n, rng), rng)
    side = np.full(len(X), -1, dtype=int)
    for i, poly in enumerate(parts):
        side[shapely.contains_xy(poly, X[:, 0], X[:, 1])] = i + 1
    if (side < 0).any():
        from scipy.spatial import cKDTree
        reps = np.array([[g.representative_point().x, g.representative_point().y]
                         for g in parts])
        _, idx = cKDTree(reps).query(X[side < 0])
        side[side < 0] = idx + 1
    return dict(name=name, family="D3", X=X, y=side.copy(), polys=parts,
                k=len(parts),
                counts=[int((side == i + 1).sum()) for i in range(len(parts))],
                side=side, band=water, barrier_band=water,
                barrier_poly=water, **meta)


def _channel(pts, half_width=TRUNK) -> Polygon:
    return LineString(pts).buffer(half_width, cap_style=2, join_style=2)


def _arm(x0, y0, x1, y1, half=ARM) -> Polygon:
    return _channel([(x0, y0), (x1, y1)], half).buffer(0)


# --------------------------------------------------------------------------- #
# D3.1  dendritic reservoir
# --------------------------------------------------------------------------- #
def scene_reservoir(rng, n: int = 800) -> dict:
    cloud = disk(50.0, 50.0, 39.0)
    spine = _channel([(50.0, -8.0), (50.0, 108.0)])
    arms = []
    for yc in (30.0, 50.0, 70.0):
        arms.append(_arm(28.0, yc, 50.0, yc))
        arms.append(_arm(50.0, yc, 72.0, yc))
    water = unary_union([spine] + arms).buffer(0)
    return _pack("reservoir", cloud, water, rng, n,
                 barrier=water, barrier_kind="areal", gap=0.0,
                 water_area=float(water.area))


# --------------------------------------------------------------------------- #
# D3.2  trunk with a large bay and one inlet
# --------------------------------------------------------------------------- #
def scene_bay(rng, n: int = 800) -> dict:
    cloud = disk(50.0, 50.0, 39.0)
    spine = _channel([(48.0, -8.0), (48.0, 108.0)])
    bay = box(48.0, 52.0, 68.0, 70.0)          # 20 x 18 bay into the east bank
    arm = _arm(48.0, 26.0, 30.0, 26.0)         # one inlet into the west bank
    water = unary_union([spine, bay, arm]).buffer(0)
    return _pack("bay", cloud, water, rng, n,
                 barrier=water, barrier_kind="areal", gap=0.0,
                 water_area=float(water.area))


# --------------------------------------------------------------------------- #
# D3.3  T-junction: three banks
# --------------------------------------------------------------------------- #
def scene_junction(rng, n: int = 800) -> dict:
    cloud = disk(50.0, 50.0, 39.0)
    cross = _channel([(-8.0, 50.0), (108.0, 50.0)])
    stem = _channel([(50.0, 108.0), (50.0, 50.0)])
    arms = [_arm(40.0, 50.0, 40.0, 26.0),               # into the south bank
            _arm(50.0, 72.0, 28.0, 72.0),               # into the north-west bank
            _arm(50.0, 72.0, 72.0, 72.0)]               # into the north-east bank
    water = unary_union([cross, stem] + arms).buffer(0)
    return _pack("junction", cloud, water, rng, n,
                 barrier=water, barrier_kind="areal", gap=0.0,
                 water_area=float(water.area))


# --------------------------------------------------------------------------- #
# D3.4  asymmetric dendritic: five arms of unequal reach
# --------------------------------------------------------------------------- #
def scene_delta(rng, n: int = 800) -> dict:
    cloud = disk(50.0, 50.0, 39.0)
    spine = _channel([(50.0, -8.0), (50.0, 108.0)])
    arms = [_arm(26.0, 24.0, 50.0, 24.0),
            _arm(50.0, 40.0, 74.0, 40.0),
            _arm(30.0, 58.0, 50.0, 58.0),
            _arm(50.0, 74.0, 66.0, 74.0),
            _arm(34.0, 88.0, 50.0, 88.0)]
    water = unary_union([spine] + arms).buffer(0)
    return _pack("delta", cloud, water, rng, n,
                 barrier=water, barrier_kind="areal", gap=0.0,
                 water_area=float(water.area))


SCENES = [
    ("reservoir", scene_reservoir),
    ("bay", scene_bay),
    ("junction", scene_junction),
    ("delta", scene_delta),
]
SCENE_NAMES = [s[0] for s in SCENES]
FAMILY_LABEL = {"reservoir": "Dendritic", "bay": "Bay",
                "junction": "Junction", "delta": "Delta"}


# --------------------------------------------------------------------------- #
# limit case: a trunk with a passable opening (not in the table)
# --------------------------------------------------------------------------- #
def scene_gap(rng, n: int = 800, half_gap: float = 6.0) -> dict:
    """A trunk interrupted by a twelve-unit opening.

    Included to bound the claim, not to support it: an obstacle that can be
    walked around is a detour, not a barrier, and neither method is expected to
    keep the banks apart.  The label is still the side of the centreline, so the
    crossing rate measures how far the claim reaches.
    """
    cloud = disk(50.0, 50.0, 39.0)
    lo, hi = 50.0 - half_gap, 50.0 + half_gap
    upper = _channel([(50.0, -8.0), (50.0, lo)])
    lower = _channel([(50.0, hi), (50.0, 108.0)])
    arms = [_arm(28.0, 26.0, 50.0, 26.0), _arm(50.0, 74.0, 72.0, 74.0)]
    water = unary_union([upper, lower] + arms).buffer(0)
    s = _pack("gap", cloud, water, rng, n,
              barrier=water, barrier_kind="open", gap=2.0 * half_gap,
              water_area=float(water.area))
    s["side"] = np.where(s["X"][:, 0] < 50.0, -1, 1)
    s["y"] = np.where(s["side"] < 0, 1, 2)
    s["k"] = 2
    return s


EXTRA = {"gap": scene_gap}


def build_any(name: str, seed: int) -> dict:
    """Build a scene from SCENES or from EXTRA (the limit case)."""
    if name in EXTRA:
        s = EXTRA[name](np.random.default_rng(seed))
        s["seed"] = seed
        s["h"] = TRUNK
        return s
    return build(name, seed)


def build(name: str, seed: int, h: float | None = None) -> dict:
    """Build a scene.  `h` is accepted for API compatibility and ignored:
    the obstacle geometry is fixed in scene units, not tied to Delta_g."""
    rng = np.random.default_rng(seed)
    for key, fn in SCENES:
        if key == name:
            s = fn(rng)
            s["seed"] = seed
            s["h"] = float(TRUNK if h is None else h)
            return s
    raise KeyError(name)


def barrier_zero_points(scene: dict, step: float) -> list[tuple[float, float]]:
    """Lattice of zero-valued samples filling the water polygon."""
    band = scene["band"]
    minx, miny, maxx, maxy = band.bounds
    nx = max(2, int(np.ceil((maxx - minx) / step)) + 1)
    ny = max(2, int(np.ceil((maxy - miny) / step)) + 1)
    xs = np.linspace(minx, maxx, nx)
    ys = np.linspace(miny, maxy, ny)
    gx, gy = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(band, gx, gy)
    return list(zip(gx[inside].tolist(), gy[inside].tolist()))


def manifest() -> list[dict]:
    rows = []
    for nm in SCENE_NAMES:
        s = build(nm, 0)
        rows.append(dict(scene=nm, family=FAMILY_LABEL[nm], k=s["k"],
                         n=len(s["X"]), counts=s["counts"],
                         water_area=round(float(s["band"].area), 1)))
    return rows


if __name__ == "__main__":
    for r in manifest():
        print(r)
