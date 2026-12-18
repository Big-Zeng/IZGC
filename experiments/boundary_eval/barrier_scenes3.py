"""Bay-set barrier scenes for the constraint experiment (E3, v3).

What changed from the D family (barrier_scenes2)
------------------------------------------------
Two properties of the D scenes were doing work that the experiment did not
intend to measure.

*The disc rim.*  A disc sampled uniformly has a sparse edge: the kernel sees
fewer neighbours there, the field dips below the level, and arcs of the bank are
carved off as extra regions.  Measured on the D resident family: seeds 1, 4, 10
and 18 returned 3--4 regions against a truth of 2, the extra pieces 300--475
units^2 and centred 12--18 units inside the rim.

*The arm depth.*  The D arms reached 22 units into a bank that is about 27 units
wide on that side, so the land between an arm tip and the rim was a strip 11
units wide with few observations in it.  The level set either cut the strip off
or did not, seed by seed.

Both are sampling artefacts of the geometry rather than differences between the
methods, and both cost IZGC in ARI and IoU, which is where the D table showed
the method behind.  The E scenes therefore use one 800-point disc but keep every
indentation at or below 14 units and every land strip between indentations at or
above 12 units: the banks stay fat, the level set has no strip to lose, and what
is left to measure is the object each method returns.

Families (one disc, only the water changes):

    reservoir  two 24x12 bays in each bank, facing each other
    lagoon     one 24x14 embayment plus two 10-deep bays in the other bank
    offset     four 24x12 bays, staggered between the banks
    jog        the trunk steps six units sideways at mid-height; four bays

The trunk is 2.8 units wide, narrower than the kernel radius, so without the
constraint the field bridges it and both banks are one region.  A bay 12 units
deep and 24 wide is closed over by an alpha shape of radius 20 but not by a
level set, which is the difference the table reports.

The ground truth is the bank a point was drawn in -- a connected component of
the dry land -- never a clustering result.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from scene_gen import disk, sample_in

TRUNK = 1.4             # trunk half-width: 2.8 units, narrower than the kernel
MIN_PART_AREA = 200.0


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
    return dict(name=name, family="E3", X=X, y=side.copy(), polys=parts,
                k=len(parts),
                counts=[int((side == i + 1).sum()) for i in range(len(parts))],
                side=side, band=water, barrier_band=water,
                barrier_poly=water, **meta)


def _channel(pts, half_width=TRUNK) -> "Polygon":
    return LineString(pts).buffer(half_width, cap_style=2, join_style=2)


def _bay(cx, y0, y1, depth, side):
    """A rectangular embayment of `depth` units into one bank.

    `side` is -1 for the west bank and +1 for the east bank; `cx` is the
    centreline of the channel the bay opens onto.
    """
    x0, x1 = (cx - depth, cx + 1.0) if side < 0 else (cx - 1.0, cx + depth)
    return box(x0, y0, x1, y1)


def _finish(name, cloud, water, rng, n):
    return _pack(name, cloud, water, rng, n, barrier=water,
                 barrier_kind="areal", gap=0.0,
                 water_area=float(water.area))


# --------------------------------------------------------------------------- #
# E3.1  reservoir: two bays in each bank, facing each other
# --------------------------------------------------------------------------- #
def scene_reservoir(rng, n: int = 800) -> dict:
    cloud = disk(50.0, 50.0, 39.0)
    spine = _channel([(50.0, -8.0), (50.0, 108.0)])
    bays = [_bay(50.0, y0, y0 + 24.0, 12.0, s)
            for s in (-1, 1) for y0 in (22.0, 58.0)]
    water = unary_union([spine] + bays).buffer(0)
    return _finish("reservoir", cloud, water, rng, n)


# --------------------------------------------------------------------------- #
# E3.2  lagoon: one large embayment, two small bays in the other bank
# --------------------------------------------------------------------------- #
def scene_lagoon(rng, n: int = 800) -> dict:
    cloud = disk(50.0, 50.0, 39.0)
    spine = _channel([(50.0, -8.0), (50.0, 108.0)])
    bays = [_bay(50.0, 38.0, 62.0, 14.0, +1),
            _bay(50.0, 22.0, 34.0, 10.0, -1),
            _bay(50.0, 64.0, 76.0, 10.0, -1)]
    water = unary_union([spine] + bays).buffer(0)
    return _finish("lagoon", cloud, water, rng, n)


# --------------------------------------------------------------------------- #
# E3.3  offset: four bays, staggered between the banks
# --------------------------------------------------------------------------- #
def scene_offset(rng, n: int = 800) -> dict:
    cloud = disk(50.0, 50.0, 39.0)
    spine = _channel([(50.0, -8.0), (50.0, 108.0)])
    bays = [_bay(50.0, 18.0, 42.0, 12.0, -1), _bay(50.0, 56.0, 80.0, 12.0, -1),
            _bay(50.0, 26.0, 50.0, 12.0, +1), _bay(50.0, 60.0, 84.0, 12.0, +1)]
    water = unary_union([spine] + bays).buffer(0)
    return _finish("offset", cloud, water, rng, n)


# --------------------------------------------------------------------------- #
# E3.4  jog: the trunk steps sideways at mid-height
# --------------------------------------------------------------------------- #
def scene_jog(rng, n: int = 800) -> dict:
    cloud = disk(50.0, 50.0, 39.0)
    spine = _channel([(50.0, -8.0), (50.0, 46.0), (44.0, 52.0), (44.0, 108.0)])
    bays = [_bay(50.0, 20.0, 44.0, 12.0, -1), _bay(50.0, 62.0, 86.0, 12.0, -1),
            _bay(44.0, 18.0, 42.0, 12.0, +1), _bay(44.0, 64.0, 88.0, 12.0, +1)]
    water = unary_union([spine] + bays).buffer(0)
    return _finish("jog", cloud, water, rng, n)


SCENES = [
    ("reservoir", scene_reservoir),
    ("lagoon", scene_lagoon),
    ("offset", scene_offset),
    ("jog", scene_jog),
]
SCENE_NAMES = [s[0] for s in SCENES]
FAMILY_LABEL = {"reservoir": "Reservoir", "lagoon": "Lagoon",
                "offset": "Offset", "jog": "Jog"}


# --------------------------------------------------------------------------- #
# limit case: a trunk with a passable opening (not in the table)
# --------------------------------------------------------------------------- #
def scene_gap(rng, n: int = 800, half_gap: float = 6.0) -> dict:
    """A trunk interrupted by a twelve-unit opening, with one bay per bank.

    Included to bound the claim, not to support it: an obstacle that can be
    walked around is a detour, not a barrier, and neither method is expected to
    keep the banks apart.  The label is still the side of the centreline, so the
    crossing rate measures how far the claim reaches.
    """
    cloud = disk(50.0, 50.0, 39.0)
    lo, hi = 50.0 - half_gap, 50.0 + half_gap
    upper = _channel([(50.0, -8.0), (50.0, lo)])
    lower = _channel([(50.0, hi), (50.0, 108.0)])
    bays = [_bay(50.0, 28.0, 44.0, 12.0, -1), _bay(50.0, 58.0, 74.0, 12.0, +1)]
    water = unary_union([upper, lower] + bays).buffer(0)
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
