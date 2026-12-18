"""Controlled geographic-barrier scenes for the constraint experiment (E3).

Four families, each with an analytic barrier and a ground truth that respects
it by construction (the label of a point is the side it was drawn on, never a
clustering result):

    wall    linear barrier : a straight wall through one cloud
    river   curvilinear    : a meandering channel through one cloud
    canal   areal          : a water body of finite width with a lake bulge
    gate    barrier with a passage : a wall interrupted by one opening

The barrier is a place where no observation can be: every scene samples its
points from the support *minus* the barrier band, so the two banks meet the
barrier edge.  This is the semantically correct setting (a river bed, a road
carriageway or a fenced zone carries no clients) and the hard one for a
density method, because a 2.4-unit empty band is narrower than the kernel
radius and the interpolated field bridges it unless the band is filled with
zeros.

`gate` is where the separation is expected to fail, and it is included to
bound the claim rather than to support it.

Everything lives in the same 0-100 frame as the boundary scenes, so the
published parameter ranges apply without rescaling.

Barrier sampling
----------------
A single chain of zero-valued samples does not survive the interpolation: it
has no width, so the triangulation bridges it between consecutive samples and
the grid never resolves the dip.  The barrier is therefore represented as a
*band* of half-width `h` filled with zeros on a lattice of spacing `step`.
The sensitivity experiment varies the two ratios r_b = step / Delta_g and
h / Delta_g.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.ops import split, unary_union

from scene_gen import disk, sample_in

DOMAIN = box(0.0, 0.0, 100.0, 100.0)


def _ellipse(cx: float, cy: float, a: float, b: float, n: int = 240) -> Polygon:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return Polygon(np.c_[cx + a * np.cos(t), cy + b * np.sin(t)])


def river_x(y):
    """Centreline of the meandering channel, as a function of y."""
    return 50.0 + 9.0 * np.sin(2.0 * np.pi * np.asarray(y) / 100.0)


def _jitter(X, rng):
    """Break the sampler's lattice; 0.15 units is far below the 1.5 tolerance."""
    X = X + rng.normal(0.0, 0.15, size=X.shape)
    X[:, 0] = np.clip(X[:, 0], 0.02, 99.98)
    X[:, 1] = np.clip(X[:, 1], 0.02, 99.98)
    return X


def _finish(name, X, y, polys, side, band, rng, **meta):
    return dict(name=name, family="D", X=X, y=y, polys=polys, k=len(polys),
                counts=[int((y == i).sum()) for i in range(1, len(polys) + 1)],
                side=side, band=band, barrier_band=band,
                barrier_poly=(band if isinstance(band, Polygon) else None),
                **meta)


def _band_of(geom, h: float) -> Polygon:
    if isinstance(geom, Polygon):
        return geom
    return geom.buffer(h, cap_style=2, join_style=2)


def _banks(cloud, cut):
    """Split a support polygon into two banks along the cutting line."""
    parts = [g for g in split(cloud, cut).geoms if g.geom_type == "Polygon"]
    if len(parts) != 2:
        raise RuntimeError(f"cut produced {len(parts)} parts")
    return sorted(parts, key=lambda g: g.centroid.x)


CLOUD = (50.0, 50.0, 17.0, 35.0)
WALL = LineString([(50.0, -12.0), (50.0, 112.0)])


def _sine_cut():
    ys = np.linspace(-12.0, 112.0, 160)
    return LineString(np.c_[river_x(ys), ys])


# --------------------------------------------------------------------------- #
# D1  linear barrier
# --------------------------------------------------------------------------- #
def scene_wall(rng, n: int = 640, h: float = 1.2) -> dict:
    cloud = _ellipse(*CLOUD)
    band = _band_of(WALL, h)
    X = _jitter(sample_in(cloud, n, rng), rng)
    side = np.where(X[:, 0] < 50.0, -1, 1)
    lab = np.where(side < 0, 1, 2)
    return _finish("wall", X, lab, _banks(cloud, WALL), side, band, rng,
                   barrier=WALL, barrier_kind="open", gap=0.0)


# --------------------------------------------------------------------------- #
# D2  curvilinear barrier
# --------------------------------------------------------------------------- #
def scene_river(rng, n: int = 640, h: float = 1.2) -> dict:
    cloud = _ellipse(*CLOUD)
    cut = _sine_cut()
    band = _band_of(cut, h)
    X = _jitter(sample_in(cloud, n, rng), rng)
    side = np.where(X[:, 0] < river_x(X[:, 1]), -1, 1)
    lab = np.where(side < 0, 1, 2)
    return _finish("river", X, lab, _banks(cloud, cut), side, band, rng,
                   barrier=cut, barrier_kind="open", gap=0.0)


# --------------------------------------------------------------------------- #
# D3  areal barrier
# --------------------------------------------------------------------------- #
def scene_canal(rng, n: int = 640, h: float = 1.2) -> dict:
    """A water body 2 units wide with a lake bulge; land on both banks.

    Nobody stands on water, so the strip is empty; it is narrow enough that the
    automatic zero-point mask (which only fires on wholly empty cells) leaves
    gaps along it, and the interpolated field bridges the gap.  This is the
    areal counterpart of the linear wall: the same cloud, a barrier with an
    interior, and a region that can be measured in area.
    """
    cloud = _ellipse(*CLOUD)
    cut = _sine_cut()
    water = unary_union([cut.buffer(1.0, cap_style=2), disk(44.0, 46.0, 7.0)])
    support = cloud.difference(water)
    X = _jitter(sample_in(support, n, rng), rng)
    side = np.where(X[:, 0] < river_x(X[:, 1]), -1, 1)
    lab = np.where(side < 0, 1, 2)
    return _finish("canal", X, lab, _banks(support, cut), side, water, rng,
                   barrier=water, barrier_kind="closed", gap=0.0,
                   water_area=float(water.area))


# --------------------------------------------------------------------------- #
# D4  barrier with a passage
# --------------------------------------------------------------------------- #
def scene_gate(rng, n: int = 640, half_gap: float = 8.0, cy: float = 50.0,
               h: float = 1.2) -> dict:
    cloud = _ellipse(*CLOUD)
    lo, hi = cy - half_gap, cy + half_gap
    line = unary_union([LineString([(50.0, -12.0), (50.0, lo)]),
                        LineString([(50.0, hi), (50.0, 112.0)])])
    band = _band_of(line, h)
    X = _jitter(sample_in(cloud, n, rng), rng)
    side = np.where(X[:, 0] < 50.0, -1, 1)
    lab = np.where(side < 0, 1, 2)
    return _finish("gate", X, lab, _banks(cloud, WALL), side, band, rng,
                   barrier=line, barrier_kind="open", gap=2.0 * half_gap)


SCENES = [
    ("wall", scene_wall),
    ("river", scene_river),
    ("canal", scene_canal),
    ("gate", scene_gate),
]
SCENE_NAMES = [s[0] for s in SCENES]
FAMILY_LABEL = {"wall": "Linear", "river": "Curvilinear",
                "canal": "Areal", "gate": "Passage"}


def build(name: str, seed: int, h: float = 1.2) -> dict:
    """Build a scene.  `h` is the barrier half-width, normally one Delta_g."""
    rng = np.random.default_rng(seed)
    for key, fn in SCENES:
        if key == name:
            s = fn(rng, h=h)
            s["seed"] = seed
            s["h"] = float(h)
            return s
    raise KeyError(name)


def barrier_zero_points(scene: dict, step: float) -> list[tuple[float, float]]:
    """Lattice of zero-valued samples filling the barrier band.

    `step` is the lattice spacing, i.e. Delta_b.  The band itself is fixed by
    the scene, so a coarse lattice thins the fill without widening or
    narrowing the barrier.
    """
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
                         band_area=round(float(s["band"].area), 1),
                         gap=s["gap"]))
    return rows


if __name__ == "__main__":
    for r in manifest():
        print(r)
