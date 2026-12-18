"""Four obstacle classes for the constraint experiment (E3, fourth edition).

The four cases are the four ways an obstacle can sit in a domain, not four
drawings of the same water body:

    roads    two rows of six-unit carriageway across the disc: a linear cut
    river    a meandering channel with three embayments: a curved cut
    lake     a closed water body inside one bank: an interior hole
    bridge   the channel interrupted by a fourteen-unit opening: a passage

What changed from E3 v3
-----------------------
*The zeros no longer fill the water.*  A filled lattice put 17,878 zeros into a
single lake, and the suppression it produced was a property of how deep the fill
was, not of the obstacle.  The river case study of Section 4.5 rasterises the
Xiang River as three chains along its digitised centreline, and that is what is
done here: zeros are laid **along the obstacle** -- along both shorelines and
along the axis -- at the same spacing r_b * Delta_g.  A six-unit band then costs
three chains of about 1,700 points each instead of 40,000 points of fill, and
the strength of the barrier is set by r_b rather than by the area of the water.

*The step is tuned.*  In v3 Delta_g was pinned at 1.7 for every family so that
the obstacle would be the only variable; that protected the comparison but left
IZGC untuned while the baseline's eps and ms were swept.  Here each case gets
its own Delta_g from the same 1.2-2.6 sweep on the five validation seeds.

Scenes share one 800-point disc, so only the obstacle changes.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

import barrier_scenes3 as BS3
from scene_gen import disk, sample_in

DISC = BS3.disk(50.0, 50.0, 39.0)
N_POINTS = 800
ROAD_HALF = 3.0         # six-unit carriageway
RIVER_HALF = 3.0        # six-unit channel
MIN_PART_AREA = BS3.MIN_PART_AREA


# --------------------------------------------------------------------------- #
# zeros along the obstacle
# --------------------------------------------------------------------------- #
def _along(line: LineString, step: float) -> list[tuple[float, float]]:
    n = max(2, int(np.ceil(line.length / step)) + 1)
    ds = np.linspace(0.0, line.length, n)
    return [(p.x, p.y) for p in (line.interpolate(float(d)) for d in ds)]


def _rings(geom):
    """Every ring of every polygon, as a closed LineString."""
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for poly in polys:
        if poly.geom_type != "Polygon" or poly.is_empty:
            continue
        yield LineString(poly.exterior.coords)
        for ring in poly.interiors:
            yield LineString(ring.coords)


def barrier_zero_points(scene: dict, step: float) -> list[tuple[float, float]]:
    """Dense zero-valued samples laid along the obstacle, not over its area.

    Two chains per band (the two shorelines) plus the axis, which is the
    recipe the river case study uses.  Points are de-duplicated on a lattice of
    step/2 so that a shoreline and an axis do not stack in the same place.
    """
    pts: list[tuple[float, float]] = []
    for ring in _rings(scene["band"]):
        pts += _along(ring, step)
    for line in scene.get("skeleton", []):
        pts += _along(LineString(line), step)

    key = step / 2.0
    seen, out = set(), []
    for x, y in pts:
        k = (int(np.floor(x / key)), int(np.floor(y / key)))
        if k not in seen:
            seen.add(k)
            out.append((x, y))
    return out


# --------------------------------------------------------------------------- #
# scenes
# --------------------------------------------------------------------------- #
def _finish(name, water, rng, n, skeleton, kind, **meta):
    s = BS3._pack(name, DISC, water, rng, n, barrier=water,
                  barrier_kind=kind, gap=float(meta.pop("gap", 0.0)),
                  water_area=float(water.area), **meta)
    s["skeleton"] = [LineString(sk) if not isinstance(sk, LineString) else sk
                     for sk in skeleton]
    s["dry_land"] = DISC.difference(water)
    return s


def scene_roads(rng, n=N_POINTS):
    """Two rows of carriageway: three bands, and the middle one has to hold two
    level sets whose standoffs face each other."""
    ys = (32.0, 68.0)
    rows = [LineString([(-8.0, y), (108.0, y)]).buffer(ROAD_HALF, cap_style=2,
                                                       join_style=2)
            for y in ys]
    water = unary_union(rows)
    return _finish("roads", water, rng, n,
                   skeleton=[[(-8.0, y), (108.0, y)] for y in ys],
                   kind="linear", spacing=float(ys[1] - ys[0]))


def scene_river(rng, n=N_POINTS):
    """A meandering channel with three embayments, fifteen units deep."""
    spine = [(50.0, -8.0), (50.0, 22.0), (60.0, 32.0), (60.0, 46.0),
             (42.0, 56.0), (42.0, 74.0), (50.0, 84.0), (50.0, 108.0)]
    channel = LineString(spine).buffer(RIVER_HALF, cap_style=2, join_style=1)
    bays = [
        box(50.0 - 15.0, 6.0, 50.0 + 1.0, 26.0),      # west, on the lower reach
        box(60.0 - 1.0, 30.0, 60.0 + 15.0, 48.0),     # east, on the upper reach
        box(42.0 - 15.0, 58.0, 42.0 + 1.0, 76.0),     # west, on the upper reach
    ]
    water = unary_union([channel] + bays).buffer(0)
    axes = [[(50.0 - 14.0, 16.0), (50.0, 16.0)],
            [(60.0, 39.0), (60.0 + 14.0, 39.0)],
            [(42.0 - 14.0, 67.0), (42.0, 67.0)]]
    return _finish("river", water, rng, n, skeleton=[spine] + axes, kind="curved")


def scene_lake(rng, n=N_POINTS):
    """A closed water body inside one bank: an interior hole, not a cut."""
    trunk = LineString([(50.0, -8.0), (50.0, 108.0)]).buffer(RIVER_HALF,
                                                             cap_style=2,
                                                             join_style=2)
    lake = Point(72.0, 50.0).buffer(9.0, resolution=96)
    water = unary_union([trunk, lake])
    return _finish("lake", water, rng, n, skeleton=[[(50.0, -8.0), (50.0, 108.0)]],
                   kind="areal")


def scene_bridge(rng, n=N_POINTS):
    """The channel interrupted by a fourteen-unit opening: a passage.

    The opening is passable, so the ground truth is a *single* region: the two
    banks are one territory joined at the bridge.  What a region has to do here
    is pass through the gap and nowhere else, which the water-cover column
    measures -- a method that ignores the obstacle returns one region too, but
    its region covers the whole channel.  The crossing rate against the
    centreline is kept as a diagnostic only, and is 50% for any single-region
    answer.
    """
    upper = LineString([(50.0, -8.0), (50.0, 43.0)]).buffer(RIVER_HALF,
                                                            cap_style=2,
                                                            join_style=2)
    lower = LineString([(50.0, 57.0), (50.0, 108.0)]).buffer(RIVER_HALF,
                                                             cap_style=2,
                                                             join_style=2)
    water = unary_union([upper, lower])
    s = _finish("bridge", water, rng, n,
                skeleton=[[(50.0, -8.0), (50.0, 43.0)],
                          [(50.0, 57.0), (50.0, 108.0)]],
                kind="open", gap=14.0)
    s["y"] = np.ones(len(s["X"]), dtype=int)
    s["k"] = 1
    s["side"] = np.where(s["X"][:, 0] < 50.0, -1, 1)
    return s


SCENES = [
    ("roads", scene_roads),
    ("river", scene_river),
    ("lake", scene_lake),
    ("bridge", scene_bridge),
]
SCENE_NAMES = [s[0] for s in SCENES]
FAMILY_LABEL = {"roads": "Roads", "river": "River", "lake": "Lake",
                "bridge": "Bridge"}
K_TRUE = {"roads": 3, "river": 2, "lake": 2, "bridge": 1}


def build(name: str, seed: int, h: float | None = None) -> dict:
    rng = np.random.default_rng(seed)
    for key, fn in SCENES:
        if key == name:
            s = fn(rng)
            s["seed"] = seed
            s["h"] = float(RIVER_HALF if h is None else h)
            return s
    raise KeyError(name)


def manifest() -> list[dict]:
    rows = []
    for nm in SCENE_NAMES:
        s = build(nm, 0)
        rows.append(dict(scene=nm, k_true=K_TRUE[nm], k=s["k"],
                         n=len(s["X"]), counts=s["counts"],
                         water_area=round(float(s["band"].area), 1),
                         zeros_at_1p7=len(barrier_zero_points(s, 0.17))))
    return rows


if __name__ == "__main__":
    for r in manifest():
        print(r)
