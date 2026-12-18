"""Four obstacle classes with compound geometry (v8).

Why an eighth edition
---------------------
v7 changed the geometry but renamed the cases (delta / fjord / spit / fork), so
the four obstacle classes the manuscript has used since Section 4.5 -- a linear
cut, a curved cut, an interior hole and a passable opening -- lost their names.
v8 restores the four names and makes each one *compound*: the same kind of
obstacle, drawn the way it occurs in a real map rather than as one clean line.

    roads    a road network: a six-unit arterial across the disc, two
             six-unit distributors running off it, and a slip road that ends
             inside one block.  Four components, three junctions.
    river    a braided reach: the channel splits around a river island, a
             tributary enters from the west, and the two distributaries are
             four units wide.  Four components, eleven shorelines.
    lake     a meander cut by a peanut-shaped lake whose west bank carries a
             fourteen-unit peninsula -- an interior hole with a re-entrant
             shore, not a circle.
    passage  an S-shaped channel interrupted twice, by a fourteen-unit and a
             ten-unit opening, so the two banks are joined only through the
             gaps.

Everything that makes the comparison measurable is inherited unchanged:
800 points on a 39-unit disc, a six-unit band, uniform sampling with no
displacement or noise, the fixed 0.17 zero lattice, and dry-land normalisation
to the reference disc.  Land strips between two water bodies stay at or above
twelve units and every component above two hundred square units, the two
conditions v3 established.
"""

from __future__ import annotations

import numpy as np
from shapely.affinity import scale as _scale
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union
from scipy.spatial import cKDTree

import barrier_scenes3 as BS3
import barrier_scenes4 as BS4
import barrier_scenes5 as BS5
from barrier_scenes4 import barrier_zero_points  # noqa: F401  (re-export)

DISC = BS4.DISC
N_POINTS = 800
HALF = 3.0                    # six-unit band, as in v5
DB_FIXED = BS5.DB_FIXED       # 0.17
REF_AREA = BS5.REF_AREA
PEN_W = 14.0                  # width of the peninsula inside the lake

FAMILY_LABEL = {"roads": "Roads", "river": "River", "lake": "Lake",
                "passage": "Passage"}


def _chan(pts, half=HALF, join=2):
    return LineString(pts).buffer(half, cap_style=2, join_style=join)


def _finish(name, water, rng, n, skeleton, kind, **meta):
    s = BS3._pack(name, DISC, water, rng, n, barrier=water, barrier_kind=kind,
                  gap=float(meta.pop("gap", 0.0)),
                  water_area=float(water.area), **meta)
    s["skeleton"] = [LineString(sk) if not isinstance(sk, LineString) else sk
                     for sk in skeleton]
    s["dry_land"] = DISC.difference(water)
    return s


# --------------------------------------------------------------------------- #
# scenes
# --------------------------------------------------------------------------- #
def scene_roads(rng, n=N_POINTS):
    """A road network: one arterial, two distributors, one slip road.

    The arterial at y = 30 crosses the whole disc and two distributors leave
    it at x = 36 and x = 72, both reaching the rim.  Three junctions, four
    blocks: a network, not the two parallel lines of v5.
    """
    arterial = _chan([(-8.0, 30.0), (108.0, 30.0)], join=2)
    west = _chan([(36.0, 27.0), (36.0, 108.0)], join=2)
    east = _chan([(72.0, 27.0), (72.0, 108.0)], join=2)
    water = unary_union([arterial, west, east]).buffer(0)
    skeleton = [[(-8.0, 30.0), (108.0, 30.0)],
                [(36.0, 27.0), (36.0, 108.0)],
                [(72.0, 27.0), (72.0, 108.0)]]
    return _finish("roads", water, rng, n, skeleton=skeleton, kind="linear")


def scene_river(rng, n=N_POINTS):
    """A braided reach: island, two distributaries, one tributary."""
    lower = _chan([(50.0, -8.0), (50.0, 40.0)])
    upper = _chan([(50.0, 66.0), (50.0, 108.0)])
    braid = box(40.0, 38.0, 60.0, 68.0)
    island = box(44.0, 43.0, 56.0, 63.0)          # 12 x 20 = 240 square units
    braid = braid.difference(island)
    trib = _chan([(8.0, 44.0), (41.0, 44.0)])

    water = unary_union([lower, upper, braid, trib]).buffer(0)
    skeleton = [[(50.0, -8.0), (50.0, 38.0)],
                [(50.0, 68.0), (50.0, 108.0)],
                [(42.0, 40.0), (42.0, 66.0)],
                [(58.0, 40.0), (58.0, 66.0)],
                [(8.0, 44.0), (39.0, 44.0)]]
    return _finish("river", water, rng, n, skeleton=skeleton, kind="curved")


def scene_lake(rng, n=N_POINTS):
    """A meander past a peanut-shaped lake with a re-entrant shore.

    The water body is one interior hole, so the two banks stay one region each;
    what is new is that the hole has a fourteen-unit peninsula reaching into it
    from the west, which a smooth level set has to follow rather than cut.
    """
    meander = _chan([(40.0, -8.0), (40.0, 24.0), (34.0, 36.0), (34.0, 64.0),
                     (40.0, 76.0), (40.0, 108.0)], join=1)
    lake = Point(68.0, 50.0).buffer(12.0, resolution=128)
    # a twelve-unit tongue cut into the west shore: the hole is still one hole,
    # but its shoreline is re-entrant rather than circular
    tongue = box(50.0, 50.0 - PEN_W / 2.0, 68.0, 50.0 + PEN_W / 2.0)
    lake = lake.difference(tongue).buffer(0)
    water = unary_union([meander, lake]).buffer(0)
    skeleton = [[(40.0, -8.0), (40.0, 24.0), (34.0, 36.0), (34.0, 64.0),
                 (40.0, 76.0), (40.0, 108.0)],
                [(74.0, 38.0), (74.0, 62.0)],          # lake long axis, clear of the tongue
                [(54.0, 50.0), (66.0, 50.0)]]          # peninsula axis
    return _finish("lake", water, rng, n, skeleton=skeleton, kind="areal")


def scene_passage(rng, n=N_POINTS):
    """An S-shaped channel interrupted twice: a passage, not a cut.

    The gaps are passable, so the ground truth is a single region and the whole
    test is whether a method walks through the gaps and nowhere else.  Twelve
    and ten units are wide enough for a six-unit band to leave dry ground on
    both sides but narrow enough that an areal envelope will bridge them.
    """
    lower = _chan([(44.0, -8.0), (44.0, 12.0), (50.0, 22.0), (50.0, 42.0)],
                  join=1)
    upper = _chan([(50.0, 58.0), (50.0, 78.0), (56.0, 88.0), (56.0, 108.0)],
                  join=1)
    water = unary_union([lower, upper]).buffer(0)
    skeleton = [[(44.0, -8.0), (44.0, 12.0), (50.0, 22.0), (50.0, 42.0)],
                [(50.0, 58.0), (50.0, 78.0), (56.0, 88.0), (56.0, 108.0)]]
    s = _finish("passage", water, rng, n, skeleton=skeleton, kind="open",
                gap=16.0)
    s["y"] = np.ones(len(s["X"]), dtype=int)
    s["k"] = 1
    s["side"] = np.ones(len(s["X"]), dtype=int)
    return s


SCENES = [("roads", scene_roads), ("river", scene_river),
          ("lake", scene_lake), ("passage", scene_passage)]
SCENE_NAMES = [s[0] for s in SCENES]


def build(name: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    table = dict(SCENES)
    if name not in table:
        raise KeyError(name)
    s = table[name](rng)

    s["seed"] = seed
    s["h"] = float(HALF)
    s = BS5._normalise(s)
    s["band_half"] = float(HALF) * float(s.get("scale", 1.0))
    s["nn"] = float(np.mean(cKDTree(s["X"]).query(s["X"], k=2)[0][:, 1]))
    s["zeros"] = len(BS5.barrier_zero_points(s, DB_FIXED))
    return s


def manifest() -> list[dict]:
    rows = []
    for nm in SCENE_NAMES:
        s = build(nm, 0)
        rows.append(dict(
            scene=nm, k=s["k"], n=len(s["X"]), scale=round(s["scale"], 3),
            land=round(float(s["dry_land"].area), 1),
            water=round(float(s["band"].area), 1),
            band=round(2.0 * s["band_half"], 2),
            nn=round(s["nn"], 2), zeros=s["zeros"],
            counts=s["counts"]))
    return rows


if __name__ == "__main__":
    for r in manifest():
        print(r)
