"""Four geometrically hard obstacle scenes (v7).

Why a seventh edition
---------------------
v6 tried to make the scenes harder by perturbing the *observations*: a band
narrowed to 3.5 units, a Gaussian displacement between truth and observation,
unequal bank density and a share of sporadic records.  The probes showed that
only the first of those matters, and that it matters in the wrong direction --
at a 3.5-unit band the level set of the contour method stands off by about two
units on each shore, so BPrec falls to 0.45-0.58 for reasons that belong to the
representation at that scale, not to a difference between the methods.  A
difficulty knob that breaks the instrument cannot be used to compare anything.

v7 therefore leaves the observations alone -- six-unit band, uniform sampling,
no displacement, no noise, the same 800 points and the same dry-land area as
v5 -- and changes the *geometry*, in the three ways a real boundary is harder
than a straight cut:

    delta   the channel braids.  It splits around a river island and rejoins,
            and a tributary cuts the west bank: four components, eleven
            shorelines, two channels four units wide.
    fjord   three crooked inlets, eight units wide and twenty-six deep, that
            end in a dead end, so the level set has to follow a cul-de-sac
            rather than close over a mouth.
    spit    a deep bay holding a peninsula ten units wide and twenty-six long:
            land thin enough for a smooth level set to sever, wide enough to
            be a region in its own right.
    ring    a closed six-unit ring canal.  The core it encloses is a component
            that no cut reaches, so the only way to keep it is to close a
            contour inside it and one outside.

The scenes keep the properties that v3 established as necessary for the
comparison to measure the methods rather than the sampling: every land strip
between two water bodies is at least twelve units wide, every component has at
least two hundred square units, and no bay is deeper than twenty-six units, so
the level set never has a strip thin enough to lose by accident.

The ground truth is still the connected component of the dry land a point was
drawn in -- a property of the geometry, never of a clustering result.
"""

from __future__ import annotations

import numpy as np
import shapely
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
HALF = 3.0                    # six-unit channel, as in v5
DB_FIXED = BS5.DB_FIXED       # 0.17, constant across the sweep
REF_AREA = BS5.REF_AREA

RING_OUT = 26.0      # outer radius of the ring canal
RING_IN = 20.0       # inner radius: the canal is RING_OUT - RING_IN wide
SPIT_W = 12.0        # width of the peninsula in the bay

FAMILY_LABEL = {"delta": "Delta", "fjord": "Fjord", "spit": "Spit",
                "fork": "Fork", "ring": "Ring"}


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
def scene_delta(rng, n=N_POINTS):
    """A braided reach: the channel splits around an island, a tributary cuts
    the west bank."""
    lower = _chan([(50.0, -8.0), (50.0, 40.0)])
    upper = _chan([(50.0, 66.0), (50.0, 108.0)])
    braid = box(40.0, 38.0, 60.0, 68.0)
    island = box(44.0, 43.0, 56.0, 63.0)          # 12 x 20 = 240 square units
    braid = braid.difference(island)
    # a tributary entering the braided reach from the west rim.  It has to join
    # the reach itself, not cross the bank higher up: the disc is a disc, and a
    # cut near its rim leaves a cap below 200 square units, which the scene
    # generator would drop and the truth would then disagree with the geometry.
    trib = _chan([(8.0, 44.0), (41.0, 44.0)])

    water = unary_union([lower, upper, braid, trib]).buffer(0)
    skeleton = [[(50.0, -8.0), (50.0, 38.0)],
                [(50.0, 68.0), (50.0, 108.0)],
                [(42.0, 40.0), (42.0, 66.0)],     # west distributary axis
                [(58.0, 40.0), (58.0, 66.0)],     # east distributary axis
                [(8.0, 44.0), (39.0, 44.0)]]
    return _finish("delta", water, rng, n, skeleton=skeleton, kind="curved")


def scene_fjord(rng, n=N_POINTS):
    """Three crooked inlets ending in a dead end: a cul-de-sac, not a cut."""
    trunk = _chan([(50.0, -8.0), (50.0, 108.0)])
    arms = [_chan([(49.0, 32.0), (30.0, 32.0), (26.0, 42.0)], half=4.0),
            _chan([(49.0, 64.0), (30.0, 64.0), (26.0, 54.0)], half=4.0),
            _chan([(49.0, 48.0), (70.0, 48.0), (74.0, 42.0)], half=4.0)]
    water = unary_union([trunk] + arms).buffer(0)
    skeleton = [[(50.0, -8.0), (50.0, 108.0)],
                [(49.0, 32.0), (30.0, 32.0), (26.0, 42.0)],
                [(49.0, 64.0), (30.0, 64.0), (26.0, 54.0)],
                [(49.0, 48.0), (70.0, 48.0), (74.0, 42.0)]]
    return _finish("fjord", water, rng, n, skeleton=skeleton, kind="curved")


def scene_spit(rng, n=N_POINTS):
    """A deep bay with a ten-unit peninsula inside it."""
    trunk = _chan([(50.0, -8.0), (50.0, 108.0)])
    bay = box(51.0, 32.0, 76.0, 74.0)
    x0 = 63.0 - SPIT_W / 2.0
    spit = box(x0, 30.0, x0 + SPIT_W, 58.0)       # reaches 2 units below the bay
    water = unary_union([trunk, bay.difference(spit)]).buffer(0)
    skeleton = [[(50.0, -8.0), (50.0, 108.0)],
                [(53.5, 34.0), (53.5, 72.0)],     # west arm of the bay
                [(72.0, 34.0), (72.0, 72.0)],     # east arm of the bay
                [(63.0, 40.0), (63.0, 56.0)]]     # axis of the spit
    return _finish("spit", water, rng, n, skeleton=skeleton, kind="curved")


def scene_ring(rng, n=N_POINTS):
    """A closed ring canal: the core is reachable only through water."""
    outer = Point(50.0, 50.0).buffer(RING_OUT, resolution=128)
    inner = Point(50.0, 50.0).buffer(RING_IN, resolution=128)
    water = outer.difference(inner).buffer(0)
    t = np.linspace(0.0, 2.0 * np.pi, 181)
    mid = 0.5 * (RING_OUT + RING_IN)
    ring_axis = list(zip(50.0 + mid * np.cos(t), 50.0 + mid * np.sin(t)))
    return _finish("ring", water, rng, n, skeleton=[ring_axis], kind="areal")


def scene_fork(rng, n=N_POINTS):
    """A dendritic split: the channel forks and both arms leave the disc, so
    the land between them is a wedge whose tip is the junction."""
    trunk = _chan([(50.0, -8.0), (50.0, 48.0)])
    west = _chan([(50.0, 46.0), (30.0, 68.0), (19.0, 86.0)], join=1)
    east = _chan([(50.0, 46.0), (70.0, 68.0), (81.0, 86.0)], join=1)
    water = unary_union([trunk, west, east]).buffer(0)
    skeleton = [[(50.0, -8.0), (50.0, 48.0)],
                [(50.0, 46.0), (30.0, 68.0), (19.0, 86.0)],
                [(50.0, 46.0), (70.0, 68.0), (81.0, 86.0)]]
    return _finish("fork", water, rng, n, skeleton=skeleton, kind="curved")


SCENES = [("delta", scene_delta), ("fjord", scene_fjord),
          ("spit", scene_spit), ("fork", scene_fork)]
SCENE_NAMES = [s[0] for s in SCENES]

# A limit case, not part of the comparison: a closed canal nests a positive
# island inside a positive ring, and the contour hierarchy of the reference
# implementation resolves round 4 for water only; the canal is swallowed at
# every step where the field does not fragment (BOR 38-100%, see
# RESULTS_v7.md).  Kept for the record, excluded from the table.
EXTRA = {"ring": scene_ring}


def build(name: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    table = dict(SCENES, **EXTRA)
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
