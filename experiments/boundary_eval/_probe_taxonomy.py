"""Probe over the four obstacle classes of the taxonomy.

    linear      a 1.6-unit road, straight, boundary to boundary
    curved      a 2.8-unit river with two sharp bends (curvature radius ~ 0)
    areal       a lake of radius 8 entirely inside one bank (a hole, not a cut)
    channelled  the same trunk with a six-unit opening (a bridge, not a barrier)

Same 800-point disc, same step, same two methods as the E3 table.  This is a
probe, not a table entry: five seeds, no tuning, run to find out which of the
four classes the mechanism covers and how it fails on the others.

Reported on top of the shared metrics: UCA, the share of dry land that ends up
in no region at all -- the no-man's land that a zero band leaves on both sides
of itself, which is the cost that a road with no area cannot pay.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import barrier_experiment as BE          # noqa: E402
import barrier_metrics as bm             # noqa: E402
import barrier_scenes3 as BS3            # noqa: E402
import obstacle_dbscan as ob             # noqa: E402

DISC = BS3.disk(50.0, 50.0, 39.0)
CUR: dict = {}                            # the whole water of the running scene


# --------------------------------------------------------------------------- #
# scenes
# --------------------------------------------------------------------------- #
def _road(rng, n=800):
    # a carriageway, not an abstract line: six units wide, which is the scale at
    # which the standoff of the level set can be absorbed by the obstacle itself
    # instead of being taken out of the land on either side
    water = LineString([(50.0, -8.0), (50.0, 108.0)]).buffer(3.0, cap_style=2,
                                                             join_style=2)
    s = BS3._pack("road", DISC, water, rng, n, barrier=water,
                  barrier_kind="linear", gap=0.0, water_area=float(water.area))
    return s


def _roads2(rng, n=800, gap_between=34.0):
    # two rows of roadway across the disc: three bands, and the middle one has to
    # hold two level sets whose standoffs face each other
    y0 = 50.0 - gap_between / 2.0
    y1 = 50.0 + gap_between / 2.0
    rows = [LineString([(-8.0, y), (108.0, y)]).buffer(2.5, cap_style=2,
                                                       join_style=2)
            for y in (y0, y1)]
    water = unary_union(rows)
    return BS3._pack("roads2", DISC, water, rng, n, barrier=water,
                     barrier_kind="linear", gap=0.0,
                     water_area=float(water.area), spacing=gap_between)


def _curve(rng, n=800):
    # two sharp bends: the land between the incoming and the outgoing arm is a
    # wedge whose tip is narrower than the kernel, which is where a level set
    # has to decide whether to keep the tip
    spine = LineString([(50.0, -8.0), (50.0, 32.0), (63.0, 43.0),
                        (37.0, 57.0), (50.0, 68.0), (50.0, 108.0)])
    water = spine.buffer(1.4, cap_style=2, join_style=1)
    return BS3._pack("curve", DISC, water, rng, n, barrier=water,
                     barrier_kind="curved", gap=0.0, water_area=float(water.area))


def _lake(rng, n=800):
    trunk = LineString([(50.0, -8.0), (50.0, 108.0)]).buffer(1.4, cap_style=2,
                                                             join_style=2)
    lake = Point(70.0, 50.0).buffer(8.0, resolution=64)
    whole = unary_union([trunk, lake])
    s = BS3._pack("lake", DISC, whole, rng, n, barrier=whole,
                  barrier_kind="areal", gap=0.0, water_area=float(whole.area))
    # BOR is then measured against the lake alone: the question is not whether
    # the banks separate, it is whether the lake becomes a hole in a region
    s["band"] = lake
    s["barrier_band"] = whole
    return s


def _bridge(rng, n=800):
    upper = LineString([(50.0, -8.0), (50.0, 47.0)]).buffer(1.4, cap_style=2,
                                                            join_style=2)
    lower = LineString([(50.0, 53.0), (50.0, 108.0)]).buffer(1.4, cap_style=2,
                                                             join_style=2)
    water = unary_union([upper, lower])
    s = BS3._pack("bridge", DISC, water, rng, n, barrier=water,
                  barrier_kind="open", gap=6.0, water_area=float(water.area))
    s["side"] = np.where(s["X"][:, 0] < 50.0, -1, 1)
    s["y"] = np.where(s["side"] < 0, 1, 2)
    s["k"] = 2
    return s


SCENES = {"road": _road, "roads2": _roads2, "curve": _curve,
          "lake": _lake, "bridge": _bridge}
K_TRUE = {"road": 2, "roads2": 3, "curve": 2, "lake": 2, "bridge": 2}


class Shim:
    """Drop-in for the scene module inside the shared runner."""

    @staticmethod
    def build(name, seed, h=None):
        rng = np.random.default_rng(seed)
        s = SCENES[name](rng)
        s["seed"] = seed
        s["h"] = 1.4
        CUR["whole"] = s.get("barrier_band", s["band"])
        s["dry_land"] = DISC.difference(CUR["whole"])
        return s

    @staticmethod
    def barrier_zero_points(scene, step):
        return BS3.barrier_zero_points({"band": CUR["whole"]}, step)


BE.BS = Shim


# --------------------------------------------------------------------------- #
# metrics: the shared ones, plus the dry land left in no region
# --------------------------------------------------------------------------- #
_eval = bm.evaluate


def evaluate(scene, labels, polys, grid):
    rec = _eval(scene, labels, polys, grid)
    land = scene["dry_land"]
    got = unary_union([Polygon(p).buffer(0) if not hasattr(p, "area") else p
                       for p in polys])
    rec["UCA"] = 100.0 * (1.0 - got.intersection(land).area / land.area)
    return rec


bm.evaluate = evaluate

_geo = ob.geodesic_matrix


def geodesic_matrix(X, poly, step=1.0):
    return _geo(X, CUR["whole"], step=step)


ob.geodesic_matrix = geodesic_matrix

# --------------------------------------------------------------------------- #
P_IZ = dict(grid_size=1.7, R=30.0, min_size=5, buffer=0)
P_OD = dict(eps=6.0, min_samples=2)

rows = []
for name in SCENES:
    for seed in range(5):
        for m, p in (("IZGC+barrier", P_IZ), ("OD-DBSCAN", P_OD)):
            rows.append(BE.run_one(name, seed, m, p, 0.1))
    print("done", name, flush=True)

df = pd.DataFrame(rows)
cols = ["CVR", "BOR", "ARI", "BF", "HD95", "UCA", "k_pred"]
print()
for name in SCENES:
    d = df[df.scene == name]
    print(f"--- {name} (k={K_TRUE[name]}) ---")
    print(d.groupby("method")[cols].mean().round(2).to_string())
    print()
OUT = Path(r"F:/科研/论文/分区论文/GeoInformatica/06_experiments/results_barrier_taxonomy2.csv")
df.to_csv(OUT, index=False)
print("wrote", OUT)
