"""
Georeferenced preprocessing for the six-city case study.

The raw customer coordinates were collected on a web map service that returns
BD-09 (GCJ-02 based) coordinates.  Two separate corrections are needed before
the points can be treated as a metric point pattern:

1. Datum correction   BD-09 -> WGS-84 (an offset of roughly 0.5 km otherwise).
2. Projection         WGS-84 -> WGS 84 / UTM zone 49N (EPSG:32649), metres.
3. Normalisation      a *single* scale factor S = max(W, H) is applied to both
   axes, so that the aspect ratio and therefore the shape of every cluster is
   preserved.  Independent per-axis scaling to [0, 100] would stretch the two
   axes by different amounts (by 1/cos(lat) for the degrees themselves, and
   again by the ratio of the bounding-box sides), turning circles into
   ellipses.

The scale factor actually used is written to a JSON sidecar next to each CSV so
that the normalised coordinates can be mapped back to metres.

Usage
-----
    python geo_preprocess.py --src data/real_data --dst data/real_data_utm
"""

import argparse
import json
import math
import os

import numpy as np

try:
    from pyproj import Transformer
except ImportError:  # pragma: no cover
    Transformer = None


# --------------------------------------------------------------------------- #
# BD-09 -> WGS-84
# --------------------------------------------------------------------------- #
_A = 6378245.0                    # Krasovsky 1940 semi-major axis
_EE = 0.00669342162296594323      # first eccentricity squared


def _transform_lat(x, y):
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def _transform_lon(x, y):
    ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
    return ret


def wgs84_to_gcj02(lon, lat):
    """WGS-84 -> GCJ-02 (used internally and by the inverse iteration below)."""
    dlat = _transform_lat(lon - 105.0, lat - 35.0)
    dlon = _transform_lon(lon - 105.0, lat - 35.0)
    rad = lat / 180.0 * math.pi
    magic = 1.0 - _EE * math.sin(rad) ** 2
    sqrt_magic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1.0 - _EE)) / (magic * sqrt_magic) * math.pi)
    dlon = (dlon * 180.0) / (_A / sqrt_magic * math.cos(rad) * math.pi)
    return lon + dlon, lat + dlat


def gcj02_to_bd09(lon, lat):
    """GCJ-02 -> BD-09."""
    z = math.sqrt(lon * lon + lat * lat) + 0.00002 * math.sin(lat * math.pi * 3000.0 / 180.0)
    theta = math.atan2(lat, lon) + 0.000003 * math.cos(lon * math.pi * 3000.0 / 180.0)
    return z * math.cos(theta) + 0.0065, z * math.sin(theta) + 0.006


def bd09_to_gcj02(lon, lat):
    """BD-09 -> GCJ-02 (closed form)."""
    x, y = lon - 0.0065, lat - 0.006
    z = math.sqrt(x * x + y * y) - 0.00002 * math.sin(y * math.pi * 3000.0 / 180.0)
    theta = math.atan2(y, x) - 0.000003 * math.cos(x * math.pi * 3000.0 / 180.0)
    return z * math.cos(theta), z * math.sin(theta)


def gcj02_to_wgs84(lon, lat, iterations=5):
    """GCJ-02 -> WGS-84 by fixed-point iteration (error below 1 cm)."""
    wlon, wlat = lon, lat
    for _ in range(iterations):
        glon, glat = wgs84_to_gcj02(wlon, wlat)
        wlon -= glon - lon
        wlat -= glat - lat
    return wlon, wlat


def bd09_to_wgs84(lon, lat):
    """BD-09 -> WGS-84, the datum correction applied to the case-study data."""
    glon, glat = bd09_to_gcj02(lon, lat)
    return gcj02_to_wgs84(glon, glat)


# --------------------------------------------------------------------------- #
# Projection and normalisation
# --------------------------------------------------------------------------- #
def wgs84_to_utm(lon, lat, epsg="EPSG:32649"):
    """WGS-84 lon/lat -> WGS 84 / UTM zone 49N (EPSG:32649) easting/northing in metres."""
    if Transformer is None:
        raise ImportError("pyproj is required for the projection step: pip install pyproj")
    tr = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    east, north = tr.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.asarray(east), np.asarray(north)


def isotropic_normalize(xy, size=100.0, centre=True):
    """
    Scale both axes by one common factor so that the shape is preserved.

    Parameters
    ----------
    xy : (n, 2) array
        Projected coordinates in metres.
    size : float
        Length of the longer side of the output domain.
    centre : bool
        If True, the shorter side is centred in [0, size]; otherwise the
        minimum corner of the bounding box is mapped to the origin.

    Returns
    -------
    xy_norm : (n, 2) array
        Normalised coordinates.
    info : dict
        Scale factor ``S`` in metres, bounding-box width/height in metres and
        the origin that was subtracted.
    """
    xy = np.asarray(xy, dtype=float)
    x_min, y_min = xy.min(axis=0)
    x_max, y_max = xy.max(axis=0)
    width, height = x_max - x_min, y_max - y_min
    scale = float(max(width, height))
    if scale <= 0:
        raise ValueError("degenerate point set: zero extent")

    out = np.empty_like(xy)
    out[:, 0] = (xy[:, 0] - x_min) / scale * size
    out[:, 1] = (xy[:, 1] - y_min) / scale * size

    if centre:
        out[:, 0] += (size - width / scale * size) / 2.0
        out[:, 1] += (size - height / scale * size) / 2.0

    info = {
        "scale_m": scale,
        "width_m": float(width),
        "height_m": float(height),
        "aspect": float(width / height) if height else None,
        "metres_per_unit": scale / size,
        "origin_min_corner": [float(x_min), float(y_min)],
        "centred": bool(centre),
        # full affine so that extra points (e.g. barrier points) can reuse it
        "affine": {
            "E0": float(x_min),
            "N0": float(y_min),
            "S": scale,
            "ox": float(out[:, 0].min()),
            "oy": float(out[:, 1].min()),
            "metres_per_unit": scale / size,
        },
    }
    return out, info


def apply_affine(utm_xy, info):
    """Map extra points of the same city into the normalised frame of that city."""
    aff = info["affine"]
    xy = np.asarray(utm_xy, dtype=float)
    out = np.empty_like(xy)
    out[:, 0] = (xy[:, 0] - aff["E0"]) / aff["metres_per_unit"] + aff["ox"]
    out[:, 1] = (xy[:, 1] - aff["N0"]) / aff["metres_per_unit"] + aff["oy"]
    return out


def preprocess_city(path, epsg="EPSG:32649", size=100.0, centre=True):
    """Full chain for one city file: BD-09 -> WGS-84 -> UTM -> isotropic [0, 100]."""
    raw = np.loadtxt(path, delimiter=",", skiprows=1)
    lon_bd, lat_bd = raw[:, 0], raw[:, 1]

    lon_wgs, lat_wgs = np.array([bd09_to_wgs84(a, b) for a, b in zip(lon_bd, lat_bd)]).T
    east, north = wgs84_to_utm(lon_wgs, lat_wgs, epsg=epsg)
    xy_norm, info = isotropic_normalize(np.column_stack([east, north]), size=size, centre=centre)

    info["n_points"] = int(len(raw))
    info["crs"] = epsg
    return xy_norm, np.column_stack([east, north]), np.column_stack([lon_wgs, lat_wgs]), info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=os.path.join("data", "real_data"))
    ap.add_argument("--dst", default=os.path.join("data", "real_data_utm"))
    ap.add_argument("--epsg", default="EPSG:32649")
    ap.add_argument("--size", type=float, default=100.0)
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    for name in sorted(os.listdir(args.src)):
        if not name.endswith("_real.csv"):
            continue
        path = os.path.join(args.src, name)
        norm, utm, ll, info = preprocess_city(path, epsg=args.epsg, size=args.size)

        stem = name.replace("_real.csv", "")
        np.savetxt(os.path.join(args.dst, f"{stem}_utm.csv"), norm,
                   delimiter=",", header="x,y", comments="", fmt="%.6f")
        np.savetxt(os.path.join(args.dst, f"{stem}_utm_geo.csv"), np.column_stack([utm, ll]),
                   delimiter=",", header="easting,northing,lon,lat", comments="", fmt="%.3f")
        with open(os.path.join(args.dst, f"{stem}_utm.json"), "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2, ensure_ascii=False)

        print(f"{stem:<8} n={info['n_points']:>5}  W={info['width_m']/1000:6.2f} km  "
              f"H={info['height_m']/1000:6.2f} km  aspect={info['aspect']:.3f}  "
              f"S={info['scale_m']/1000:6.2f} km  ({info['metres_per_unit']:.1f} m/unit)")

        # barrier / zero-value points of the same city, mapped with the same scale
        zero_path = os.path.join(args.src, f"{stem}_zero_points.csv")
        if os.path.exists(zero_path):
            zero = np.loadtxt(zero_path, delimiter=",", skiprows=1)
            zlon, zlat = np.array([bd09_to_wgs84(a, b) for a, b in zip(zero[:, 0], zero[:, 1])]).T
            ze, zn = wgs84_to_utm(zlon, zlat, epsg=args.epsg)
            znorm = apply_affine(np.column_stack([ze, zn]), info)
            np.savetxt(os.path.join(args.dst, f"{stem}_utm_zero.csv"), znorm,
                       delimiter=",", header="x,y", comments="", fmt="%.6f")
            np.savetxt(os.path.join(args.dst, f"{stem}_utm_zero_geo.csv"),
                       np.column_stack([ze, zn, zlon, zlat]),
                       delimiter=",", header="easting,northing,lon,lat", comments="", fmt="%.3f")
            print(f"{'':<8} + {len(zero)} barrier points -> {stem}_utm_zero.csv")


if __name__ == "__main__":
    main()
