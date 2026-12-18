"""Barrier-aware DBSCAN over raster geodesic distance (E4 baseline).

Why this baseline and not AUTOCLUST+
------------------------------------
AUTOCLUST+ constrains a Delaunay triangulation by deleting the edges that
cross an obstacle and then runs the AUTOCLUST edge rules on the surviving
graph.  Its published form has no reference implementation, its three global
thresholds are read off a histogram by hand per dataset, and the result is a
partition of the triangulation, not of the points.  Reproducing it would
therefore introduce a second, privately tuned method into the comparison.

Obstructed-distance DBSCAN is the reproducible counterpart.  The only change
with respect to DBSCAN is the metric: the Euclidean distance is replaced by the
shortest path that does not cross the barrier, computed once on a raster of the
same resolution the boundary protocol already uses (`GRID_STEP = 1.0`).  Its
parameter grid is DBSCAN's own (`eps`, `min_samples`), nothing is tuned by hand,
and the whole construction is fifty lines.  It is the natural strong baseline
for the constraint experiment because it uses the barrier explicitly, in the
way a GIS practitioner would, and it makes no use of zero-valued samples.

The barrier is the same polygon the zero-point lattice fills in IZGC, so the
two methods see exactly the same information about the obstacle and differ only
in how they use it: IZGC turns it into a level-set boundary, OD-DBSCAN into a
detour in the distance.
"""

from __future__ import annotations

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def _grid_edges(blocked: np.ndarray, step: float):
    """Sparse graph of the free cells, 8-connected, no corner cutting."""
    nx, ny = blocked.shape
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, vals = [], [], []
    free = ~blocked

    # orthogonal neighbours
    for di, dj in ((0, 1), (1, 0)):
        a = free[: nx - di, : ny - dj] & free[di:, dj:]
        r = idx[: nx - di, : ny - dj][a]
        c = idx[di:, dj:][a]
        rows.append(r)
        cols.append(c)
        vals.append(np.full(r.shape, step))
    # diagonals: allowed only when both orthogonal cells are free, otherwise
    # the path would squeeze through the corner of a blocked cell
    #   (i, j) -> (i+1, j+1) with (i+1, j) and (i, j+1) free
    a = free[:-1, :-1] & free[1:, 1:] & free[1:, :-1] & free[:-1, 1:]
    r = idx[:-1, :-1][a]
    c = idx[1:, 1:][a]
    rows.append(r)
    cols.append(c)
    vals.append(np.full(r.shape, step * np.sqrt(2.0)))
    #   (i, j) -> (i+1, j-1) with (i+1, j) and (i, j-1) free
    a = free[:-1, 1:] & free[1:, :-1] & free[1:, 1:] & free[:-1, :-1]
    r = idx[:-1, 1:][a]
    c = idx[1:, :-1][a]
    rows.append(r)
    cols.append(c)
    vals.append(np.full(r.shape, step * np.sqrt(2.0)))

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    n = nx * ny
    g = coo_matrix((np.r_[vals, vals], (np.r_[rows, cols], np.r_[cols, rows])),
                   shape=(n, n)).tocsr()
    return g, idx


def geodesic_matrix(X, band, step: float = 1.0, frame=(0.0, 0.0, 100.0, 100.0)):
    """Shortest obstacle-free path between every pair of observations.

    Parameters
    ----------
    X    : (n, 2) observations
    band : shapely geometry -- the barrier; cells whose centre lies inside are
           impassable
    step : raster resolution, the same 1.0 used by the boundary protocol
    frame: bounding box of the raster

    Returns
    -------
    D : (n, n) float, symmetric; unreachable pairs are set to a large finite
        value because the precomputed-metric DBSCAN of scikit-learn rejects
        infinities.
    """
    X = np.asarray(X, float)
    x0, y0, x1, y1 = frame
    xs = np.arange(x0, x1 + 0.5 * step, step)
    ys = np.arange(y0, y1 + 0.5 * step, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    blocked = shapely.contains_xy(band, gx, gy)

    # A point that falls inside the band (possible on the open families, where
    # the cloud is sampled before the cut) is projected onto the nearest free
    # cell.  Opening its own cell instead would drill a hole through the
    # barrier: on the linear family about a sixth of the observations sit in
    # the band, and each of them would become a gateway.
    from scipy.ndimage import distance_transform_edt

    ii = np.clip(np.rint((X[:, 0] - x0) / step).astype(int), 0, len(xs) - 1)
    jj = np.clip(np.rint((X[:, 1] - y0) / step).astype(int), 0, len(ys) - 1)
    if blocked[ii, jj].any():
        ind = distance_transform_edt(blocked, return_distances=False,
                                     return_indices=True)
        ii = ind[0][ii, jj]
        jj = ind[1][ii, jj]

    graph, idx = _grid_edges(blocked, step)
    src = idx[ii, jj]
    # Sources are solved in chunks of 64.  One call materialises a (n, cells)
    # array -- 65 MB for the 800 x 10201 raster used here, and the single
    # allocation in this pipeline that a 2 GB container cannot always serve.
    # Chunking changes nothing in the result, only the peak footprint.
    D = np.empty((len(src), len(src)), float)
    for a in range(0, len(src), 8):
        b = min(a + 8, len(src))
        part = dijkstra(graph, directed=False, indices=src[a:b])
        D[a:b] = np.asarray(part[:, src], float)
        del part
    big = float(np.nanmax(np.where(np.isfinite(D), D, 0.0))) + 10.0 * step
    D[~np.isfinite(D)] = big
    np.fill_diagonal(D, 0.0)
    D = np.minimum(D, D.T)
    return D


def run_od_dbscan(X, params, band, step: float = 1.0, D=None):
    """DBSCAN with the obstructed-distance metric."""
    from sklearn.cluster import DBSCAN

    if D is None:
        D = geodesic_matrix(X, band, step=step)
    eps = float(params.get("eps", 5.0))
    ms = int(params.get("min_samples", 5))
    return DBSCAN(eps=eps, min_samples=ms, metric="precomputed").fit_predict(D)
