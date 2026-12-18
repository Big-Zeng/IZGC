"""DPC-FWSN on the obstructed distance: the same algorithm, a different metric.

Section 4.6 compares boundary rules behind one barrier, and the baselines there
are DBSCAN, OPTICS, average link and spectral clustering, all run on the
geodesic metric.  DPC-FWSN is the density method that led the synthetic
benchmarks of Section 4, so a reader is entitled to see it in this experiment
too.  The published MATLAB wrapper (`compare/algorithm/
run_algorithm_pr_unsupervised.m`) computes its own Euclidean distance matrix
from the coordinates, so the metric substitution the other baselines receive
cannot be expressed through it.  This module is that wrapper transcribed to
Python with one line changed: the distance matrix is passed in instead of
computed, and the coordinate normalisation of `libsvmscale` is replaced by
dividing the metric by the frame span.

Everything else -- the two-kernel density of FWSN, the f1-scaled far-field
term, the shared-neighbour similarity matrix, the gamma ranking, the greedy
similarity assignment and the density fallback -- is kept operation for
operation, including the two off-by-one details of the original (rho1 divided
by k-1, rho2 by n-k+1, and the doubled upper triangle of the shared-neighbour
count).  `check_port` verifies the transcription against the MATLAB wrapper on
the Euclidean metric; see `_check_dpc_port.py`.
"""

from __future__ import annotations

import numpy as np


def dpc_fwsn(D, n_clusters, k_neighbors):
    """Labels of the DPC-FWSN wrapper for a given distance matrix.

    Parameters
    ----------
    D : (n, n) array
        Symmetric distance matrix, already on the scale the original sees
        after `libsvmscale` (coordinates in [0, 1], so distances in [0, ~1.4]).
    n_clusters : int
        Number of density peaks to cut (`KK` in the wrapper).
    k_neighbors : int
        Neighbourhood size `k`.
    """
    D = np.asarray(D, float)
    n = len(D)
    k = int(max(2, min(int(k_neighbors), n - 1)))
    KK = int(max(1, min(int(n_clusters), n)))

    order = np.argsort(D, axis=1, kind="stable")
    ds = np.take_along_axis(D, order, axis=1)

    w = ds.sum() / (0.5 * (n - 1) * n)
    f1 = np.sqrt(np.sum((D - w) ** 2) / n ** 2)

    near = ds[:, 1:k]                      # k-1 nearest, self excluded
    far = ds[:, k:]
    rho1 = np.sum((1.0 / (near + 1.0) ** 2) * np.exp(-near ** 2),
                  axis=1) / (k - 1)
    rho2 = np.sum((1.0 / (far + 1.0) ** 2) * np.exp(-(far ** 2) * f1 ** 2),
                  axis=1) / (n - k + 1)
    rho = rho1 + rho2

    # similarity matrix: the k-1 nearest neighbours get the plain kernel, the
    # rest get the f1-widened one; nothing else is kept
    tk = 1.0 / (ds + 1.0) ** 2
    uu = np.zeros_like(ds)
    uu[:, 1:k] = tk[:, 1:k] * np.exp(-ds[:, 1:k] ** 2)
    uu[:, k:] = tk[:, k:] * np.exp(-(ds[:, k:] ** 2) * f1 ** 2)
    u = np.zeros((n, n))
    np.put_along_axis(u, order, uu, axis=1)

    # shared-neighbour similarity, gated by the two k-th distances
    nb = order[:, 1:k + 1]
    adj = np.zeros((n, n), dtype=np.float32)
    np.put_along_axis(adj, nb, 1.0, axis=1)
    shared = adj @ adj.T
    dk = ds[:, k]
    valid = (dk[:, None] + dk[None, :]) >= D
    a2 = np.where(valid & (shared > 0), 2.0 * shared, 0.0) / k

    dd = a2 * u
    dd = np.nan_to_num(dd, nan=0.0, posinf=0.0, neginf=0.0)

    # delta to the nearest higher-density point
    ordrho = np.argsort(-rho, kind="stable")
    delta = np.zeros(n)
    nneigh = np.zeros(n, dtype=int)
    for ii in range(1, n):
        p = ordrho[ii]
        prev = ordrho[:ii]
        d = D[p, prev]
        j = int(np.argmin(d))
        delta[p] = d[j]
        nneigh[p] = prev[j]
    delta[ordrho[0]] = float(delta.max())

    def _mm(v):
        lo, hi = float(v.min()), float(v.max())
        return np.zeros_like(v) if hi - lo < 1e-12 else (v - lo) / (hi - lo)

    gamma = _mm(rho) * _mm(delta)
    centers = np.argsort(-gamma, kind="stable")[:KK]

    dd = dd.copy()
    np.fill_diagonal(dd, 0.0)
    cl = -np.ones(n, dtype=int)
    cl[centers] = np.arange(1, KK + 1)
    dd[centers, :] = 0.0

    while True:
        c = np.flatnonzero(cl > 0)
        if c.size == 0:
            break
        if dd[:, c].max() <= 0.0:
            break
        while True:
            sub = dd[:, c]
            cur = sub.max()
            if cur <= 0.0:
                break
            ai, bi = np.unravel_index(int(np.argmax(sub)), sub.shape)
            if cl[ai] < 0:
                cl[ai] = cl[c[bi]]
                dd[ai, :] = 0.0
                break
            dd[ai, c[bi]] = 0.0
        if cl.min() == 1:
            break
        if dd.max() <= 0.0:
            break

    if int((cl > 0).sum()) < n - 1:
        for i in ordrho:
            if cl[i] == -1:
                cl[i] = cl[nneigh[i]]
    return cl


def geodesic_scaled(D, X):
    """The published normalisation, applied to a metric instead of coordinates.

    `libsvmscale` maps each coordinate to [0, 1] before `pdist`, so the wrapper
    sees distances on the scale of one frame span.  Dividing the geodesic
    matrix by the longer side of the bounding box reproduces that scale; the
    scenes are square, so the two axes have the same span and no anisotropy is
    introduced.
    """
    X = np.asarray(X, float)
    span = float(max(np.ptp(X[:, 0]), np.ptp(X[:, 1])))
    return np.asarray(D, float) / span
