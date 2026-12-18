"""Other clustering families behind the same barrier-aware metric.

OD-DBSCAN changes one thing with respect to DBSCAN: the Euclidean distance is
replaced by the shortest path that does not cross the barrier.  That change is
not specific to DBSCAN, and a reader is entitled to ask whether the comparison
in Section 4.6 is a comparison of *methodologies* or merely of one baseline
that happened to be chosen.  This module answers that by running the same
substitution inside three other families:

  OPTICS        variable density, no eps -- does the single eps of DBSCAN
                handicap it on scenes whose density varies along the shore?
  average link  agglomerative clustering on the geodesic metric -- a
                hierarchical partition rather than a density one
  spectral      k-way graph cut on a k-nearest-neighbour graph built in
                geodesic space -- a partition that only sees connectivity

All three consume the same precomputed matrix `obstacle_dbscan.geodesic_matrix`
builds, so the barrier enters every method through exactly the same object, and
all of them are polygonised with the same alpha-shape routine as the point
baselines in `adapters.py`.  Nothing here is tuned by hand: each family is
searched over its own grid, with the objective the rest of the experiment uses.

The Euclidean DBSCAN is kept beside them as the barrier-blind control: it is
the same algorithm as OD-DBSCAN with the metric left alone, so the pair
isolates what the constraint is worth without changing anything else.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# geodesic OPTICS
# --------------------------------------------------------------------------- #
def run_od_optics(X, params, D):
    """OPTICS on the obstructed-distance matrix.

    `cluster_method="xi"` is used rather than the DBSCAN-style extraction
    because the steepness criterion is what makes OPTICS independent of a
    global eps; the precomputed metric is accepted by both.
    """
    from sklearn.cluster import OPTICS
    import warnings

    ms = int(params["min_samples"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = OPTICS(min_samples=ms, xi=float(params["xi"]),
                   min_cluster_size=int(params.get("min_cluster_size", ms)),
                   cluster_method="xi", metric="precomputed", n_jobs=1)
        lab = o.fit_predict(D)
    return np.asarray(lab, int)


# --------------------------------------------------------------------------- #
# geodesic agglomerative
# --------------------------------------------------------------------------- #
def run_od_agglomerative(X, k, params, D):
    """Average-link agglomerative clustering on the geodesic metric."""
    from sklearn.cluster import AgglomerativeClustering

    m = AgglomerativeClustering(n_clusters=int(k), metric="precomputed",
                                linkage=str(params.get("linkage", "average")))
    return np.asarray(m.fit_predict(D), int)


# --------------------------------------------------------------------------- #
# geodesic spectral
# --------------------------------------------------------------------------- #
def _geodesic_affinity(D, n_neighbors):
    """Symmetric kNN affinity in geodesic space, self-tuning bandwidth.

    Two points on opposite banks have geodesic distance comparable to the
    detour around the barrier, so their affinity is ~0 and the graph has one
    component per bank.  The bandwidth is the median k-th neighbour distance,
    which removes the only free scale.
    """
    D = np.asarray(D, float)
    n = D.shape[0]
    nn = int(min(max(2, n_neighbors), n - 1))
    order = np.argsort(D, axis=1)[:, 1:nn + 1]
    rows = np.repeat(np.arange(n), nn)
    d = D[rows, order.ravel()]
    sigma = float(np.median(d))
    sigma = sigma if sigma > 1e-9 else 1.0
    W = np.zeros((n, n), float)
    W[rows, order.ravel()] = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)
    return W


def run_od_spectral(X, k, params, D):
    """Spectral clustering on the geodesic kNN graph."""
    from sklearn.cluster import SpectralClustering
    import warnings

    W = _geodesic_affinity(D, int(params.get("n_neighbors", 20)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SpectralClustering(n_clusters=int(k), affinity="precomputed",
                               assign_labels="kmeans", random_state=0,
                               n_init=10)
        lab = m.fit_predict(W)
    return np.asarray(lab, int)


# --------------------------------------------------------------------------- #
# barrier-blind control
# --------------------------------------------------------------------------- #
def run_dbscan_euclid(X, params):
    """Plain DBSCAN: the same algorithm, Euclidean metric."""
    from sklearn.cluster import DBSCAN

    return np.asarray(DBSCAN(eps=float(params["eps"]),
                             min_samples=int(params["min_samples"])).fit_predict(X), int)


# --------------------------------------------------------------------------- #
# grids
# --------------------------------------------------------------------------- #
GRIDS = {
    "OD-DBSCAN": [dict(eps=float(e), min_samples=int(m))
                  for e in range(1, 21) for m in range(2, 47, 6)],
    # the steepness threshold has to reach 0.3: below it the xi extraction
    # returns 20-50 micro-clusters on a uniformly sampled shore, and the grid
    # would be judged on a regime no practitioner would keep
    "OD-OPTICS": [dict(min_samples=int(m), xi=float(x), min_cluster_size=int(m))
                  for m in (5, 8, 12, 20, 30)
                  for x in (0.05, 0.1, 0.2, 0.3, 0.4)],
    # k starts at 1: the passage has a single land component, and a grid that
    # cannot express "one region" would force those two families to split it
    "OD-Agglo": [dict(k=k, linkage=l)
                 for k in (1, 2, 3, 4, 5, 6)
                 for l in ("average", "complete", "single")],
    "OD-Spectral": [dict(k=k, n_neighbors=n)
                    for k in (1, 2, 3, 4, 5, 6) for n in (10, 20, 30, 50)],
    "DBSCAN-Euclid": [dict(eps=float(e), min_samples=int(m))
                      for e in range(1, 21) for m in range(2, 47, 6)],
}


def run(name, X, k_true, params, D=None):
    """Dispatch.  Returns labels only; polygonisation stays with adapters."""
    if name == "OD-DBSCAN":
        from obstacle_dbscan import run_od_dbscan
        return np.asarray(run_od_dbscan(X, params, None, D=D), int)
    if name == "OD-OPTICS":
        return run_od_optics(X, params, D)
    if name == "OD-Agglo":
        return run_od_agglomerative(X, int(params.get("k", k_true)), params, D)
    if name == "OD-Spectral":
        return run_od_spectral(X, int(params.get("k", k_true)), params, D)
    if name == "DBSCAN-Euclid":
        return run_dbscan_euclid(X, params)
    raise ValueError(name)


GEO = ("OD-DBSCAN", "OD-OPTICS", "OD-Agglo", "OD-Spectral")
