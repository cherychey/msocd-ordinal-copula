"""Cluster stability by subsampling (Ben-Hur, Elisseeff and Guyon, 2002).

Two overlapping subsamples of size ``frac * n`` are drawn, the same clustering
algorithm is run on each, and the adjusted Rand index is computed on the points
the two subsamples share.  A descriptor whose clusters are reproducible attains
a high value; a descriptor that merely fits the sampling noise does not.

The same routine is used to build the sampling distribution of ACC, NMI and ARI
reported as bootstrap confidence intervals in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .clustering import cluster


@dataclass
class StabilityResult:
    mean_ari: float
    sd_ari: float
    n_pairs: int
    ari: np.ndarray

    def as_dict(self) -> dict:
        return {"mean_ari": self.mean_ari, "sd_ari": self.sd_ari,
                "n_pairs": self.n_pairs}


def subsample_stability(Z: np.ndarray, method: str, k: int, *, n_pairs: int = 30,
                        frac: float = 0.8, seed: int = 0,
                        max_points: int = 20000) -> StabilityResult:
    """Mean pairwise ARI between two subsample clusterings.

    Parameters
    ----------
    Z:
        Embedded feature matrix.
    method, k:
        Clustering back-end and number of clusters.
    n_pairs:
        Number of subsample pairs.  Each pair costs two clustering fits.
    frac:
        Subsample size as a fraction of ``n``.
    """
    Z = np.asarray(Z, dtype=np.float64)
    n = len(Z)
    m = max(2, int(round(frac * n)))
    if m >= n:
        m = n - 1
    rng = np.random.default_rng(seed)
    aris: list[float] = []
    for p in range(n_pairs):
        # Sorted indices are required: positional lookup below relies on
        # searchsorted, and an unsorted index array silently mis-aligns the two
        # labellings, which would deflate the stability estimate.
        a = np.sort(rng.choice(n, size=m, replace=False))
        b = np.sort(rng.choice(n, size=m, replace=False))
        common = np.intersect1d(a, b, assume_unique=True)
        if common.size < max(10, k):
            continue
        labels_a = cluster(Z[a], method, k, seed=seed + p)
        labels_b = cluster(Z[b], method, k, seed=seed + 1000 + p)
        pos_a = np.searchsorted(a, common)
        pos_b = np.searchsorted(b, common)
        aris.append(float(adjusted_rand_score(labels_a[pos_a], labels_b[pos_b])))
    arr = np.asarray(aris, dtype=np.float64)
    return StabilityResult(
        mean_ari=float(arr.mean()) if arr.size else float("nan"),
        sd_ari=float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        n_pairs=int(arr.size), ari=arr,
    )


def bootstrap_interval(values: np.ndarray, level: float = 0.95,
                       n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    return (float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha)))


def bootstrap_ci_of_metric(y_true: np.ndarray, y_pred: np.ndarray,
                           metric, n_boot: int = 500, level: float = 0.95,
                           seed: int = 0) -> tuple[float, float]:
    """Bootstrap interval for a clustering index by resampling the data points."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = y_true.size
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # A resample can miss whole clusters; guard the degenerate case.
        if np.unique(y_true[idx]).size < 2 or np.unique(y_pred[idx]).size < 2:
            vals[b] = np.nan
            continue
        vals[b] = metric(y_true[idx], y_pred[idx])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    alpha = (1.0 - level) / 2.0
    return (float(np.quantile(vals, alpha)), float(np.quantile(vals, 1 - alpha)))
