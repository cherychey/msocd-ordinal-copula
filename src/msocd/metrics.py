"""Clustering evaluation metrics used throughout the paper.

The three headline indices are

``ACC``
    Best label-permutation accuracy, obtained from the Hungarian algorithm on the
    confusion matrix.  This is the standard index in the deep-clustering
    literature and is the only one of the three that is not invariant to
    relabelling *and* takes the class sizes into account.
``NMI``
    Normalised mutual information (arithmetic normalisation, ``sklearn`` default).
``ARI``
    Adjusted Rand index.

``pairwise_flip_rate`` and ``tv_distance`` implement the quantities that appear in
the stability theorem (Theorem 2) for the ordinal pattern histograms.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)


# --------------------------------------------------------------------------- #
# Agreement indices
# --------------------------------------------------------------------------- #


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Best permutation accuracy (Hungarian matching on the confusion matrix)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size != y_pred.size:
        raise ValueError("y_true and y_pred must have the same length")
    if y_true.size == 0:
        return float("nan")

    true_labels, true_idx = np.unique(y_true, return_inverse=True)
    pred_labels, pred_idx = np.unique(y_pred, return_inverse=True)
    confusion = np.zeros((true_labels.size, pred_labels.size), dtype=np.int64)
    np.add.at(confusion, (true_idx, pred_idx), 1)

    # linear_sum_assignment solves a square minimisation problem, so pad the
    # (possibly rectangular) confusion matrix with a constant cost.  The padding
    # must be read back with bounds checks: a clustering that finds fewer groups
    # than there are classes yields assignments to the dummy rows/columns.
    n = max(confusion.shape)
    cost = np.full((n, n), int(confusion.max()), dtype=np.int64)
    cost[:confusion.shape[0], :confusion.shape[1]] = confusion.max() - confusion
    rows, cols = linear_sum_assignment(cost)
    matched = 0
    for row, col in zip(rows.tolist(), cols.tolist()):
        if row < confusion.shape[0] and col < confusion.shape[1]:
            matched += int(confusion[row, col])
    return float(matched) / float(y_true.size)


def evaluate_clustering(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """ACC, NMI, ARI and the realised number of clusters in one dictionary."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_pred = int(np.unique(y_pred).size)
    out = {
        "acc": clustering_accuracy(y_true, y_pred),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "n_clusters_found": n_pred,
    }
    # Silhouette needs at least two non-empty clusters.
    if n_pred > 1 and n_pred < y_pred.size:
        out["_labels_for_silhouette"] = y_pred
    return out


def pairwise_ari(labels: list[np.ndarray]) -> float:
    """Mean pairwise ARI among several labellings of the same points."""
    if len(labels) < 2:
        return float("nan")
    vals = [adjusted_rand_score(labels[i], labels[j])
            for i in range(len(labels)) for j in range(i + 1, len(labels))]
    return float(np.mean(vals))


def safe_silhouette(Z: np.ndarray, labels: np.ndarray,
                    max_points: int = 10000, seed: int = 0) -> float:
    """Silhouette score, subsampled for speed when ``Z`` is large."""
    labels = np.asarray(labels)
    if np.unique(labels).size < 2:
        return float("nan")
    if len(Z) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(Z), size=max_points, replace=False)
        Z, labels = Z[idx], labels[idx]
    if np.unique(labels).size < 2:
        return float("nan")
    return float(silhouette_score(Z, labels))


# --------------------------------------------------------------------------- #
# Ordinal-histogram distances (Theorem 2)
# --------------------------------------------------------------------------- #


def tv_distance(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """Total variation distance ``0.5 * sum |p - q|`` along ``axis``."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {q.shape}")
    return 0.5 * np.abs(p - q).sum(axis=axis)


def block_ambiguous_probability(grid: np.ndarray, eps: float,
                                chunk: int = 512) -> float:
    """Monte-Carlo estimate of ``Pr[block contains a pair with gap <= 2*eps]``.

    This is the quantity ``P[A_eps]`` of Theorem 2: a ``2 x 2`` block can only
    change its ordinal pattern if two of its pixels are within ``2*eps`` of each
    other, so the total variation distance between the block-pattern histograms
    of ``I`` and of a perturbation with ``||dI||_inf <= eps`` cannot exceed it.
    """
    from .utils import chunks

    grid = np.asarray(grid)
    if grid.ndim == 2:
        grid = grid[None, :, :]
    n, h, w = grid.shape
    if h < 2 or w < 2:
        raise ValueError("grid too small for 2x2 blocks")
    thr = 2.0 * float(eps)
    n_blocks = (h - 1) * (w - 1)
    hits = 0
    total = 0
    for sl in chunks(n, chunk):
        g = grid[sl]
        vals = np.stack([g[:, :-1, :-1].reshape(g.shape[0], -1),
                         g[:, :-1, 1:].reshape(g.shape[0], -1),
                         g[:, 1:, :-1].reshape(g.shape[0], -1),
                         g[:, 1:, 1:].reshape(g.shape[0], -1)], axis=-1)
        ambiguous = np.zeros(vals.shape[:2], dtype=bool)
        for i in range(4):
            for j in range(i + 1, 4):
                ambiguous |= np.abs(vals[..., i] - vals[..., j]) <= thr
        hits += int(ambiguous.sum())
        total += int(ambiguous.size)
    return hits / max(total, 1)
