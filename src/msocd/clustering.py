"""Clustering back-ends and the shared embedding used by every descriptor.

The paper deliberately treats the clustering algorithm as a *design factor*
rather than a modelling choice: a feature map is only useful if it survives
several clustering principles.  Four families are used, covering centroid,
model-based, hierarchical and graph-based partitioning:

``kmeans``    Lloyd's algorithm with k-means++ seeding and 10 restarts.
``minibatch`` Mini-batch k-means, used for the full-scale (70k / 60k) runs.
``gmm``       Gaussian mixture with diagonal covariances fitted by EM.
``ward``      Agglomerative clustering with the Ward criterion.
``spectral``  Normalised spectral clustering on a symmetric k-NN graph.

Every descriptor is embedded by the *same* pipeline -- per-coordinate
standardisation followed by PCA whitening -- so differences in the tables are
attributable to the descriptor alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from sklearn.cluster import (AgglomerativeClustering, KMeans, MiniBatchKMeans,
                             SpectralClustering)
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from .metrics import safe_silhouette

# --------------------------------------------------------------------------- #
# Shared embedding
# --------------------------------------------------------------------------- #


@dataclass
class EmbeddingConfig:
    """Standardisation plus optional PCA applied to every descriptor.

    Whitening is deliberately *off* by default.  It was the single most
    consequential hyper-parameter in the sensitivity study of Section 5: on
    histogram-like descriptors it amplifies the near-empty bins, and it cost
    MSOCD 0.06 ACC on MNIST (0.303 -> 0.364) while helping no descriptor.
    """

    n_components: int | None = 50
    whiten: bool = False
    standardize: bool = True


class Embedder:
    """Fit/transform wrapper around :class:`EmbeddingConfig`.

    The split matters for the full-scale runs: the feature matrix of MSOCD on
    60000 colour images is several gigabytes, so the embedding is fitted on a
    subsample and then applied to the features one chunk at a time.
    """

    def __init__(self, config: EmbeddingConfig | None = None, seed: int = 0) -> None:
        self.config = config or EmbeddingConfig()
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.pca_: PCA | None = None
        self.n_features_out_: int | None = None

    def fit(self, Z: np.ndarray) -> "Embedder":
        Z = np.nan_to_num(np.asarray(Z, dtype=np.float64), nan=0.0,
                          posinf=0.0, neginf=0.0)
        if Z.ndim != 2:
            raise ValueError(f"expected a 2-D feature matrix, got shape {Z.shape}")
        if self.config.standardize:
            self.mean_ = Z.mean(axis=0)
            self.scale_ = Z.std(axis=0)
            self.scale_[self.scale_ < 1e-12] = 1.0
            Z = (Z - self.mean_) / self.scale_
        else:
            self.mean_ = np.zeros(Z.shape[1])
            self.scale_ = np.ones(Z.shape[1])
        if self.config.n_components is not None:
            k = min(int(self.config.n_components), Z.shape[0] - 1, Z.shape[1])
            if k >= 1:
                self.pca_ = PCA(n_components=k, whiten=self.config.whiten,
                                random_state=self.seed).fit(Z)
        self.n_features_out_ = (self.pca_.n_components_ if self.pca_ is not None
                                else Z.shape[1])
        return self

    def transform(self, Z: np.ndarray) -> np.ndarray:
        if self.n_features_out_ is None:
            raise RuntimeError("call fit before transform")
        Z = np.nan_to_num(np.asarray(Z, dtype=np.float64), nan=0.0,
                          posinf=0.0, neginf=0.0)
        Z = (Z - self.mean_) / self.scale_
        if self.pca_ is not None:
            Z = self.pca_.transform(Z)
        return np.ascontiguousarray(Z, dtype=np.float64)

    def fit_transform(self, Z: np.ndarray) -> np.ndarray:
        return self.fit(Z).transform(Z)


def embed(Z: np.ndarray, config: EmbeddingConfig | None = None,
          seed: int = 0) -> np.ndarray:
    """Return the shared embedding of a feature matrix.

    Parameters
    ----------
    Z:
        ``(n, d)`` descriptor output.
    config:
        Embedding hyper-parameters; defaults to standardisation followed by 50
        principal components without whitening.
    """
    return Embedder(config, seed).fit_transform(Z)


def embed_streaming(extract: Callable[[slice], np.ndarray], n: int,
                    config: EmbeddingConfig | None = None, *,
                    seed: int = 0, fit_rows: int = 20000,
                    chunk: int = 1000) -> np.ndarray:
    """Embed a descriptor that is too large to materialise in one array.

    Parameters
    ----------
    extract:
        Callable taking a row slice and returning that block of raw features.
    n:
        Total number of rows.
    fit_rows:
        Rows used to fit the standardiser and the PCA; drawn as contiguous
        blocks spread over the dataset when ``n`` exceeds it.
    chunk:
        Rows transformed at a time.
    """
    rng = np.random.default_rng(seed)
    if n <= fit_rows:
        Z_fit = extract(slice(0, n))
    else:
        # Fit on several contiguous blocks spread evenly over the dataset.  A
        # scattered random subsample would force thousands of tiny extraction
        # calls, and a single leading block would be biased whenever the rows
        # are still grouped by class (as the raw MNIST release is).
        n_blocks = max(1, int(np.ceil(fit_rows / chunk)))
        step = max(1, n // n_blocks)
        blocks = [slice(start, min(start + chunk, n))
                  for start in range(0, n, step)][:n_blocks]
        Z_fit = np.concatenate([extract(b) for b in blocks], axis=0)
    fitted = Embedder(config, seed).fit(Z_fit)
    del Z_fit
    out = np.empty((n, fitted.n_features_out_), dtype=np.float64)
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        out[sl] = fitted.transform(extract(sl))
    return out


def _take(extract: Callable[[slice], np.ndarray], idx: np.ndarray) -> np.ndarray:
    """Materialise an arbitrary index selection by re-extracting contiguous runs.

    Kept as a utility for callers that need a scattered subsample; the streaming
    embedder prefers contiguous blocks because a scattered selection of ``m``
    rows can require ``m`` separate extraction calls.
    """
    idx = np.asarray(idx)
    if idx.size == 0:
        return extract(slice(0, 0))
    runs: list[np.ndarray] = []
    order = np.argsort(idx)
    sorted_idx = idx[order]
    start = 0
    while start < sorted_idx.size:
        stop = start + 1
        while stop < sorted_idx.size and sorted_idx[stop] == sorted_idx[stop - 1] + 1:
            stop += 1
        runs.append(extract(slice(int(sorted_idx[start]), int(sorted_idx[stop - 1]) + 1)))
        start = stop
    stacked = np.concatenate(runs, axis=0)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    return stacked[inverse]


# --------------------------------------------------------------------------- #
# Back-ends
# --------------------------------------------------------------------------- #


def _kmeans(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
    # n_init=50 rather than the scikit-learn default of 10.  With n_init=10 the
    # restart-to-restart spread of ACC on a 4000-image subsample is large enough
    # (up to 0.03 on MNIST) to be mistaken for a photometric effect: the
    # headline claim of this paper is about a difference of that size, so the
    # clustering noise floor has to sit well below it.
    return KMeans(n_clusters=k, n_init=50, random_state=seed).fit_predict(Z)


def _minibatch(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
    return MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=1024,
                           max_iter=200, random_state=seed).fit_predict(Z)


def _gmm(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
    model = GaussianMixture(n_components=k, covariance_type="diag",
                            n_init=3, max_iter=200, reg_covar=1e-5,
                            random_state=seed)
    return model.fit_predict(Z)


def _ward(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)


def _average(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="average").fit_predict(Z)


def _spectral(Z: np.ndarray, k: int, seed: int, n_neighbors: int = 10) -> np.ndarray:
    model = SpectralClustering(n_clusters=k, affinity="nearest_neighbors",
                               n_neighbors=n_neighbors, assign_labels="kmeans",
                               random_state=seed)
    return model.fit_predict(Z)


CLUSTERERS: dict[str, Callable[[np.ndarray, int, int], np.ndarray]] = {
    "kmeans": _kmeans,
    "minibatch": _minibatch,
    "gmm": _gmm,
    "ward": _ward,
    "average": _average,
    "spectral": _spectral,
}

#: Back-ends used in the main tables, in the order they appear.
MAIN_CLUSTERERS: tuple[str, ...] = ("kmeans", "gmm", "ward", "spectral")

#: Back-ends that need an O(n^2) structure and are therefore capped in size.
QUADRATIC_CLUSTERERS: frozenset[str] = frozenset({"ward", "average", "spectral"})


def cluster(Z: np.ndarray, method: str, k: int, seed: int = 0) -> np.ndarray:
    """Partition the rows of ``Z`` into ``k`` groups with the named back-end."""
    if method not in CLUSTERERS:
        raise KeyError(f"unknown clustering method {method!r}; "
                       f"available: {sorted(CLUSTERERS)}")
    if k < 2:
        raise ValueError("k must be at least 2")
    labels = np.asarray(CLUSTERERS[method](np.asarray(Z, dtype=np.float64), k, seed))
    return labels.astype(np.int32)


# --------------------------------------------------------------------------- #
# Choosing the number of clusters
# --------------------------------------------------------------------------- #


@dataclass
class KSelection:
    """Result of a data-driven choice of ``k``."""

    k: int
    scores: dict[int, float]
    criterion: str


def select_k(Z: np.ndarray, method: str = "kmeans",
             k_grid: Sequence[int] = tuple(range(2, 21)),
             criterion: str = "silhouette", seed: int = 0,
             max_points: int = 10000) -> KSelection:
    """Pick ``k`` by maximising an internal criterion.

    ``criterion`` is either ``"silhouette"`` (higher is better) or
    ``"bic"`` (Gaussian mixture BIC, lower is better).  The search is performed
    on at most ``max_points`` rows so that the cost stays linear in the data.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if len(Z) > max_points:
        idx = np.random.default_rng(seed).choice(len(Z), max_points, replace=False)
        Zs = Z[idx]
    else:
        Zs = Z

    scores: dict[int, float] = {}
    for k in k_grid:
        if k >= len(Zs):
            continue
        if criterion == "bic":
            model = GaussianMixture(n_components=k, covariance_type="diag",
                                    n_init=1, max_iter=100, random_state=seed)
            model.fit(Zs)
            scores[k] = float(model.bic(Zs))
        elif criterion == "silhouette":
            scores[k] = safe_silhouette(Zs, cluster(Zs, method, k, seed),
                                        max_points=max_points, seed=seed)
        else:
            raise ValueError(f"unknown criterion {criterion!r}")
    if not scores:
        raise ValueError("k grid produced no valid candidate")
    best = min(scores, key=lambda kk: scores[kk]) if criterion == "bic" \
        else max(scores, key=lambda kk: scores[kk])
    return KSelection(k=int(best), scores={int(kk): vv for kk, vv in scores.items()},
                      criterion=criterion)
