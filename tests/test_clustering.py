"""Tests for the clustering metrics, the back-ends and the shared embedding."""

from __future__ import annotations

import numpy as np
import pytest

from msocd.clustering import (CLUSTERERS, EmbeddingConfig, cluster, embed,
                              select_k)
from msocd.metrics import (clustering_accuracy, evaluate_clustering,
                           pairwise_ari, safe_silhouette, tv_distance)
from msocd.stability import bootstrap_interval, subsample_stability

RNG = np.random.default_rng(11)


def _blobs(n_per=60, d=8, k=3, spread=0.6, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(k, d)) * 4.0
    X = np.vstack([rng.normal(centres[i], spread, size=(n_per, d)) for i in range(k)])
    y = np.repeat(np.arange(k), n_per)
    return X, y


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #


def test_clustering_accuracy_is_permutation_invariant():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert clustering_accuracy(y, np.array([0, 0, 1, 1, 2, 2])) == 1.0
    assert clustering_accuracy(y, np.array([2, 2, 0, 0, 1, 1])) == 1.0
    assert clustering_accuracy(y, np.array([0, 0, 0, 1, 1, 1])) == pytest.approx(4 / 6)


def test_clustering_accuracy_handles_extra_and_missing_clusters():
    y = np.array([0, 0, 1, 1])
    assert clustering_accuracy(y, np.array([0, 0, 0, 1])) == pytest.approx(0.75)
    assert 0.0 <= clustering_accuracy(y, np.array([5, 5, 5, 5])) <= 1.0


def test_evaluate_clustering_returns_all_indices():
    X, y = _blobs(seed=1)
    labels = cluster(X, "kmeans", 3, seed=0)
    scores = evaluate_clustering(y, labels)
    for key in ("acc", "nmi", "ari", "n_clusters_found"):
        assert key in scores
    assert scores["acc"] > 0.9
    assert scores["n_clusters_found"] == 3


def test_pairwise_ari_is_one_for_identical_labellings():
    labels = [np.array([0, 1, 1, 2]), np.array([2, 0, 0, 1]), np.array([1, 2, 2, 0])]
    assert pairwise_ari(labels) == pytest.approx(1.0)
    assert np.isnan(pairwise_ari([labels[0]]))


def test_safe_silhouette_subsamples_and_guards():
    X, y = _blobs(seed=2)
    assert safe_silhouette(X, y) > 0.5
    assert np.isnan(safe_silhouette(X, np.zeros(len(X), dtype=int)))


def test_tv_distance_shape_mismatch_raises():
    with pytest.raises(ValueError):
        tv_distance(np.zeros(3), np.zeros(4))


# --------------------------------------------------------------------------- #
# embedding and back-ends
# --------------------------------------------------------------------------- #


def test_embed_standardises_and_reduces():
    X = RNG.normal(size=(200, 40)) @ RNG.normal(size=(40, 12))
    Z = embed(X, EmbeddingConfig(n_components=5, whiten=True), seed=0)
    assert Z.shape == (200, 5)
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-8)
    # PCA whitening standardises with the ddof=1 variance, so the population
    # standard deviation is sqrt((n-1)/n) rather than exactly one.
    assert np.allclose(Z.std(axis=0, ddof=1), 1.0, atol=1e-6)


def test_embed_survives_constant_coordinates():
    X = np.hstack([np.zeros((50, 3)), RNG.normal(size=(50, 4))])
    Z = embed(X, EmbeddingConfig(n_components=3), seed=0)
    assert np.isfinite(Z).all()


@pytest.mark.parametrize("method", sorted(CLUSTERERS))
def test_every_backend_recovers_separated_blobs(method):
    X, y = _blobs(seed=3)
    labels = cluster(X, method, 3, seed=0)
    assert labels.shape == (len(X),)
    assert np.unique(labels).size == 3
    assert clustering_accuracy(y, labels) > 0.85


def test_cluster_rejects_unknown_method_and_small_k():
    X, _ = _blobs(seed=4)
    with pytest.raises(KeyError):
        cluster(X, "not-a-method", 3)
    with pytest.raises(ValueError):
        cluster(X, "kmeans", 1)


def test_select_k_finds_the_true_number_of_groups():
    X, _ = _blobs(k=4, seed=5)
    choice = select_k(X, method="kmeans", k_grid=tuple(range(2, 9)), seed=0)
    assert choice.k == 4
    assert set(choice.scores) == set(range(2, 9))
    bic = select_k(X, method="kmeans", k_grid=tuple(range(2, 9)),
                   criterion="bic", seed=0)
    assert bic.k == 4


# --------------------------------------------------------------------------- #
# stability
# --------------------------------------------------------------------------- #


def test_subsample_stability_is_high_for_separated_blobs():
    X, _ = _blobs(k=3, seed=6)
    result = subsample_stability(X, "kmeans", 3, n_pairs=5, seed=0)
    assert result.mean_ari > 0.9
    assert result.n_pairs == 5


def test_subsample_stability_is_low_for_pure_noise():
    X = RNG.normal(size=(300, 5))
    result = subsample_stability(X, "kmeans", 6, n_pairs=5, seed=0)
    assert result.mean_ari < 0.6


def test_bootstrap_interval_brackets_the_mean():
    values = RNG.normal(1.0, 0.2, size=200)
    lo, hi = bootstrap_interval(values, seed=0)
    assert lo < values.mean() < hi
