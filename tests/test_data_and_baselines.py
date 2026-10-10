"""Tests for the data generators, the perturbation battery and the baselines."""

from __future__ import annotations

import numpy as np
import pytest

from msocd.baselines import BASELINES, BASELINE_ORDER
from msocd.datasets import (SYNTHETIC_CLASSES, stratified_subsample,
                            synthetic_textures)
from msocd.distortions import (DECREASING_MAPS, DISTORTIONS, MONOTONE_MAPS,
                               NON_MONOTONE_MAPS, apply_distortion)
from msocd.registry import (ABLATION_ORDER, MAIN_ORDER, descriptor_dimensionality,
                            is_msocd, make_extractor, to_gray)

RNG = np.random.default_rng(21)


# --------------------------------------------------------------------------- #
# datasets
# --------------------------------------------------------------------------- #


def test_synthetic_textures_shapes_and_balance():
    X, y, latent = synthetic_textures(n_per_class=7, size=24, seed=0)
    n_classes = len(SYNTHETIC_CLASSES)
    assert X.shape == (7 * n_classes, 24, 24)
    assert X.dtype == np.uint8
    assert latent.shape == X.shape
    assert np.bincount(y, minlength=n_classes).tolist() == [7] * n_classes
    assert 0.0 <= latent.min() and latent.max() <= 1.0


def test_synthetic_textures_are_reproducible():
    a = synthetic_textures(n_per_class=3, size=16, seed=42)[0]
    b = synthetic_textures(n_per_class=3, size=16, seed=42)[0]
    assert np.array_equal(a, b)


def test_stratified_subsample_is_balanced_and_unique():
    y = np.repeat(np.arange(10), 100)
    idx = stratified_subsample(y, 250, seed=0)
    assert idx.size == 250
    assert np.unique(idx).size == 250
    counts = np.bincount(y[idx], minlength=10)
    assert counts.min() >= 20 and counts.max() <= 30


def test_stratified_subsample_returns_everything_when_n_is_large():
    y = np.repeat(np.arange(3), 5)
    assert np.array_equal(stratified_subsample(y, 1000), np.arange(15))


# --------------------------------------------------------------------------- #
# distortions
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(MONOTONE_MAPS))
def test_monotone_maps_are_actually_increasing(name):
    """Every map in MONOTONE_MAPS must be strictly increasing on its domain."""
    x = np.arange(256, dtype=np.float64).reshape(1, 16, 16)
    fn = MONOTONE_MAPS[name]
    a = fn(x, np.random.default_rng(0))
    b = fn(x + 1.0, np.random.default_rng(0)) if name != "hist_equalisation" else None
    if b is None:  # histogram equalisation is built from integer images
        return
    # Compare only where both stay inside the valid range.
    finite = np.isfinite(a) & np.isfinite(b)
    assert np.all(b[finite] >= a[finite] - 1e-9)


@pytest.mark.parametrize("name", sorted(DISTORTIONS))
def test_every_distortion_preserves_shape_and_dtype(name):
    X = RNG.integers(0, 256, size=(4, 16, 16)).astype(np.uint8)
    Xd = apply_distortion(X, name, seed=0)
    assert Xd.shape == X.shape
    assert Xd.dtype == X.dtype
    assert np.isfinite(Xd.astype(np.float64)).all()


def test_distortion_registries_are_disjoint():
    keys = list(MONOTONE_MAPS) + list(DECREASING_MAPS) + list(NON_MONOTONE_MAPS)
    assert len(keys) == len(set(keys))
    assert set(DISTORTIONS) == set(keys)


def test_unknown_distortion_raises():
    with pytest.raises(KeyError):
        apply_distortion(np.zeros((2, 4, 4), dtype=np.uint8), "nope")


def test_histogram_equalisation_is_monotone_on_integer_images():
    X = np.tile(np.arange(256, dtype=np.uint8).reshape(16, 16), (2, 1, 1))
    out = apply_distortion(X, "hist_equalisation", seed=0)
    for row in out:
        flat = row.ravel()
        assert np.all(np.diff(flat.astype(int)) >= 0)


def test_per_image_gamma_differs_across_images():
    X = np.tile(np.arange(256, dtype=np.uint8).reshape(1, 16, 16), (6, 1, 1))
    out = apply_distortion(X, "per_image_gamma", seed=1)
    assert len({row.tobytes() for row in out}) > 1


# --------------------------------------------------------------------------- #
# baselines and registry
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", BASELINE_ORDER)
def test_baselines_produce_finite_matrices(name):
    X = RNG.integers(0, 256, size=(6, 16, 16)).astype(np.uint8)
    Z = BASELINES[name](X)
    assert Z.shape[0] == 6
    assert Z.shape[1] >= 1
    assert np.isfinite(Z).all()


def test_to_gray_uses_bt601_weights():
    X = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    X[..., 1] = 255                       # pure green
    assert to_gray(X)[0, 0, 0] == pytest.approx(round(0.587 * 255))


def test_to_gray_is_identity_for_single_channel():
    X = RNG.integers(0, 256, size=(3, 8, 8)).astype(np.uint8)
    assert np.array_equal(to_gray(X), X)


@pytest.mark.parametrize("name", MAIN_ORDER + ABLATION_ORDER)
def test_registry_extractors_run(name):
    shape = (16, 16, 3) if name == "msocd_rgb" else (16, 16)
    X = RNG.integers(0, 256, size=(4,) + shape).astype(np.uint8)
    Z = make_extractor(name)(X)
    assert Z.shape[0] == 4
    assert np.isfinite(Z).all()
    assert Z.shape[1] == descriptor_dimensionality(name, shape)


def test_registry_rejects_unknown_descriptor():
    with pytest.raises(KeyError):
        make_extractor("definitely-not-a-descriptor")


def test_is_msocd_classifies_names():
    assert is_msocd("msocd")
    assert is_msocd("msocd_k1")
    assert not is_msocd("hog")
