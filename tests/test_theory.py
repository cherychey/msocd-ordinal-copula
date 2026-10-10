"""Tests for the theoretical claims: the stability chain and reversal behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from msocd.descriptors import BLOCK_CODES, MSOCD
from msocd.metrics import block_ambiguous_probability, tv_distance
from msocd.theory import (ambiguous_mask, block_codes, block_histogram_from_codes,
                          check_inequality_chain, estimate_density_bound,
                          flip_bound_experiment, invariance_deviations,
                          masked_block_histogram,
                          no_tie_batch, reversal_permutation, tie_free_block_mask)

RNG = np.random.default_rng(7)


def test_block_codes_agree_with_the_descriptor_histogram():
    grid = RNG.integers(0, 256, size=(5, 12, 9)).astype(np.float64)
    codes = block_codes(grid)
    reference = block_histogram_from_codes(codes)

    perm = np.array([np.argsort(g.ravel(), kind="stable") for g in grid]).reshape(
        len(grid), -1)
    # Rebuild the histogram directly from the descriptor primitive.
    from msocd.descriptors import block_ordinal_histograms

    assert np.allclose(block_ordinal_histograms(grid), reference)
    assert perm.shape[0] == len(grid)
    assert codes.shape == (5, 11 * 8)


def test_ambiguous_mask_flags_constant_images():
    grid = np.zeros((2, 6, 6))
    assert ambiguous_mask(grid, eps=1e-6).all()
    assert block_ambiguous_probability(grid, eps=1e-6) == pytest.approx(1.0)


def test_ambiguous_probability_increases_with_epsilon():
    grid = RNG.integers(0, 256, size=(20, 16, 16)).astype(np.float64) / 255.0
    prev = -1.0
    for eps in (0.0, 0.01, 0.05, 0.2):
        value = block_ambiguous_probability(grid, eps)
        assert value >= prev - 1e-12
        prev = value


def test_stability_chain_holds():
    """TV <= change rate <= P[A_eps] <= union bound <= density bound."""
    latent = RNG.random((40, 16, 16))
    eps_grid = np.array([0.5 / 255, 2 / 255, 8 / 255, 32 / 255])
    for kind in ("noise", "quantise"):
        measured = flip_bound_experiment(latent, eps_grid, kind=kind, seed=0)
        checks = check_inequality_chain(measured)
        assert all(checks.values()), (kind, checks)


def test_density_bound_is_a_conservative_upper_bound_for_a_uniform_field():
    """The histogram estimator is biased upward, so the bound stays valid."""
    estimate = estimate_density_bound(RNG.random(10000))
    assert estimate >= 1.0          # never below the true density of U(0, 1)
    assert estimate < 3.0           # and not uselessly loose


def test_tie_free_mask_matches_definition():
    grid = np.array([[[1.0, 2.0], [3.0, 4.0]],
                     [[1.0, 1.0], [3.0, 4.0]]])
    mask = tie_free_block_mask(grid)
    assert mask.shape == (2, 1)
    assert bool(mask[0, 0]) is True
    assert bool(mask[1, 0]) is False


def test_reversal_permutation_is_an_involution():
    perm = reversal_permutation()
    assert sorted(perm.tolist()) == list(range(len(BLOCK_CODES)))
    assert np.array_equal(perm[perm], np.arange(len(BLOCK_CODES)))


def test_reversal_is_exact_on_tie_free_images():
    """Remark 2: with no ties at all the reversal is exact for every block."""
    X = no_tie_batch(6, 12, 12, seed=3)
    perm = reversal_permutation()
    codes = block_codes(X)
    codes_inv = block_codes(X.max() - X)
    hist = block_histogram_from_codes(codes)
    hist_inv = block_histogram_from_codes(codes_inv)
    assert np.allclose(hist_inv[:, perm], hist)

    desc = MSOCD(n_scales=2, pyramid_levels=(1,))
    Z = desc.fit_transform(X)
    Zinv = desc.transform(X.max() - X)
    per_cell, extra = desc.config.per_cell(), desc.config.per_scale_extra()
    for s in range(len(desc.strides_)):
        base = s * (per_cell + extra)
        # Level-1 cell first: its 24 block-pattern coordinates reverse exactly.
        assert np.allclose(Zinv[:, base:base + 24][:, perm], Z[:, base:base + 24])
        rac = base + per_cell
        assert np.allclose(Zinv[:, rac:rac + 8], Z[:, rac:rac + 8])


def test_tie_free_restriction_removes_the_reversal_error():
    """On tied blocks the reversal fails; restricting to tie-free blocks is exact."""
    X = RNG.integers(0, 4, size=(8, 10, 10)).astype(np.float64)  # many ties
    perm = reversal_permutation()
    free = tie_free_block_mask(X)
    assert not free.all()

    codes = block_codes(X)
    codes_inv = block_codes(X.max() - X)
    restricted = masked_block_histogram(codes, free)
    restricted_inv = masked_block_histogram(codes_inv, free)
    assert np.allclose(restricted_inv[:, perm], restricted)


def test_histogram_of_an_empty_selection_is_zero():
    codes = block_codes(RNG.integers(0, 256, size=(2, 5, 5)))
    empty = np.zeros_like(codes, dtype=bool)
    assert np.allclose(masked_block_histogram(codes, empty), 0.0)


def test_tv_distance_properties():
    p = np.array([[0.5, 0.5, 0.0]])
    q = np.array([[0.0, 0.5, 0.5]])
    assert tv_distance(p, q) == pytest.approx(0.5)
    assert tv_distance(p, p) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# invariance_deviations
# --------------------------------------------------------------------------- #


def test_invariance_deviations_is_exact_for_a_real_valued_increasing_map():
    X = RNG.integers(0, 256, size=(6, 12, 12)).astype(np.uint8)
    desc = MSOCD(n_scales=2, pyramid_levels=(1,))
    desc.fit(X)
    extract = lambda Z: desc.transform(Z)  # noqa: E731

    def gamma_255(Z):
        return (Z.astype(np.float64) / 255.0) ** 0.45 * 255.0

    result = invariance_deviations(extract, X, {"gamma": gamma_255})
    assert result["gamma"]["max_abs"] == 0.0


def test_invariance_deviations_quantise_handles_both_output_ranges():
    """Regression: a map returning 0..255 must not be scaled again to white."""
    X = RNG.integers(0, 256, size=(6, 12, 12)).astype(np.uint8)
    desc = MSOCD(n_scales=2, pyramid_levels=(1,))
    desc.fit(X)

    def gamma_255(Z):
        return (Z.astype(np.float64) / 255.0) ** 0.45 * 255.0

    def gamma_unit(Z):
        return (Z.astype(np.float64) / 255.0) ** 0.45

    a = invariance_deviations(lambda Z: desc.transform(Z), X,
                              {"g": gamma_255}, quantise=True)["g"]
    b = invariance_deviations(lambda Z: desc.transform(Z), X,
                              {"g": gamma_unit}, quantise=True)["g"]
    assert a["max_abs"] == pytest.approx(b["max_abs"], abs=1e-12)
    # A saturated (all-white) transform would move the descriptor far more.
    assert a["mean_abs"] < 0.05
    assert a["rel_l2"] < 0.5
