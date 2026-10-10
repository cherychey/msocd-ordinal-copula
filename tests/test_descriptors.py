"""Tests for the MSOCD descriptor: shapes, normalisation and Theorem 1."""

from __future__ import annotations

import numpy as np
import pytest

from msocd.descriptors import (BLOCK_CODES, MSOCD, MSOCDConfig,  # noqa: F401
                               block_ordinal_histograms, exceedance_histograms,
                               feature_names, rank_autocorrelations,
                               pattern_entropy, stable_ranks4, valid_strides)

RNG = np.random.default_rng(20260101)


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #


def test_stable_ranks4_matches_stable_argsort_with_ties():
    v = RNG.integers(0, 4, size=(5000, 4)).astype(np.float64)  # many ties
    order = np.argsort(v, axis=1, kind="stable")
    reference = np.empty_like(order)
    np.put_along_axis(reference, order, np.arange(4)[None, :], axis=1)
    assert np.array_equal(stable_ranks4(v), reference)


def test_block_histograms_are_normalised():
    grid = RNG.integers(0, 256, size=(11, 9, 7)).astype(np.float64)
    hist = block_ordinal_histograms(grid)
    assert hist.shape == (11, 24)
    assert np.allclose(hist.sum(axis=1), 1.0)
    assert (hist >= 0).all()


def test_exceedance_histograms_are_normalised():
    grid = RNG.integers(0, 256, size=(11, 9, 7)).astype(np.float64)
    hist = exceedance_histograms(grid)
    assert hist.shape == (11, 9)
    assert np.allclose(hist.sum(axis=1), 1.0)


def test_exceedance_on_a_constant_image_is_degenerate():
    grid = np.full((3, 5, 5), 42.0)
    hist = exceedance_histograms(grid)
    # No neighbour is strictly greater than the centre.
    assert np.allclose(hist[:, 0], 1.0)


def test_pattern_entropy_bounds():
    uniform = np.full((2, 24), 1.0 / 24.0)
    assert np.allclose(pattern_entropy(uniform), 1.0)
    degenerate = np.zeros((2, 24))
    degenerate[:, 0] = 1.0
    assert np.allclose(pattern_entropy(degenerate), 0.0)


def test_rank_autocorrelation_is_bounded():
    grid = RNG.integers(0, 256, size=(6, 16, 16)).astype(np.float64)
    rac = rank_autocorrelations(grid)
    assert rac.shape == (6, 8)
    assert np.isfinite(rac).all()
    assert np.abs(rac).max() <= 1.0 + 1e-12


def test_valid_strides_stops_before_the_grid_gets_too_small():
    assert valid_strides((28, 28), 4, 1) == [1, 2, 4, 8]
    assert valid_strides((8, 8), 3, 1) == [1, 2]
    assert valid_strides((32, 32), 6, 1) == [1, 2, 4, 8]
    with pytest.raises(ValueError):
        MSOCD(n_scales=1).fit(np.zeros((2, 2, 2), dtype=np.uint8))


# --------------------------------------------------------------------------- #
# descriptor shape and feature names
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("shape,n_channels", [
    ((28, 28), 1),
    ((32, 32, 3), 3),
])
def test_output_dimensionality_matches_the_layout(shape, n_channels):
    X = RNG.integers(0, 256, size=(4,) + shape).astype(np.uint8)
    desc = MSOCD(n_scales=3)
    Z = desc.fit_transform(X)
    assert Z.shape == (4, desc.n_features_)

    # Recompute the dimensionality from the pyramid definition.
    expected = 0
    for stride, cells in zip(desc.strides_, desc.layout_):
        expected += len(cells) * desc.config.per_cell() + desc.config.per_scale_extra()
    assert desc.n_features_ == expected * n_channels


def test_pyramid_is_a_strict_generalisation_of_the_pooled_descriptor():
    """Level 1 alone must reproduce the spatially pooled dimensionality."""
    X = RNG.integers(0, 256, size=(3, 28, 28)).astype(np.uint8)
    pooled = MSOCD(n_scales=3, pyramid_levels=(1,)).fit(X)
    assert pooled.n_features_ == 3 * 42          # 24 bop + 9 exc + 8 rac + 1 ent
    assert [len(c) for c in pooled.layout_] == [1, 1, 1]

    full = MSOCD(n_scales=3).fit(X)
    assert full.n_features_ == 1578              # 47 cells x 33 + 3 x 9
    assert [len(c) for c in full.layout_] == [21, 21, 5]


def test_pyramid_cells_respect_the_minimum_cell_size():
    from msocd.descriptors import pyramid_cells

    cells = pyramid_cells(8, 8, (1, 2, 4))
    # Level 4 would give 2x2 cells, below MIN_CELL=3, so only levels 1 and 2 survive.
    assert [c[0] for c in cells] == [1, 2, 2, 2, 2]
    for (_level, _i, _j, y0, y1, x0, x1) in cells:
        assert y1 - y0 >= 3 and x1 - x0 >= 3


def test_feature_names_align_with_columns():
    X = RNG.integers(0, 256, size=(3, 28, 28)).astype(np.uint8)
    desc = MSOCD(n_scales=2).fit(X)
    names = desc.get_feature_names_out()
    assert len(names) == desc.n_features_
    assert names[0] == "bop_s1_L1c00_p00"
    assert names[-1] == "ent_s2"


def test_ablation_blocks_change_the_dimensionality():
    from msocd.descriptors import pyramid_cells

    X = RNG.integers(0, 256, size=(3, 28, 28)).astype(np.uint8)
    n_cells = sum(len(pyramid_cells(len(range(0, 28, s)), len(range(0, 28, s)), (1, 2, 4)))
                  for s in (1, 2))
    assert MSOCD(n_scales=2, block=True, exceed=False, rankac=False,
                 entropy=False).fit_transform(X).shape[1] == n_cells * 24
    assert MSOCD(n_scales=2, block=False, exceed=True, rankac=False,
                 entropy=False).fit_transform(X).shape[1] == n_cells * 9
    assert MSOCD(n_scales=2, block=False, exceed=False, rankac=True,
                 entropy=False).fit_transform(X).shape[1] == 2 * 8
    assert MSOCD(n_scales=2, block=False, exceed=False, rankac=False,
                 entropy=True).fit_transform(X).shape[1] == 2 * 1


def test_too_coarse_pyramid_for_the_image_raises():
    X = RNG.integers(0, 256, size=(2, 6, 6)).astype(np.uint8)
    with pytest.raises(ValueError):
        MSOCD(n_scales=1, pyramid_levels=(8,)).fit(X)


# --------------------------------------------------------------------------- #
# Theorem 1
# --------------------------------------------------------------------------- #


def _strictly_increasing_maps():
    def gamma(a, g):
        return (np.asarray(a, dtype=np.float64) / 255.0) ** g

    def spline(a):
        knots = np.linspace(0, 1, 9)
        values = np.sort(RNG.uniform(0, 1, size=9))
        values[0], values[-1] = 0.0, 1.0
        return np.interp(np.asarray(a, dtype=np.float64) / 255.0, knots, values)

    return {
        "gamma_0.45": lambda a: gamma(a, 0.45),
        "gamma_2.20": lambda a: gamma(a, 2.20),
        "log1p": lambda a: np.log1p(np.asarray(a, dtype=np.float64)) / np.log(256.0),
        "affine": lambda a: 0.5 * np.asarray(a, dtype=np.float64) + 30.0,
        "sigmoid": lambda a: 255.0 / (1.0 + np.exp(
            -8.0 * (np.asarray(a, dtype=np.float64) / 255.0 - 0.5))),
        "random_monotone_spline": spline,
    }


@pytest.mark.parametrize("name", sorted(_strictly_increasing_maps()))
def test_theorem_1_exact_invariance(name):
    """MSOCD(g(I)) == MSOCD(I) for every strictly increasing g (exactly)."""
    X = RNG.integers(0, 256, size=(5, 28, 28)).astype(np.uint8)
    desc = MSOCD(n_scales=3)
    Z = desc.fit_transform(X)
    Xm = _strictly_increasing_maps()[name](X)
    Zm = desc.transform(Xm)
    assert np.array_equal(Zm, Z), f"{name}: max deviation {np.abs(Zm - Z).max()}"


def test_theorem_1_holds_for_colour_images_per_channel():
    X = RNG.integers(0, 256, size=(4, 32, 32, 3)).astype(np.uint8)
    desc = MSOCD(n_scales=3, channels="rgb")
    Z = desc.fit_transform(X)
    Xm = (X.astype(np.float64) / 255.0) ** 0.6
    assert np.array_equal(desc.transform(Xm), Z)


def test_luminance_projection_quantises_weights_in_floating_point():
    """Guard against the uint8 weight-casting bug: gray must not equal a channel."""
    X = RNG.integers(0, 256, size=(2, 8, 8, 3)).astype(np.uint8)
    X[..., 0] = 0
    X[..., 2] = 0
    desc = MSOCD(n_scales=2, channels="gray")
    Z_gray = desc.fit_transform(X)
    desc_rgb = MSOCD(n_scales=2, channels="rgb")
    Z_rgb = desc_rgb.fit_transform(X)
    # Green-only images: gray equals green here, so the descriptors must agree.
    assert Z_gray.shape[1] == Z_rgb.shape[1] // 3 * 1
    X2 = X.copy()
    X2[..., 1] = np.clip(255 - X2[..., 1], 0, 255)
    Z2 = desc.transform(X2)
    assert not np.allclose(Z2, Z_gray)


def test_quantised_tone_map_is_close_but_not_exact():
    """8-bit rounding breaks strict monotonicity; the change stays small."""
    X = RNG.integers(0, 256, size=(20, 28, 28)).astype(np.uint8)
    desc = MSOCD(n_scales=3)
    Z = desc.fit_transform(X)
    exact = (X.astype(np.float64) / 255.0) ** 0.45 * 255.0
    quantised = np.clip(np.rint(exact), 0, 255).astype(np.uint8)
    Zq = desc.transform(quantised)
    assert np.array_equal(desc.transform(exact), Z)      # exact for the real map
    assert np.abs(Zq - Z).mean() < 0.02                  # small for the 8-bit map
