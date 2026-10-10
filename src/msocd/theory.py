"""Numerical verification of the two theoretical claims about MSOCD.

Theorem 1 (exact invariance)
    For every strictly increasing ``g`` and every image ``I``,
    ``MSOCD(g(I)) == MSOCD(I)``.  Verified here against a battery of tone maps
    evaluated in floating point, and contrasted with their 8-bit quantisations,
    for which the exact statement no longer applies.

Theorem 2 (stability under bounded perturbations)
    Let ``I`` and ``I~`` satisfy ``||I - I~||_inf <= eps``.  A ``2 x 2`` block can
    change its ordinal pattern only if it contains a pair of pixels whose
    intensities differ by at most ``2 eps``.  Writing ``A_eps`` for that event,

        ``|| p_hat - p_tilde ||_TV  <=  change_rate  <=  P[A_eps]``

    and, when the intensities have a marginal density bounded by ``M``,

        ``P[A_eps]  <=  6 * 4 * M * eps = 24 M eps``.

    :func:`flip_bound_experiment` measures all four quantities on a real grid,
    which both validates the inequality chain and shows how conservative the
    union bound is.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .descriptors import BLOCK_CODES, stable_ranks4
from .metrics import tv_distance
from .utils import chunks

_CODE_WEIGHTS = np.array([64, 16, 4, 1], dtype=np.int32)


# --------------------------------------------------------------------------- #
# block pattern machinery (shared with the descriptor)
# --------------------------------------------------------------------------- #


def block_codes(grid: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Ordinal pattern index (0..23) of every ``2 x 2`` block of ``grid``.

    Returns an ``(n, (h-1)*(w-1))`` int8 array whose entries index
    :data:`msocd.descriptors.BLOCK_CODES`.
    """
    grid = np.asarray(grid)
    if grid.ndim == 2:
        grid = grid[None, :, :]
    n, h, w = grid.shape
    if h < 2 or w < 2:
        raise ValueError("grid too small for 2x2 blocks")
    lookup = np.full(256, -1, dtype=np.int8)
    lookup[BLOCK_CODES] = np.arange(BLOCK_CODES.size, dtype=np.int8)
    out = np.empty((n, (h - 1) * (w - 1)), dtype=np.int8)
    for sl in chunks(n, chunk):
        g = grid[sl]
        m = g.shape[0]
        nb = (h - 1) * (w - 1)
        stacked = np.empty((m * nb, 4), dtype=np.float64)
        stacked[:, 0] = g[:, :-1, :-1].reshape(-1)
        stacked[:, 1] = g[:, :-1, 1:].reshape(-1)
        stacked[:, 2] = g[:, 1:, :-1].reshape(-1)
        stacked[:, 3] = g[:, 1:, 1:].reshape(-1)
        codes = stable_ranks4(stacked).astype(np.int32) @ _CODE_WEIGHTS
        out[sl] = lookup[codes].reshape(m, nb)
    return out


def block_histogram_from_codes(codes: np.ndarray) -> np.ndarray:
    """Histogram of pattern indices, one row per image."""
    n = codes.shape[0]
    counts = np.zeros((n, BLOCK_CODES.size), dtype=np.float64)
    for i in range(n):
        counts[i] = np.bincount(codes[i].astype(np.int64),
                                minlength=BLOCK_CODES.size)
    return counts / codes.shape[1]


def ambiguous_mask(grid: np.ndarray, eps: float, chunk: int = 2048) -> np.ndarray:
    """Boolean mask, one entry per block: does it contain a pair within ``2 eps``?"""
    grid = np.asarray(grid)
    if grid.ndim == 2:
        grid = grid[None, :, :]
    n, h, w = grid.shape
    thr = 2.0 * float(eps)
    out = np.empty((n, (h - 1) * (w - 1)), dtype=bool)
    for sl in chunks(n, chunk):
        g = grid[sl]
        m = g.shape[0]
        vals = np.stack([g[:, :-1, :-1].reshape(m, -1),
                         g[:, :-1, 1:].reshape(m, -1),
                         g[:, 1:, :-1].reshape(m, -1),
                         g[:, 1:, 1:].reshape(m, -1)], axis=-1)
        bad = np.zeros(vals.shape[:2], dtype=bool)
        for i in range(4):
            for j in range(i + 1, 4):
                bad |= np.abs(vals[..., i] - vals[..., j]) <= thr
        out[sl] = bad
    return out


def block_value_stack(grid: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """The four intensities of every ``2 x 2`` block, shape ``(n, nb, 4)``."""
    grid = np.asarray(grid)
    if grid.ndim == 2:
        grid = grid[None, :, :]
    n, h, w = grid.shape
    out = np.empty((n, (h - 1) * (w - 1), 4), dtype=grid.dtype)
    for sl in chunks(n, chunk):
        g = grid[sl]
        m = g.shape[0]
        out[sl, :, 0] = g[:, :-1, :-1].reshape(m, -1)
        out[sl, :, 1] = g[:, :-1, 1:].reshape(m, -1)
        out[sl, :, 2] = g[:, 1:, :-1].reshape(m, -1)
        out[sl, :, 3] = g[:, 1:, 1:].reshape(m, -1)
    return out


def tie_free_block_mask(grid: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Boolean mask, one entry per block: are its four intensities all distinct?

    Ties matter for the *decreasing* maps of Remark 2.  Under a strictly
    decreasing ``g`` the ranks of a block are transformed to ``3 - rank`` only
    when the four values are distinct; for a tied block the stable tie-break by
    position is applied to a different value pattern, so the reversal is not
    reproduced.  Under the strictly *increasing* maps of Theorem 1 ties are
    harmless, because ``g`` preserves equality and therefore the tie-break too.
    """
    vals = block_value_stack(grid, chunk)
    free = np.ones(vals.shape[:2], dtype=bool)
    for i in range(4):
        for j in range(i + 1, 4):
            free &= vals[..., i] != vals[..., j]
    return free


def reversal_permutation() -> np.ndarray:
    """Permutation of pattern indices induced by reversing the order of a block.

    ``perm[i]`` is the index of the pattern obtained from pattern ``i`` by
    replacing every rank ``r`` with ``3 - r``.
    """
    perms = np.stack([(BLOCK_CODES // 64) % 4, (BLOCK_CODES // 16) % 4,
                      (BLOCK_CODES // 4) % 4, BLOCK_CODES % 4], axis=1)
    reversed_codes = (3 - perms) @ _CODE_WEIGHTS
    index_of = {int(code): i for i, code in enumerate(BLOCK_CODES)}
    return np.array([index_of[int(c)] for c in reversed_codes], dtype=np.int64)


def masked_block_histogram(codes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Block-pattern histogram computed only over the blocks where ``mask`` holds."""
    n = codes.shape[0]
    out = np.zeros((n, BLOCK_CODES.size), dtype=np.float64)
    for i in range(n):
        selected = codes[i][mask[i]].astype(np.int64)
        if selected.size:
            out[i] = np.bincount(selected, minlength=BLOCK_CODES.size) / selected.size
    return out


def no_tie_batch(n: int, h: int, w: int, seed: int = 0) -> np.ndarray:
    """Random images whose intensities are all distinct (so no tie can occur)."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(h * w).reshape(h, w).astype(np.float64)
                     for _ in range(n)], axis=0)


# --------------------------------------------------------------------------- #
# Theorem 1 -- exact invariance
# --------------------------------------------------------------------------- #


def invariance_deviations(extract, X: np.ndarray, maps: dict, *,
                          quantise: bool = False) -> dict[str, dict[str, float]]:
    """Maximum and mean absolute change of a descriptor under each map.

    Parameters
    ----------
    extract:
        Callable ``X -> (n, d)`` feature matrix (already fitted).
    X:
        Reference batch.
    maps:
        ``{name: callable}`` where each callable maps a batch to a batch.
    quantise:
        If True, the *8-bit* version of each map is used, i.e. the transformed
        image is rounded back to integers.  This is the realistic pipeline, and
        the exact invariance of Theorem 1 no longer applies.
    """
    X = np.asarray(X)
    Z0 = np.asarray(extract(X), dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for name, fn in maps.items():
        Xd = np.asarray(fn(X))
        if quantise:
            u = Xd.astype(np.float64)
            if X.dtype == np.uint8:
                # Accept maps that return either the unit interval or the
                # 0..255 scale; the previous version scaled by the *input* dtype
                # unconditionally, which saturated every 0..255 map to white.
                if u.size and float(np.nanmax(u)) <= 1.0 + 1e-9:
                    u = u * 255.0
                Xd = np.clip(np.rint(u), 0, 255).astype(np.uint8)
            else:
                Xd = u
        Z1 = np.asarray(extract(Xd), dtype=np.float64)
        dev = np.abs(Z1 - Z0)
        out[name] = {
            "max_abs": float(dev.max()),
            "mean_abs": float(dev.mean()),
            "rel_l2": float(np.linalg.norm(Z1 - Z0) /
                            max(np.linalg.norm(Z0), 1e-12)),
        }
    return out


# --------------------------------------------------------------------------- #
# Theorem 2 -- stability under bounded perturbations
# --------------------------------------------------------------------------- #


def estimate_density_bound(values: np.ndarray, bins: int = 512) -> float:
    """Upper bound on a marginal density, estimated from a fine histogram.

    The estimator is deliberately conservative: with a fine binning the maximum
    bin count is inflated by multinomial noise, so the returned value exceeds the
    true supremum of the density and the resulting bound ``24 M eps`` remains
    valid.  For a uniform field on ``[0, 1]`` the true supremum is 1 and the
    estimator typically returns about 1.2 to 2.1 depending on the bin count.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        return 1.0
    counts, _ = np.histogram(v, bins=bins, range=(lo, hi))
    width = (hi - lo) / bins
    return float(counts.max() / (counts.sum() * width))


def flip_bound_experiment(latent: np.ndarray, eps_grid: Sequence[float], *,
                          kind: str = "noise", seed: int = 0,
                          max_images: int = 200) -> dict[str, list[float]]:
    """Measure the inequality chain of Theorem 2 over a grid of ``eps``.

    Parameters
    ----------
    latent:
        Clean fields in ``[0, 1]``, shape ``(n, h, w)``.  Perturbations are
        applied on this scale, so ``eps`` is expressed in units of the full
        intensity range.
    eps_grid:
        Perturbation radii.
    kind:
        ``"noise"`` perturbs with ``Uniform(-eps, eps)``, giving
        ``||dI||_inf <= eps`` exactly.  ``"quantise"`` rounds to ``1/eps``
        levels, a deterministic bounded perturbation.

    Returns
    -------
    Dictionary of lists, one entry per ``eps``: ``tv`` (total variation between
    the block-pattern histograms), ``change_rate`` (fraction of blocks whose
    pattern changed), ``p_ambiguous`` (empirical ``P[A_eps]``), ``union_bound``
    (``6 * P[pair gap <= 2 eps]``) and ``density_bound`` (``min(1, 24 M eps)``).
    """
    rng = np.random.default_rng(seed)
    latent = np.asarray(latent, dtype=np.float64)
    if latent.ndim == 2:
        latent = latent[None, :, :]
    if len(latent) > max_images:
        idx = rng.choice(len(latent), max_images, replace=False)
        latent = latent[idx]

    clean_codes = block_codes(latent)
    clean_hist = block_histogram_from_codes(clean_codes)
    density = estimate_density_bound(latent)

    result: dict[str, list[float]] = {k: [] for k in
                                      ("eps", "tv", "change_rate", "p_ambiguous",
                                       "union_bound", "density_bound")}
    for eps in eps_grid:
        eps = float(eps)
        if kind == "noise":
            perturbed = np.clip(latent + rng.uniform(-eps, eps, size=latent.shape),
                                0.0, 1.0)
        elif kind == "quantise":
            levels = max(int(round(1.0 / eps)), 2)
            perturbed = np.rint(latent * (levels - 1)) / (levels - 1)
            eps = 0.5 / (levels - 1)
        else:
            raise ValueError(f"unknown kind {kind!r}")

        new_codes = block_codes(perturbed)
        new_hist = block_histogram_from_codes(new_codes)
        changed = (new_codes != clean_codes)

        bad = ambiguous_mask(latent, eps)
        del new_codes
        result["eps"].append(eps)
        result["tv"].append(float(tv_distance(clean_hist, new_hist, axis=1).mean()))
        result["change_rate"].append(float(changed.mean()))
        result["p_ambiguous"].append(float(bad.mean()))
        # Union bound: six pair events per block.  The bound uses the *per-pair*
        # probability, not the probability of the union, otherwise the factor six
        # would be applied twice.
        vals = np.stack([latent[:, :-1, :-1].reshape(len(latent), -1),
                         latent[:, :-1, 1:].reshape(len(latent), -1),
                         latent[:, 1:, :-1].reshape(len(latent), -1),
                         latent[:, 1:, 1:].reshape(len(latent), -1)], axis=-1)
        pair_events = [np.abs(vals[..., i] - vals[..., j]) <= 2.0 * eps
                       for i in range(4) for j in range(i + 1, 4)]
        per_pair = float(np.mean(np.stack(pair_events)))
        del vals, pair_events
        result["union_bound"].append(float(min(1.0, 6.0 * per_pair)))
        result["density_bound"].append(float(min(1.0, 24.0 * density * eps)))
    return result


def check_inequality_chain(measured: dict[str, list[float]],
                           tol: float = 1e-9) -> dict[str, bool]:
    """Check the inequality chain of Theorem 2 and of its corollary.

    The first three comparisons follow from Theorem 2 alone and must hold for any
    field.  The last one is the corollary, which additionally assumes i.i.d.
    intensities with a marginal density bounded by ``M``; it can fail when the
    field violates that assumption (for instance a normalised cosine texture has
    an arcsine-like marginal whose density is unbounded near 0 and 1), so it is
    reported separately rather than as part of the theorem.
    """
    tv = np.asarray(measured["tv"])
    cr = np.asarray(measured["change_rate"])
    pa = np.asarray(measured["p_ambiguous"])
    ub = np.asarray(measured["union_bound"])
    db = np.asarray(measured["density_bound"])
    return {
        "tv <= change_rate": bool(np.all(tv <= cr + tol)),
        "change_rate <= p_ambiguous": bool(np.all(cr <= pa + tol)),
        "p_ambiguous <= union_bound": bool(np.all(pa <= ub + tol)),
        "all_assumption_free": bool(np.all(tv <= cr + tol)
                                    and np.all(cr <= pa + tol)
                                    and np.all(pa <= ub + tol)),
        "union_bound <= density_bound (needs bounded density)":
            bool(np.all(ub <= db + 1e-6)),
    }
