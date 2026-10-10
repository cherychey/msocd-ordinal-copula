"""Competing descriptors used as baselines and ablations.

All baselines consume a *grayscale* image batch of shape ``(n, h, w)``; the
experiment driver performs the luminance projection once so that every method
sees exactly the same pixels.  The MSOCD variants are built from the same
primitive blocks with one block removed, which isolates the contribution of each
block in the ablation table.

Registry
--------
``raw``        raw pixel intensities (the standard "pixels as features" control)
``rank``       per-image rank transform of the pixels, flattened.  Shares the
               rank normalisation of MSOCD but none of its multi-scale local
               structure, so it isolates the value of the ordinal *layout*.
``hist64``     global 64-bin intensity histogram (a first-order marginal).
``lbp``        multi-radius uniform local binary patterns (Ojala et al., 2002).
``hog``        histogram of oriented gradients (Dalal and Triggs, 2005).
``randproj``   Gaussian random projection of the raw pixels to 128 dimensions.
``gabor``      mean absolute Gabor energy over four orientations and two
               frequencies (a classical "texture" baseline).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .utils import chunks

# --------------------------------------------------------------------------- #
# primitive descriptors
# --------------------------------------------------------------------------- #


def raw_pixels(X: np.ndarray, chunk: int = 2048) -> np.ndarray:
    return np.asarray(X, dtype=np.float64).reshape(len(X), -1)


def rank_pixels(X: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Per-image rank transform of the pixels, in ``[0, 1]``."""
    X = np.asarray(X)
    n, h, w = X.shape
    size = h * w
    out = np.empty((n, size), dtype=np.float64)
    denom = float(max(size - 1, 1))
    for sl in chunks(n, chunk):
        flat = X[sl].reshape(sl.stop - sl.start, size)
        order = np.argsort(flat, axis=1, kind="stable")
        ranks = np.empty(order.shape, dtype=np.float64)
        np.put_along_axis(ranks, order,
                          np.arange(size, dtype=np.float64)[None, :], axis=1)
        out[sl] = ranks / denom
    return out


def intensity_histogram(X: np.ndarray, bins: int = 64,
                        chunk: int = 2048) -> np.ndarray:
    """Global intensity histogram with ``bins`` equally spaced bins on ``[0, 255]``."""
    X = np.asarray(X)
    n = len(X)
    flat = X.reshape(n, -1)
    if flat.dtype == np.uint8 and bins == 256:
        edges = np.arange(257)
    elif flat.dtype.kind == "f" and flat.size and flat.max() <= 1.0:
        # Floats already normalised to the unit interval.
        edges = np.linspace(0.0, 1.0, bins + 1)
    else:
        edges = np.linspace(0.0, 255.0, bins + 1)
    out = np.empty((n, bins), dtype=np.float64)
    for sl in chunks(n, chunk):
        f = flat[sl]
        idx = np.clip(np.digitize(f, edges[1:-1], right=False), 0, bins - 1)
        img = np.repeat(np.arange(f.shape[0])[:, None], f.shape[1], axis=1)
        counts = np.bincount((img * bins + idx).ravel(),
                             minlength=f.shape[0] * bins)
        out[sl] = counts.reshape(f.shape[0], bins) / f.shape[1]
    return out


def lbp_multiscale(X: np.ndarray, radii: tuple[int, ...] = (1, 2, 3),
                   points: int = 8, chunk: int = 512) -> np.ndarray:
    """Concatenated uniform LBP histograms at several radii.

    Requires ``scikit-image``; each radius contributes ``points + 2`` bins
    (the uniform patterns plus the non-uniform bin).
    """
    from skimage.feature import local_binary_pattern

    X = np.asarray(X)
    if X.dtype != np.uint8:
        # skimage warns (correctly) that the sign test of LBP is unstable on
        # floats; every pipeline here stores 8-bit images, so quantise first.
        a = np.asarray(X, dtype=np.float64)
        if a.size and a.max() <= 1.0:
            a = a * 255.0
        X = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    n_bins = points + 2
    out = np.empty((len(X), n_bins * len(radii)), dtype=np.float64)
    for sl in chunks(len(X), chunk):
        block = X[sl]
        for j, r in enumerate(radii):
            # ``local_binary_pattern`` warns on float input and is defined by a
            # sign test, so the 8-bit image must reach it unchanged.
            codes = np.stack([local_binary_pattern(img, points, r,
                                                   method="uniform")
                              for img in block], axis=0)
            flat = codes.reshape(len(block), -1)
            idx = np.clip(flat.astype(np.int64), 0, n_bins - 1)
            img = np.repeat(np.arange(len(block))[:, None], flat.shape[1], axis=1)
            counts = np.bincount((img * n_bins + idx).ravel(),
                                 minlength=len(block) * n_bins)
            out[sl, j * n_bins:(j + 1) * n_bins] = (
                counts.reshape(len(block), n_bins) / flat.shape[1])
    return out


def hog_features(X: np.ndarray, orientations: int = 9,
                 pixels_per_cell: tuple[int, int] = (4, 4),
                 cells_per_block: tuple[int, int] = (2, 2),
                 chunk: int = 256) -> np.ndarray:
    """Histogram of oriented gradients with L2-Hys block normalisation."""
    from skimage.feature import hog

    X = np.asarray(X, dtype=np.float64)
    feats: list[np.ndarray] = []
    for sl in chunks(len(X), chunk):
        for img in X[sl]:
            feats.append(hog(img, orientations=orientations,
                             pixels_per_cell=pixels_per_cell,
                             cells_per_block=cells_per_block,
                             block_norm="L2-Hys", feature_vector=True))
    return np.asarray(feats, dtype=np.float64)


def gabor_energy(X: np.ndarray, frequencies: tuple[float, ...] = (0.1, 0.25),
                 orientations: int = 4, chunk: int = 512) -> np.ndarray:
    """Mean magnitude of a bank of Gabor filters (classical texture cue).

    The kernels are built once and applied to whole batches with an FFT
    convolution.  Calling ``skimage.filters.gabor`` once per image instead costs
    roughly a millisecond of Python overhead per call, which dominates the
    runtime on the full benchmarks.
    """
    import scipy.ndimage as ndi
    from skimage.filters import gabor_kernel

    X = np.asarray(X, dtype=np.float64)
    theta = np.linspace(0.0, np.pi, orientations, endpoint=False)
    kernels = [gabor_kernel(f, theta=t) for f in frequencies for t in theta]
    out = np.empty((len(X), len(kernels)), dtype=np.float64)

    for sl in chunks(len(X), chunk):
        block = X[sl]
        if block.size and block.max() > 1.0:
            block = block / 255.0
        for j, kernel in enumerate(kernels):
            # scipy.ndimage.correlate applies a 2-D weight array to the trailing
            # two axes of a 3-D batch, which is exactly the sliding window we want.
            real = ndi.correlate(block, np.ascontiguousarray(kernel.real[None, :, :]),
                                 mode="reflect")
            imag = ndi.correlate(block, np.ascontiguousarray(kernel.imag[None, :, :]),
                                 mode="reflect")
            out[sl, j] = np.hypot(real, imag).mean(axis=(1, 2))
    return out


def random_projection(X: np.ndarray, n_components: int = 128,
                      seed: int = 0) -> np.ndarray:
    """Gaussian random projection of the raw pixels (dimension-reduction control)."""
    X = np.asarray(X, dtype=np.float64)
    flat = X.reshape(len(X), -1)
    rng = np.random.default_rng(seed)
    R = rng.normal(size=(flat.shape[1], n_components)) / np.sqrt(flat.shape[1])
    return flat @ R


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #

BASELINES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "raw": raw_pixels,
    "rank": rank_pixels,
    "hist64": intensity_histogram,
    "lbp": lbp_multiscale,
    "hog": hog_features,
    "gabor": gabor_energy,
    "randproj": random_projection,
}

#: Order used in every table and figure.
BASELINE_ORDER: tuple[str, ...] = ("raw", "rank", "hist64", "randproj",
                                   "gabor", "lbp", "hog")

#: Pretty labels for the LaTeX tables.
BASELINE_LABELS: dict[str, str] = {
    "raw": "Raw pixels",
    "rank": "Rank pixels",
    "hist64": "Intensity histogram (64)",
    "randproj": "Random projection",
    "gabor": "Gabor energy",
    "lbp": "LBP (multi-radius)",
    "hog": "HOG",
}


def extract(name: str, X_gray: np.ndarray, **kwargs: object) -> np.ndarray:
    """Apply a named baseline to a grayscale batch."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; "
                       f"available: {sorted(BASELINES)}")
    return BASELINES[name](X_gray, **kwargs)  # type: ignore[operator]
