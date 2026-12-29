"""Photometric perturbations used to probe the invariance of each descriptor.

Every map in :data:`MONOTONE_MAPS` is *strictly increasing* on the real line, so
the MSOCD descriptor is exactly invariant to it (Theorem 1).  Two practical
caveats are modelled explicitly and studied in the paper:

* 8-bit quantisation destroys strict monotonicity whenever two distinct grey
  levels are mapped to the same integer.  The resulting deviation is covered by
  the stability bound of Theorem 2.
* :data:`DECREASING_MAPS` contains strictly *decreasing* maps.  For those the
  descriptor is equivariant rather than invariant: the block-pattern histogram is
  relabelled by the pattern-reversal permutation while the rank autocorrelations
  are unchanged (Remark 2).  They act as a negative control.

:data:`NON_MONOTONE_MAPS` (noise, blur, jpeg-style clipping) break the ordering
and therefore move every descriptor, including MSOCD; they calibrate how much
deviation is "large".
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .utils import chunks

RNG = np.random.Generator

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _to_unit(X: np.ndarray) -> np.ndarray:
    """Promote an image batch to float in ``[0, 1]``."""
    a = np.asarray(X)
    scale = 255.0 if a.dtype == np.uint8 else (
        65535.0 if a.dtype == np.uint16 else 1.0)
    return a.astype(np.float64) / scale


def _quantise(u: np.ndarray) -> np.ndarray:
    """Back to 8-bit, the representation used by both benchmarks."""
    return np.clip(np.rint(255.0 * u), 0, 255).astype(np.uint8)


def _keep_dtype(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    return _quantise(u) if np.asarray(X).dtype == np.uint8 else u


# --------------------------------------------------------------------------- #
# strictly increasing maps (exact invariance, Theorem 1)
# --------------------------------------------------------------------------- #


def identity(X: np.ndarray, rng: RNG) -> np.ndarray:
    return np.asarray(X).copy()


def gamma(X: np.ndarray, rng: RNG, g: float = 1.0) -> np.ndarray:
    return _keep_dtype(X, _to_unit(X) ** g)


def log1p(X: np.ndarray, rng: RNG) -> np.ndarray:
    u = _to_unit(X)
    return _keep_dtype(X, np.log1p(u) / np.log(2.0))


def sigmoid_tone(X: np.ndarray, rng: RNG) -> np.ndarray:
    u = _to_unit(X)
    return _keep_dtype(X, 1.0 / (1.0 + np.exp(-8.0 * (u - 0.5))))


def affine(X: np.ndarray, rng: RNG) -> np.ndarray:
    """Positive-slope affine map, deliberately chosen to stay inside ``[0, 1]``."""
    return _keep_dtype(X, 0.55 * _to_unit(X) + 0.22)


def per_image_gamma(X: np.ndarray, rng: RNG,
                    lo: float = 0.40, hi: float = 2.50) -> np.ndarray:
    """A different, strictly increasing gamma for every image in the batch."""
    u = _to_unit(X)
    g = rng.uniform(lo, hi, size=(u.shape[0],) + (1,) * (u.ndim - 1))
    return _keep_dtype(X, u ** g)


def per_image_affine_gamma(X: np.ndarray, rng: RNG) -> np.ndarray:
    """Per-image ``a * u**g + b`` with ``a > 0``; still strictly increasing."""
    u = _to_unit(X)
    shape = (u.shape[0],) + (1,) * (u.ndim - 1)
    g = rng.uniform(0.5, 2.0, size=shape)
    a = rng.uniform(0.5, 1.0, size=shape)
    b = rng.uniform(0.0, 0.3, size=shape)
    v = a * u ** g + b
    v = (v - v.min(axis=tuple(range(1, v.ndim)), keepdims=True))
    v = v / np.maximum(v.max(axis=tuple(range(1, v.ndim)), keepdims=True), 1e-12)
    return _keep_dtype(X, v)


def per_image_monotone_spline(X: np.ndarray, rng: RNG,
                              n_knots: int = 6) -> np.ndarray:
    """A different random strictly increasing piecewise-linear tone curve per image.

    Knots are equally spaced on ``[0, 1]``; their values are a random increasing
    sequence with the endpoints fixed at 0 and 1.  This models a camera response
    or in-camera contrast curve that differs from image to image and is unknown
    to the analyst: no single global normalisation can undo it.  Because every
    curve is strictly increasing (almost surely), MSOCD is invariant to it in
    exact arithmetic, while descriptors that depend on intensities are not.
    """
    u = _to_unit(X)
    n = u.shape[0]
    x_knots = np.linspace(0.0, 1.0, n_knots + 2)
    interior = np.sort(rng.uniform(0.02, 0.98, size=(n, n_knots)), axis=1)
    y_knots = np.concatenate([np.zeros((n, 1)), interior, np.ones((n, 1))], axis=1)
    flat = u.reshape(n, -1)
    out = np.empty_like(flat)
    for i in range(n):
        out[i] = np.interp(flat[i], x_knots, y_knots[i])
    return _keep_dtype(X, out.reshape(u.shape))


def per_image_logistic_tone(X: np.ndarray, rng: RNG,
                            a_lo: float = 0.5, a_hi: float = 4.0,
                            b_lo: float = -1.0, b_hi: float = 1.0) -> np.ndarray:
    """A different random strictly increasing logistic tone curve per image.

    ``v = sigmoid(a * logit(u) + b)`` with a > 0 and per-image a, b.  This is a
    stronger contrast change than a gamma family and still strictly increasing,
    so MSOCD is invariant to it in exact arithmetic.
    """
    u = np.clip(_to_unit(X), 1e-4, 1.0 - 1e-4)
    logit = np.log(u / (1.0 - u))
    shape = (u.shape[0],) + (1,) * (u.ndim - 1)
    a = rng.uniform(a_lo, a_hi, size=shape)
    b = rng.uniform(b_lo, b_hi, size=shape)
    v = 1.0 / (1.0 + np.exp(-(a * logit + b)))
    return _keep_dtype(X, v)


def histogram_equalisation(X: np.ndarray, rng: RNG,
                           levels: int = 256) -> np.ndarray:
    """Per-image CDF transform, the classical monotone contrast enhancement."""
    a = np.asarray(X)
    if a.dtype != np.uint8:
        return _quantise(_to_unit(a))
    n = a.shape[0]
    flat_n = int(np.prod(a.shape[1:]))
    out = np.empty_like(a)
    for sl in chunks(n, 512):
        m = sl.stop - sl.start
        flat = a[sl].reshape(m, flat_n).astype(np.int64)
        idx = np.repeat(np.arange(m, dtype=np.int64), flat_n)
        counts = np.bincount(idx * levels + flat.ravel(),
                             minlength=m * levels).reshape(m, levels)
        cdf = np.cumsum(counts, axis=1).astype(np.float64) / flat_n
        out[sl] = np.rint(255.0 * cdf[np.arange(m)[:, None], flat]
                          ).astype(np.uint8).reshape(a[sl].shape)
    return out


# --------------------------------------------------------------------------- #
# strictly decreasing maps (equivariance, Remark 2)
# --------------------------------------------------------------------------- #


def inversion(X: np.ndarray, rng: RNG) -> np.ndarray:
    u = _to_unit(X)
    return _keep_dtype(X, 1.0 - u)


def negative_gamma(X: np.ndarray, rng: RNG) -> np.ndarray:
    u = _to_unit(X)
    return _keep_dtype(X, 1.0 - u ** 1.8)


# --------------------------------------------------------------------------- #
# non-monotone perturbations (calibration of "large")
# --------------------------------------------------------------------------- #


def gaussian_noise(X: np.ndarray, rng: RNG, sigma: float = 0.05) -> np.ndarray:
    u = _to_unit(X)
    return _keep_dtype(X, np.clip(u + rng.normal(0.0, sigma, size=u.shape), 0, 1))


def brightness_clip(X: np.ndarray, rng: RNG, gain: float = 2.5) -> np.ndarray:
    """Positive-slope affine *with* saturation: no longer injective."""
    u = _to_unit(X)
    return _keep_dtype(X, np.clip(gain * u + 0.1, 0, 1))


def uniform_quantisation(X: np.ndarray, rng: RNG,
                         levels: int = 8) -> np.ndarray:
    """Severe requantisation; strictly increasing before rounding, not after."""
    u = _to_unit(X)
    return _keep_dtype(X, np.rint(u * (levels - 1)) / (levels - 1))


def median_blur(X: np.ndarray, rng: RNG) -> np.ndarray:
    """Spatial, non-pointwise perturbation (3x3 median filter)."""
    a = _to_unit(X)
    pad = np.pad(a, [(0, 0)] + [(1, 1)] * (a.ndim - 1), mode="edge")
    windows = [pad[:, i:i + a.shape[1], j:j + a.shape[2]]
               for i in range(3) for j in range(3)] if a.ndim == 3 else None
    if windows is None:  # pragma: no cover - colour input
        raise NotImplementedError("median_blur supports single-channel input")
    return _keep_dtype(X, np.median(np.stack(windows, axis=0), axis=0))


# --------------------------------------------------------------------------- #
# registries
# --------------------------------------------------------------------------- #

MONOTONE_MAPS: dict[str, Callable[[np.ndarray, RNG], np.ndarray]] = {
    "identity": identity,
    "gamma_0.45": lambda X, r: gamma(X, r, 0.45),
    "gamma_2.20": lambda X, r: gamma(X, r, 2.20),
    "log1p": log1p,
    "sigmoid_tone": sigmoid_tone,
    "affine": affine,
    "hist_equalisation": histogram_equalisation,
    "per_image_gamma": per_image_gamma,
    "per_image_affine_gamma": per_image_affine_gamma,
    "per_image_spline": per_image_monotone_spline,
    "per_image_logistic": per_image_logistic_tone,
}

DECREASING_MAPS: dict[str, Callable[[np.ndarray, RNG], np.ndarray]] = {
    "inversion": inversion,
    "negative_gamma": negative_gamma,
}

NON_MONOTONE_MAPS: dict[str, Callable[[np.ndarray, RNG], np.ndarray]] = {
    "gaussian_noise_0.05": lambda X, r: gaussian_noise(X, r, 0.05),
    "gaussian_noise_0.15": lambda X, r: gaussian_noise(X, r, 0.15),
    "brightness_clip": brightness_clip,
    "quantise_8levels": uniform_quantisation,
}

DISTORTIONS: dict[str, Callable[[np.ndarray, RNG], np.ndarray]] = {
    **MONOTONE_MAPS, **DECREASING_MAPS, **NON_MONOTONE_MAPS,
}

#: Short labels used in the figures and tables.
DISTORTION_LABELS: dict[str, str] = {
    "identity": "none",
    "gamma_0.45": r"$\gamma=0.45$",
    "gamma_2.20": r"$\gamma=2.20$",
    "log1p": r"$\log(1+I)$",
    "sigmoid_tone": "sigmoid",
    "affine": "affine",
    "hist_equalisation": "hist. eq.",
    "per_image_gamma": "per-image $\\gamma$",
    "per_image_affine_gamma": "per-image $a u^\\gamma+b$",
    "per_image_spline": "per-image spline",
    "per_image_logistic": "per-image logistic",
    "inversion": "inversion",
    "negative_gamma": "decreasing $\\gamma$",
    "gaussian_noise_0.05": "noise $\\sigma=0.05$",
    "gaussian_noise_0.15": "noise $\\sigma=0.15$",
    "brightness_clip": "saturating gain",
    "quantise_8levels": "8-level quant.",
}


def apply_distortion(X: np.ndarray, name: str, seed: int = 0) -> np.ndarray:
    """Apply a named perturbation; ``name`` must exist in :data:`DISTORTIONS`."""
    if name not in DISTORTIONS:
        raise KeyError(f"unknown distortion {name!r}; "
                       f"available: {sorted(DISTORTIONS)}")
    return DISTORTIONS[name](np.asarray(X), np.random.default_rng(seed))
