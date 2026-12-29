"""Registry of every descriptor that appears in the paper's tables.

Names are stable strings used by the experiment drivers, the CSV outputs and the
figure scripts:

``msocd``        the full descriptor (all four blocks, three dyadic scales)
``msocd_gray``   the luminance variant (documented to lose exact invariance)
``msocd_k1/2/4`` one, two and four scales -- the scale-selection study
``msocd_bop``    block ordinal patterns only
``msocd_exc``    neighbour exceedance profiles only
``msocd_rac``    rank autocorrelations only
``msocd_noent``  full descriptor without the entropy coordinates
``raw``, ``rank``, ``hist64``, ``randproj``, ``gabor``, ``lbp``, ``hog``
                 the competing descriptors of :mod:`msocd.baselines`
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .baselines import BASELINES, BASELINE_LABELS
from .descriptors import MSOCD, QuantizedMSOCD

# --------------------------------------------------------------------------- #
# MSOCD variants
# --------------------------------------------------------------------------- #

MSOCD_VARIANTS: dict[str, dict] = {
    "msocd": {},
    "msocd_gray": {"channels": "gray"},
    "msocd_rgb": {"channels": "rgb"},
    "msocd_k1": {"n_scales": 1},
    "msocd_k2": {"n_scales": 2},
    "msocd_k4": {"n_scales": 4},
    "msocd_global": {"pyramid_levels": (1,)},
    "msocd_pyr12": {"pyramid_levels": (1, 2)},
    "msocd_bop": {"block": True, "exceed": False, "rankac": False, "entropy": False},
    "msocd_exc": {"block": False, "exceed": True, "rankac": False, "entropy": False},
    "msocd_rac": {"block": False, "exceed": False, "rankac": True, "entropy": False},
    "msocd_noent": {"entropy": False},
}

MSOCD_LABELS: dict[str, str] = {
    "msocd": "MSOCD",
    "msocd_gray": "MSOCD (luminance)",
    "msocd_rgb": "MSOCD (RGB)",
    "msocd_k1": "MSOCD, 1 scale",
    "msocd_k2": "MSOCD, 2 scales",
    "msocd_k4": "MSOCD, 4 scales",
    "msocd_global": "MSOCD, no pyramid",
    "msocd_pyr12": "MSOCD, pyramid 1+2",
    "msocd_bop": "MSOCD, block only",
    "msocd_exc": "MSOCD, exceedance only",
    "msocd_rac": "MSOCD, rank autocorr. only",
    "msocd_noent": "MSOCD, no entropy",
}

#: Simulation-only controls: same architecture as MSOCD, but with a fixed
#: intensity quantisation that breaks exact invariance to tone maps.
CONTROL_VARIANTS: dict[str, dict] = {
    "msocd_q8": {"levels": 8},
    "msocd_q16": {"levels": 16},
}

CONTROL_LABELS: dict[str, str] = {
    "msocd_q8": "MSOCD, 8-level quantized control",
    "msocd_q16": "MSOCD, 16-level quantized control",
}

#: Row order of the headline table.
MAIN_ORDER: tuple[str, ...] = (
    "msocd",
    "raw", "rank", "hist64", "randproj", "gabor", "lbp", "hog",
)

#: Row order of the ablation table.
ABLATION_ORDER: tuple[str, ...] = (
    "msocd", "msocd_global", "msocd_pyr12",
    "msocd_bop", "msocd_exc", "msocd_rac", "msocd_noent",
    "msocd_k1", "msocd_k2", "msocd_k4",
)

DESCRIPTOR_LABELS: dict[str, str] = {
    **MSOCD_LABELS, **BASELINE_LABELS, **CONTROL_LABELS,
}


def to_gray(X: np.ndarray) -> np.ndarray:
    """BT.601 luminance of a colour batch, in floating point then re-quantised."""
    X = np.asarray(X)
    if X.ndim == 3:
        return X
    if X.shape[-1] == 1:
        return X[..., 0]
    w = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    return np.rint(X[..., :3].astype(np.float64) @ w).clip(0, 255).astype(np.uint8)


def is_msocd(name: str) -> bool:
    return name in MSOCD_VARIANTS or name in CONTROL_VARIANTS


def make_extractor(name: str) -> Callable[[np.ndarray], np.ndarray]:
    """Return a callable mapping a *native* image batch to a feature matrix.

    MSOCD variants receive the batch as-is (so the RGB variant can use colour);
    baselines receive the luminance projection, which is computed once inside
    the returned closure.
    """
    if name in MSOCD_VARIANTS:
        config = dict(MSOCD_VARIANTS[name])

        def extract_msocd(X: np.ndarray) -> np.ndarray:
            return MSOCD(**config).fit_transform(X)

        extract_msocd.__name__ = f"extract_{name}"
        return extract_msocd

    if name in CONTROL_VARIANTS:
        config = dict(CONTROL_VARIANTS[name])

        def extract_control(X: np.ndarray) -> np.ndarray:
            return QuantizedMSOCD(**config).fit_transform(X)

        extract_control.__name__ = f"extract_{name}"
        return extract_control

    if name in BASELINES:
        baseline = BASELINES[name]

        def extract_baseline(X: np.ndarray) -> np.ndarray:
            return baseline(to_gray(X))

        extract_baseline.__name__ = f"extract_{name}"
        return extract_baseline

    raise KeyError(f"unknown descriptor {name!r}; MSOCD variants: "
                   f"{sorted(MSOCD_VARIANTS)}, baselines: {sorted(BASELINES)}")


def descriptor_dimensionality(name: str, shape: tuple[int, ...]) -> int:
    """Raw output dimension of a descriptor for a given image shape."""
    if is_msocd(name):
        probe = np.zeros((1,) + tuple(shape), dtype=np.uint8)
        if name in CONTROL_VARIANTS:
            return int(QuantizedMSOCD(**CONTROL_VARIANTS[name]).fit(probe).n_features_)
        return int(MSOCD(**MSOCD_VARIANTS[name]).fit(probe).n_features_)
    probe = np.zeros((1,) + tuple(shape[:2]), dtype=np.uint8)
    return int(np.asarray(BASELINES[name](probe)).shape[1])
