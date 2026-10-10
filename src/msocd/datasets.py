"""Dataset loaders: a controlled synthetic study, a small real benchmark, and
the two standard image benchmarks.

The paper follows a deliberate escalation:

1. :func:`synthetic_textures` -- a *simulation study* with known ground truth in
   which the tone map is a design factor, so that the invariance claim can be
   measured rather than asserted, with hundreds of independent replications.
2. :func:`load_digits_small` -- a small real dataset (1797 handwritten digits at
   ``8 x 8``) used to check that the findings survive real within-class
   variability at almost no computational cost.
3. :func:`load_mnist` (70000 images) and :func:`load_cifar10` (60000 colour
   images) -- the full-scale benchmarks.

All loaders return ``uint8`` image tensors in their native layout (grayscale for
MNIST and digits, ``H x W x 3`` for CIFAR-10) together with integer labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .utils import RAW_DIR


@dataclass(frozen=True)
class Dataset:
    """An image benchmark plus the metadata the experiment driver needs."""

    name: str
    X: np.ndarray          # (n, h, w) or (n, h, w, c), uint8
    y: np.ndarray          # (n,), int32 in 0..n_classes-1
    n_classes: int
    colour: bool = False

    def __len__(self) -> int:
        return len(self.X)

    @property
    def image_shape(self) -> tuple[int, ...]:
        return tuple(self.X.shape[1:])

    def gray(self) -> np.ndarray:
        """Luminance projection, computed in floating point (BT.601)."""
        if not self.colour:
            return self.X
        w = np.array([0.299, 0.587, 0.114], dtype=np.float64)
        return np.rint(self.X.astype(np.float64) @ w).clip(0, 255).astype(np.uint8)

    def summary(self) -> dict:
        return {"name": self.name, "n": len(self), "shape": list(self.image_shape),
                "n_classes": self.n_classes, "colour": self.colour,
                "dtype": str(self.X.dtype)}


# --------------------------------------------------------------------------- #
# 1. Controlled synthetic textures
# --------------------------------------------------------------------------- #

#: Class signatures: (cycles per pixel, orientation in radians).
SYNTHETIC_CLASSES: tuple[tuple[float, float], ...] = (
    (0.055, 0.0),
    (0.055, np.pi / 3),
    (0.110, 0.0),
    (0.110, np.pi / 3),
    (0.200, 0.0),
    (0.200, np.pi / 3),
)

SYNTHETIC_CLASS_LABELS = tuple(
    f"f={f:.3f},{int(round(np.degrees(t))):3d}deg" for f, t in SYNTHETIC_CLASSES
)


def synthetic_textures(n_per_class: int = 50, size: int = 32,
                       sigma: float = 0.15, n_components: int = 4,
                       seed: int = 0, classes: tuple[tuple[float, float], ...] | None = None
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Band-limited random textures with a class-specific spectral signature.

    Each class ``k`` is defined by a dominant spatial frequency ``f_k`` and
    orientation ``theta_k``.  An image of class ``k`` is a superposition of
    ``n_components`` randomly jittered sinusoids around ``(f_k, theta_k)`` plus
    additive Gaussian noise.  The clean field is the *latent* image; the returned
    ``uint8`` tensor is its 8-bit quantisation, so a subsequent tone map is the
    only photometric perturbation in play.

    Returns
    -------
    X : ``(n, size, size)`` uint8
    y : ``(n,)`` int32 class labels
    latent : ``(n, size, size)`` float64 clean field in ``[0, 1]`` before
        quantisation (kept so that the tie-merging of Theorem 2 can be measured).
    """
    classes = classes or SYNTHETIC_CLASSES
    rng = np.random.default_rng(seed)
    n_classes = len(classes)
    n = n_per_class * n_classes

    grid = np.arange(size, dtype=np.float64)
    xx, yy = np.meshgrid(grid, grid, indexing="xy")

    latent = np.empty((n, size, size), dtype=np.float64)
    y = np.empty(n, dtype=np.int32)
    row = 0
    for k, (f0, theta0) in enumerate(classes):
        for _ in range(n_per_class):
            field = np.zeros((size, size), dtype=np.float64)
            for _ in range(n_components):
                f = f0 * (1.0 + 0.18 * rng.normal())
                theta = theta0 + rng.normal(0.0, np.pi / 14.0)
                phase = rng.uniform(0.0, 2.0 * np.pi)
                amp = rng.uniform(0.6, 1.0)
                field += amp * np.cos(2.0 * np.pi * f *
                                      (xx * np.cos(theta) + yy * np.sin(theta))
                                      + phase)
            field /= max(n_components, 1)
            field += rng.normal(0.0, sigma, size=(size, size))
            lo, hi = field.min(), field.max()
            field = (field - lo) / max(hi - lo, 1e-12)
            latent[row] = field
            y[row] = k
            row += 1

    X = np.rint(255.0 * latent).clip(0, 255).astype(np.uint8)
    order = rng.permutation(n)
    return X[order], y[order], latent[order]


def synthetic_density_bound(sigma: float) -> float:
    """Analytic upper bound ``M`` on the marginal density of the latent field.

    The field is a bounded superposition of sinusoids plus ``N(0, sigma^2)``
    noise; adding Gaussian noise makes the marginal density at most the maximum
    of the Gaussian kernel, ``1 / (sigma * sqrt(2 pi))``.  This is the constant
    that appears in the corollary to Theorem 2.
    """
    return 1.0 / (float(sigma) * np.sqrt(2.0 * np.pi))


# --------------------------------------------------------------------------- #
# 2. Small real benchmark
# --------------------------------------------------------------------------- #


def load_digits_small(seed: int = 0) -> Dataset:
    """The 1797-image ``8 x 8`` handwritten digit benchmark from ``sklearn``."""
    from sklearn.datasets import load_digits

    bunch = load_digits()
    images = bunch.images  # (1797, 8, 8) float in [0, 16]
    X = np.rint(images / 16.0 * 255.0).clip(0, 255).astype(np.uint8)
    y = bunch.target.astype(np.int32)
    return Dataset(name="digits", X=X, y=y, n_classes=10, colour=False)


# --------------------------------------------------------------------------- #
# 3. Full-scale benchmarks
# --------------------------------------------------------------------------- #


def _require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first "
            f"(or `--only {hint}`).")
    return path


def load_mnist(path: Path | None = None) -> Dataset:
    """MNIST, the canonical 70000-image benchmark (60000 train + 10000 test)."""
    path = _require(path or (RAW_DIR / "mnist.npz"), "mnist")
    with np.load(path) as npz:
        X = npz["X"]
        y = npz["y"].astype(np.int32)
    if X.ndim == 4:
        X = X[..., 0]
    return Dataset(name="mnist", X=X, y=y, n_classes=10, colour=False)


def load_cifar10(path: Path | None = None, split: str = "all") -> Dataset:
    """CIFAR-10, colour images at ``32 x 32``.

    Parameters
    ----------
    split:
        ``"all"`` (default) returns the complete 60000-image release, ``"train"``
        the 50000-image training split and ``"test"`` the 10000-image test split.
        The clustering task is unsupervised, so there is no train/test
        distinction to respect and the default uses every image available.
    """
    path = _require(path or (RAW_DIR / "cifar10.npz"), "cifar10")
    with np.load(path) as npz:
        if split == "all":
            X = np.concatenate([npz["X"], npz["Xte"]], axis=0)
            y = np.concatenate([npz["y"], npz["yte"]], axis=0)
        elif split == "train":
            X, y = npz["X"], npz["y"]
        elif split == "test":
            X, y = npz["Xte"], npz["yte"]
        else:
            raise ValueError(f"unknown split {split!r}; use all, train or test")
        y = y.astype(np.int32)
    return Dataset(name=f"cifar10[{split}]", X=X, y=y, n_classes=10, colour=True)


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #


def stratified_subsample(y: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Indices of a class-balanced subsample of size ``min(n, len(y))``.

    Balancing the classes keeps ACC comparable across sample sizes, because ACC
    is sensitive to the class proportions of the reference partition.
    """
    y = np.asarray(y)
    n = int(min(n, len(y)))
    if n == len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    # Proportional allocation with a floor of one per class.
    quota = np.maximum(1, np.floor(n * counts / counts.sum()).astype(int))
    while quota.sum() > n:
        quota[int(np.argmax(quota))] -= 1
    picked: list[np.ndarray] = []
    for c, q in zip(classes, quota):
        pool = np.flatnonzero(y == c)
        picked.append(rng.choice(pool, size=int(min(q, pool.size)), replace=False))
    idx = np.concatenate(picked)
    rng.shuffle(idx)
    return idx


def subsample_dataset(ds: Dataset, n: int, seed: int = 0) -> Dataset:
    idx = stratified_subsample(ds.y, n, seed)
    return Dataset(name=f"{ds.name}[n={len(idx)}]", X=ds.X[idx], y=ds.y[idx],
                   n_classes=ds.n_classes, colour=ds.colour)
