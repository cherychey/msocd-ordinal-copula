"""Smoke test for the MSOCD descriptor core (runs before installation)."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msocd import MSOCD  # noqa: E402
from msocd.descriptors import (block_ordinal_histograms, exceedance_histograms,  # noqa: E402
                               rank_autocorrelations, stable_ranks4, valid_strides)

rng = np.random.default_rng(0)

print("=== stable_ranks4 vs argsort ===")
v = rng.integers(0, 4, size=(2000, 4)).astype(np.float64)  # ties on purpose
order = np.argsort(v, axis=1, kind="stable")
ref = np.empty_like(order)
np.put_along_axis(ref, order, np.arange(4)[None, :], axis=1)
print("match:", np.array_equal(ref, stable_ranks4(v)))

print("=== histograms normalised, shapes ===")
grid = rng.integers(0, 256, size=(7, 9, 11)).astype(np.float64)
h = block_ordinal_histograms(grid)
e = exceedance_histograms(grid)
r = rank_autocorrelations(grid)
print("bop", h.shape, "rowsum dev", f"{np.abs(h.sum(1) - 1).max():.1e}")
print("exc", e.shape, "rowsum dev", f"{np.abs(e.sum(1) - 1).max():.1e}")
print("rac", r.shape, "range", f"[{r.min():.3f}, {r.max():.3f}]")

print("=== valid strides ===")
for shape, ns in [((28, 28), 4), ((32, 32), 4), ((8, 8), 3), ((16, 16), 3)]:
    print(f"  {shape} n_scales={ns} -> {valid_strides(shape, ns, 1)}")

# --------------------------------------------------------------------------- #
# Invariance: real-valued strictly increasing maps vs their 8-bit quantisations
# --------------------------------------------------------------------------- #

X = rng.integers(0, 256, size=(6, 28, 28)).astype(np.uint8)
desc = MSOCD(n_scales=3)
Z = desc.fit_transform(X)
print("=== descriptor ===")
print("shape:", Z.shape, "n_features:", desc.n_features_)


def gamma(x, g):
    return (np.asarray(x, dtype=np.float64) / 255.0) ** g


def log1p_map(x):
    return np.log1p(np.asarray(x, dtype=np.float64)) / np.log(256.0)


def affine_safe(x):
    return 0.5 * np.asarray(x, dtype=np.float64) + 30.0


def random_monotone(x):
    """Strictly increasing piecewise-linear map through random knots."""
    knots = np.sort(rng.uniform(0, 1, size=8))
    knots = np.concatenate([[0.0], np.unique(knots), [1.0]])
    vals = np.concatenate([[0.0], np.sort(rng.uniform(0, 1, size=knots.size - 2)), [1.0]])
    keep = np.concatenate([[True], np.diff(vals) > 0])
    return np.interp(np.asarray(x, dtype=np.float64) / 255.0, knots[keep], vals[keep])


def hist_eq(x):
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        img = x[i].astype(np.float64)
        vals, inv = np.unique(img, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        cdf = np.cumsum(np.bincount(inv, minlength=vals.size)).astype(np.float64) / img.size
        out[i] = np.rint(255 * cdf[inv]).reshape(img.shape).astype(np.uint8)
    return out


def quantise(f):
    return lambda a: np.rint(255.0 * f(a)).astype(np.uint8)


real_maps = {
    "gamma 0.45": lambda a: gamma(a, 0.45),
    "gamma 2.20": lambda a: gamma(a, 2.20),
    "log1p": log1p_map,
    "affine 0.5x+30 (scaled)": lambda a: affine_safe(a) / 255.0,
    "random monotone spline": random_monotone,
}

print("=== Theorem 1: real-valued strictly increasing maps (expect exactly 0) ===")
for name, fn in real_maps.items():
    d = np.abs(desc.transform(fn(X)) - Z).max()
    print(f"  {name:26s} max|dZ| = {d:.3e}")

print("=== 8-bit quantised versions (expect small, not zero: ties are created) ===")
q_maps = {
    "gamma 0.45": quantise(lambda a: gamma(a, 0.45)),
    "gamma 2.20": quantise(lambda a: gamma(a, 2.20)),
    "log1p": quantise(log1p_map),
    "affine 0.5x+30": quantise(lambda a: affine_safe(a)),
    "equalize": hist_eq,
}
for name, fn in q_maps.items():
    d = np.abs(desc.transform(fn(X)) - Z)
    print(f"  {name:26s} max|dZ| = {d.max():.3e}   mean|dZ| = {d.mean():.3e}")

print("=== non-monotone perturbations (expect much larger) ===")
for eps in (10, 25, 50):
    Xn = np.clip(X.astype(np.int32) + rng.integers(-eps, eps + 1, size=X.shape),
                 0, 255).astype(np.uint8)
    d = np.abs(desc.transform(Xn) - Z)
    print(f"  uniform noise eps={eps:3d}     max|dZ| = {d.max():.3e}   mean|dZ| = {d.mean():.3e}")

print("=== feature names ===")
names = desc.get_feature_names_out()
print("count:", len(names), "| first:", names[:2], "| last:", names[-2:])

print("=== RGB path ===")
Xrgb = rng.integers(0, 256, size=(5, 32, 32, 3)).astype(np.uint8)
d2 = MSOCD(n_scales=3, channels="rgb")
Z2 = d2.fit_transform(Xrgb)
print("rgb shape:", Z2.shape, "strides:", d2.strides_)
gam = (Xrgb.astype(np.float64) / 255.0) ** 0.6
print("rgb real-valued invariance max|dZ| =", f"{np.abs(d2.transform(gam) - Z2).max():.3e}")
print("rgb 8-bit invariance     max|dZ| =",
      f"{np.abs(d2.transform(np.rint(255 * gam).astype(np.uint8)) - Z2).max():.3e}")
d3 = MSOCD(n_scales=3, channels="gray")
Z3 = d3.fit_transform(Xrgb)
print("gray-on-rgb 8-bit invariance max|dZ| =",
      f"{np.abs(d3.transform(np.rint(255 * gam).astype(np.uint8)) - Z3).max():.3e}",
      "(non-zero: luminance is not a monotone function of RGB)")

print("=== timing ===")
for shape, label, total in [((28, 28), "MNIST", 70000), ((32, 32, 3), "CIFAR-10 rgb", 60000)]:
    n = 500
    Xb = rng.integers(0, 256, size=(n,) + shape).astype(np.uint8)
    db = MSOCD(n_scales=3, channels="auto")
    t0 = time.perf_counter()
    db.fit_transform(Xb[:20])
    Zb = db.transform(Xb)
    dt = time.perf_counter() - t0
    print(f"  {label:14s} {n} images in {dt:.2f}s -> {total / n * dt:6.1f}s for {total} "
          f"| dims={Zb.shape[1]}")
