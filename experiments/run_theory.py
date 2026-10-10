"""Numerical verification of Theorems 1 and 2 and of the equivariance remark.

Produces three artefacts used in the paper:

``results/tables/theory_invariance.csv``
    Maximum and mean absolute change of every descriptor under a battery of
    strictly increasing tone maps, both for the real-valued maps (where
    Theorem 1 predicts exactly zero for MSOCD) and for their 8-bit
    quantisations (where it does not).

``results/tables/theory_flip_bound.csv``
    The four quantities of the stability chain
    ``TV <= change_rate <= P[A_eps] <= 24 M eps`` as a function of the
    perturbation radius.

``results/tables/theory_equivariance.csv``
    Verification that a strictly *decreasing* map relabels the block-pattern
    histogram by the reversal permutation, reverses the exceedance bins and
    leaves the rank autocorrelations unchanged.

Run with::

    python experiments/run_theory.py [--n 2000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import TABLES_DIR, ensure_dirs, environment_info, save_json  # noqa: E402
from msocd.descriptors import BLOCK_CODES, MSOCD, stable_ranks4  # noqa: E402
from msocd.registry import make_extractor  # noqa: E402
from msocd.theory import (block_codes, block_histogram_from_codes,  # noqa: E402
                          check_inequality_chain, flip_bound_experiment)

DESCRIPTORS = ["msocd", "msocd_rgb", "raw", "rank", "hist64", "lbp", "hog"]


# --------------------------------------------------------------------------- #
# Tone maps on the 0..255 scale (so that a scale change is not mistaken for a
# change of ordering)
# --------------------------------------------------------------------------- #


def _unit(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype=np.float64) / 255.0


def gamma_factory(g: float):
    return lambda X: 255.0 * _unit(X) ** g


def log1p_map(X: np.ndarray) -> np.ndarray:
    return 255.0 * np.log1p(_unit(X)) / np.log(2.0)


def affine_map(X: np.ndarray) -> np.ndarray:
    return 255.0 * (0.55 * _unit(X) + 0.22)


def sigmoid_map(X: np.ndarray) -> np.ndarray:
    u = _unit(X)
    return 255.0 / (1.0 + np.exp(-8.0 * (u - 0.5)))


def spline_map_factory(seed: int = 0):
    rng = np.random.default_rng(seed)
    knots = np.concatenate([[0.0], np.sort(rng.uniform(0.05, 0.95, size=6)), [1.0]])
    values = np.concatenate([[0.0], np.sort(rng.uniform(0.05, 0.95, size=6)), [1.0]])

    def f(X: np.ndarray) -> np.ndarray:
        return 255.0 * np.interp(_unit(X), knots, values)
    return f


REAL_MAPS = {
    "gamma_0.45": gamma_factory(0.45),
    "gamma_2.20": gamma_factory(2.20),
    "log1p": log1p_map,
    "affine": affine_map,
    "sigmoid": sigmoid_map,
    "random_monotone_spline": spline_map_factory(0),
}

#: Colour-input descriptors must be evaluated on a colour batch.
COLOUR_DESCRIPTORS = {"msocd_rgb"}


# --------------------------------------------------------------------------- #
# Part A -- Theorem 1
# --------------------------------------------------------------------------- #


def part_a(X: np.ndarray, X_colour: np.ndarray | None) -> pd.DataFrame:
    rows: list[dict] = []
    for name in DESCRIPTORS:
        if name in COLOUR_DESCRIPTORS:
            if X_colour is None:
                continue
            batch = X_colour
        else:
            batch = X
        extract = make_extractor(name)
        Z0 = np.asarray(extract(batch), dtype=np.float64)
        for map_name, fn in REAL_MAPS.items():
            Xr = fn(batch)
            Zr = np.asarray(extract(Xr), dtype=np.float64)
            dev_real = np.abs(Zr - Z0)
            # 8-bit pipeline: the transformed image is stored as uint8.
            Xq = np.clip(np.rint(Xr), 0, 255).astype(np.uint8)
            Zq = np.asarray(extract(Xq), dtype=np.float64)
            dev_quant = np.abs(Zq - Z0)
            scale = max(float(np.abs(Z0).mean()), 1e-12)
            rows.append({
                "descriptor": name,
                "map": map_name,
                "exact_max_abs": float(dev_real.max()),
                "exact_mean_abs": float(dev_real.mean()),
                "quant_max_abs": float(dev_quant.max()),
                "quant_mean_abs": float(dev_quant.mean()),
                "quant_mean_rel": float(dev_quant.mean() / scale),
            })
            print(f"  {name:10s} {map_name:24s} "
                  f"exact={dev_real.max():.3e}  quant={dev_quant.max():.3e} "
                  f"(mean {dev_quant.mean():.3e})", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Part B -- Theorem 2
# --------------------------------------------------------------------------- #


def part_b(latents: dict[str, np.ndarray],
           eps_grid: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Check the stability chain on every field supplied.

    Two fields are used on purpose.  A continuous random field realises the
    i.i.d.-with-bounded-density assumptions of Corollary 1 closely, so the bound
    is informative there.  An integer-valued field such as MNIST is the realistic
    case, but roughly nine blocks in ten contain a tie, so almost every block is
    ambiguous at any radius and the bound is satisfied vacuously; reporting only
    the second would be misleading, and reporting only the first would be
    unrealistic.
    """
    frames = []
    checks: dict[str, dict] = {}
    for source, latent in latents.items():
        for kind in ("noise", "quantise"):
            measured = flip_bound_experiment(latent, eps_grid, kind=kind, seed=0)
            frame = pd.DataFrame(measured)
            frame["kind"] = kind
            frame["source"] = source
            frames.append(frame)
            checks[f"{source}/{kind}"] = check_inequality_chain(measured)
            print(f"  [{source:9s} {kind:9s}] chain: {checks[f'{source}/{kind}']}")
    return pd.concat(frames, ignore_index=True), checks


# --------------------------------------------------------------------------- #
# Part C -- behaviour under strictly decreasing maps (tie-aware, Remark 2)
# --------------------------------------------------------------------------- #


def _descriptor_reversal_errors(desc, Z, Zinv, perm) -> dict:
    """Per-scale reversal / invariance errors, using each scale's level-1 cell."""
    per_cell = desc.config.per_cell()
    extra = desc.config.per_scale_extra()
    out: dict[int, dict[str, float]] = {}
    offset = 0
    for stride, cells in zip(desc.strides_, desc.layout_):
        bop = offset                       # level-1 cell, block patterns
        exc = offset + 24                  # level-1 cell, exceedance
        rac = offset + len(cells) * per_cell
        ent = rac + 8
        out[stride] = {
            "bop_reversal_err": float(
                np.abs(Zinv[:, bop:bop + 24][:, perm] - Z[:, bop:bop + 24]).max()),
            "exc_reversal_err": float(
                np.abs(Zinv[:, exc:exc + 9][:, ::-1] - Z[:, exc:exc + 9]).max()),
            "rac_invariance_err": float(
                np.abs(Zinv[:, rac:rac + 8] - Z[:, rac:rac + 8]).max()),
            "ent_invariance_err": float(
                np.abs(Zinv[:, ent:ent + 1] - Z[:, ent:ent + 1]).max()),
        }
        offset += len(cells) * per_cell + extra
    return out


def part_c(X: np.ndarray, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reversal behaviour on 8-bit photographs vs on tie-free synthetic images."""
    from msocd.theory import (masked_block_histogram, no_tie_batch,
                              reversal_permutation, tie_free_block_mask)

    perm = reversal_permutation()
    rows: list[dict] = []

    # C1 -- real 8-bit images: many tied blocks, so the reversal is only partial.
    desc = MSOCD(n_scales=3)
    Z = desc.fit_transform(X)
    Zinv = desc.transform(255 - X)
    for scale, errs in _descriptor_reversal_errors(desc, Z, Zinv, perm).items():
        rows.append({"case": "mnist_8bit", "scale": scale, **errs})

    # C2 -- images with no ties at all: the reversal must be exact.
    Y = no_tie_batch(len(X), X.shape[1], X.shape[2], seed=seed)
    top = float(Y.max())
    desc2 = MSOCD(n_scales=3)
    ZY = desc2.fit_transform(Y)
    ZYinv = desc2.transform(top - Y)  # strictly decreasing map
    for scale, errs in _descriptor_reversal_errors(desc2, ZY, ZYinv, perm).items():
        rows.append({"case": "tie_free_synthetic", "scale": scale, **errs})
    table = pd.DataFrame(rows)

    # Per-image study: deviation from exact reversal vs the tie-free fraction.
    codes = block_codes(X)
    codes_inv = block_codes(255 - X)
    free = tie_free_block_mask(X)
    h_all = block_histogram_from_codes(codes)
    h_inv_all = block_histogram_from_codes(codes_inv)
    h_tf = masked_block_histogram(codes, free)
    h_inv_tf = masked_block_histogram(codes_inv, free)
    per_image = pd.DataFrame({
        "tie_free_fraction": free.mean(axis=1),
        "tv_unrestricted": 0.5 * np.abs(h_inv_all[:, perm] - h_all).sum(axis=1),
        "tv_tie_free_only": 0.5 * np.abs(h_inv_tf[:, perm] - h_tf).sum(axis=1),
    })
    corr = float(np.corrcoef(per_image["tie_free_fraction"],
                             per_image["tv_unrestricted"])[0, 1])
    print(f"  tie-free block fraction (MNIST): "
          f"mean {per_image['tie_free_fraction'].mean():.3f}, "
          f"range [{per_image['tie_free_fraction'].min():.3f}, "
          f"{per_image['tie_free_fraction'].max():.3f}]")
    print(f"  corr(tie-free fraction, TV deviation) = {corr:+.3f}")
    print(f"  restricted to tie-free blocks, residual TV = "
          f"{per_image['tv_tie_free_only'].max():.3e}")
    per_image.attrs["corr"] = corr
    return table, per_image


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=2000,
                    help="images used for the invariance battery")
    ap.add_argument("--n-latent", type=int, default=200,
                    help="images used for the stability experiment")
    args = ap.parse_args(argv)

    ensure_dirs()
    from msocd.datasets import load_mnist

    mnist = load_mnist()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(mnist), args.n, replace=False)
    X = mnist.X[idx]
    print(f"MNIST subset: {X.shape}")

    X_colour = None
    try:
        from msocd.datasets import load_cifar10

        cifar = load_cifar10()
        cidx = rng.choice(len(cifar), min(args.n, 500), replace=False)
        X_colour = cifar.X[cidx]
        print(f"CIFAR-10 colour subset: {X_colour.shape}")
    except FileNotFoundError as exc:
        print(f"  (colour checks skipped: {exc})")

    print("\n=== Part A: Theorem 1, exact invariance vs 8-bit quantisation ===")
    table_a = part_a(X, X_colour)
    table_a.to_csv(TABLES_DIR / "theory_invariance.csv", index=False)

    print("\n=== Part B: Theorem 2, stability chain ===")
    rng_b = np.random.default_rng(20260101)
    mnist_slate = X[:args.n_latent].astype(np.float64) / 255.0
    # Three fields, because the corollary's assumptions are not equally met.
    #  * iid_uniform: i.i.d. Uniform(0,1), so Corollary 1 holds exactly with M=1.
    #  * texture:     a realistic normalised texture field.  Its marginal is
    #                 arcsine-like and unbounded near the ends, so no finite M
    #                 exists and only the assumption-free part of Theorem 2
    #                 applies.
    #  * mnist:       integer-valued, so nearly every block contains a tie and
    #                 the bound is satisfied vacuously.
    h, w = mnist_slate.shape[1:]
    fields = {
        "iid_uniform": rng_b.random((args.n_latent, h, w)),
        "texture": None,  # filled below
        "mnist": mnist_slate,
    }
    try:
        from msocd.datasets import synthetic_textures

        _, _, continuous = synthetic_textures(n_per_class=max(args.n_latent // 6, 5),
                                              size=h, sigma=0.15, seed=11)
        fields["texture"] = continuous[:args.n_latent]
    except Exception as exc:  # pragma: no cover
        print(f"  (texture field unavailable: {exc})")
        fields.pop("texture")
    eps_grid = np.array([1e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2, 2.5e-2, 5e-2])
    table_b, checks = part_b(fields, eps_grid)
    table_b.to_csv(TABLES_DIR / "theory_flip_bound.csv", index=False)
    for source in fields:
        sub = table_b[table_b["source"] == source]
        print(f"  {source:12s} TV max {sub['tv'].max():.4f} | "
              f"P[A] min {sub['p_ambiguous'].min():.4f} | "
              f"assumption-free chain: "
              f"{checks[f'{source}/noise']['all_assumption_free'] and checks[f'{source}/quantise']['all_assumption_free']} | "
              f"density bound: "
              f"{checks[f'{source}/noise']['union_bound <= density_bound (needs bounded density)']}")
    from msocd.theory import estimate_density_bound

    for source, field in fields.items():
        print(f"  estimated M ({source:12s}) = {estimate_density_bound(field):.3f}")

    print("\n=== Part C: reversal behaviour under a strictly decreasing map ===")
    table_c, per_image_c = part_c(X[:200], seed=0)
    table_c.to_csv(TABLES_DIR / "theory_equivariance.csv", index=False)
    per_image_c.to_csv(TABLES_DIR / "theory_equivariance_per_image.csv", index=False)
    print(table_c.to_string(index=False))

    save_json({
        "part_a_rows": int(len(table_a)),
        "part_b_checks": checks,
        "part_c": table_c.to_dict(orient="records"),
        "part_c_tie_free_tv_correlation": per_image_c.attrs.get("corr"),
        "environment": environment_info(),
    }, TABLES_DIR / "theory.meta.json")

    print("\n=== summary of Part A (max over maps) ===")
    print(table_a.groupby("descriptor")[["exact_max_abs", "quant_mean_abs"]]
          .max().to_string())
    print("\nwrote theory_invariance.csv, theory_flip_bound.csv, "
          "theory_equivariance.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
