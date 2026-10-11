"""Main factorial grid: descriptor x photometric condition x clustering back-end.

Examples
--------
    python experiments/run_grid.py --dataset cifar10 --n 8000 --table main
    python experiments/run_grid.py --dataset mnist   --n 8000 --table ablation
    python experiments/run_grid.py --dataset digits  --table main

``--table main``
    The headline table.  Eight descriptors (MSOCD plus seven competitors) under
    eleven photometric conditions and four clustering back-ends.  Three of the
    conditions are negative controls: ``inversion`` is strictly decreasing,
    ``brightness_clip`` is not injective and ``gaussian_noise_0.05`` is not
    pointwise monotone at all.

``--table ablation``
    MSOCD against its own parts (each block removed) and against one, two and
    four dyadic scales, under three conditions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import run_grid, save_grid  # noqa: E402
from msocd.clustering import EmbeddingConfig  # noqa: E402
from msocd.registry import ABLATION_ORDER, MAIN_ORDER  # noqa: E402
from msocd.utils import print_environment  # noqa: E402

CONDITIONS_MAIN = (
    "identity",
    "gamma_0.45",
    "gamma_2.20",
    "log1p",
    "affine",
    "hist_equalisation",
    "per_image_gamma",
    "per_image_affine_gamma",
    "inversion",
    "brightness_clip",
    "gaussian_noise_0.05",
)

CONDITIONS_ABLATION = ("identity", "gamma_0.45", "per_image_gamma")

CLUSTERERS_MAIN = ("kmeans", "gmm", "ward", "spectral")
CLUSTERERS_ABLATION = ("kmeans",)

#: Gabor energies are evaluated on the small benchmark only.  They cost roughly
#: a second per thousand images at 28x28 because the filter bank is applied per
#: image, and they add nothing that HOG and LBP do not already cover; the main
#: tables therefore use this subset.
DESCRIPTORS_LARGE = ("msocd", "raw", "rank", "hist64", "randproj", "lbp", "hog")


def load_dataset(name: str):
    from msocd.datasets import load_cifar10, load_digits_small, load_mnist

    if name == "digits":
        return load_digits_small()
    if name == "mnist":
        return load_mnist()
    if name == "cifar10":
        return load_cifar10()
    raise ValueError(f"unknown dataset {name!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True,
                    choices=["digits", "mnist", "cifar10"])
    ap.add_argument("--table", default="main", choices=["main", "ablation"])
    ap.add_argument("--n", type=int, default=8000,
                    help="stratified subsample size (ignored for digits)")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--embed-dim", type=int, default=50)
    ap.add_argument("--whiten", action="store_true",
                    help="PCA whitening. Off by default: the pilot study in "
                         "Section 5.4 of the paper found it costs MSOCD about "
                         "0.06 ACC on MNIST and helps no descriptor.")
    ap.add_argument("--log-every", type=int, default=20,
                    help="print progress every this many descriptors x conditions")
    ap.add_argument("--feature-chunk", type=int, default=1000,
                    help="images processed at a time when embedding")
    ap.add_argument("--descriptors", nargs="*", default=None,
                    help="override the descriptor list")
    ap.add_argument("--conditions", nargs="*", default=None,
                    help="override the condition list")
    ap.add_argument("--clusterers", nargs="*", default=None,
                    help="override the clustering back-ends")
    args = ap.parse_args(argv)

    print_environment()
    ds = load_dataset(args.dataset)
    print(f"loaded {ds.summary()}")

    if args.dataset != "digits" and args.n < len(ds):
        from msocd.datasets import subsample_dataset

        ds = subsample_dataset(ds, args.n, seed=args.seed)
        print(f"subsampled to {ds.summary()}")

    if args.table == "main":
        descriptors, conditions, clusterers = MAIN_ORDER, CONDITIONS_MAIN, CLUSTERERS_MAIN
        if args.dataset != "digits" and args.descriptors is None:
            # Gabor is dropped from the large main tables only; the ablation set
            # is made of MSOCD variants and is unaffected.
            descriptors = tuple(d for d in descriptors if d in DESCRIPTORS_LARGE)
    else:
        descriptors, conditions, clusterers = (ABLATION_ORDER, CONDITIONS_ABLATION,
                                               CLUSTERERS_ABLATION)
    if args.descriptors:
        descriptors = tuple(args.descriptors)
    if args.conditions:
        conditions = tuple(args.conditions)
    if args.clusterers:
        clusterers = tuple(args.clusterers)

    embedding = EmbeddingConfig(n_components=args.embed_dim, whiten=args.whiten)
    print(f"grid: {len(descriptors)} descriptors x {len(conditions)} conditions "
          f"x {len(clusterers)} clusterers = "
          f"{len(descriptors) * len(conditions) * len(clusterers)} fits")

    result = run_grid(ds.X, ds.y, descriptors=descriptors, conditions=conditions,
                      clusterers=clusterers, k=ds.n_classes, dataset=ds.name,
                      embedding=embedding, seed=args.seed,
                      feature_chunk=args.feature_chunk,
                      log_every=args.log_every)

    stem = f"grid_{args.dataset}_{args.table}"
    save_grid(result, stem)

    df = result.to_dataframe()
    print("\n=== mean ACC by descriptor and condition ===")
    print(df.pivot_table(index="descriptor", columns="condition",
                         values="acc").round(3).to_string())
    print("\n=== mean ACC by descriptor and clusterer ===")
    print(df.pivot_table(index="descriptor", columns="clusterer",
                         values="acc").round(3).to_string())
    print("\n=== mean ACC by condition and clusterer (all descriptors) ===")
    print(df.pivot_table(index="condition", columns="clusterer",
                         values="acc").round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
