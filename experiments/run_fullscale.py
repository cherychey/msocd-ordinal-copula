"""Full-scale runs: MNIST at 70000 images and CIFAR-10 at 60000.

The main factorial uses a stratified subsample so that the four clustering
back-ends (including the O(n^2) ones) are all affordable.  This script removes
that restriction for the most important descriptor comparison: every image of
both benchmarks is used, with mini-batch k-means, and a confirmation cell with
full k-means and a Gaussian mixture shows that the mini-batch approximation does
not change any conclusion.

    python experiments/run_fullscale.py --dataset mnist
    python experiments/run_fullscale.py --dataset cifar10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import run_grid, save_grid  # noqa: E402
from msocd.clustering import EmbeddingConfig  # noqa: E402
from msocd.utils import print_environment  # noqa: E402

DESCRIPTORS = ("msocd", "raw", "rank", "hist64", "randproj", "lbp")
CONDITIONS = ("identity", "gamma_0.45", "per_image_gamma", "hist_equalisation",
              "gaussian_noise_0.05")
CONFIRM_CONDITIONS = ("identity",)
CONFIRM_CLUSTERERS = ("kmeans", "gmm")
EMBED = EmbeddingConfig(n_components=50, whiten=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["mnist", "cifar10"])
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--descriptors", nargs="*", default=list(DESCRIPTORS))
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--no-confirm", action="store_true",
                    help="skip the exact k-means / GMM confirmation cells")
    ap.add_argument("--log-every", type=int, default=1)
    args = ap.parse_args(argv)

    print_environment()
    from msocd.datasets import load_cifar10, load_mnist

    ds = load_mnist() if args.dataset == "mnist" else load_cifar10()
    print(f"loaded {ds.summary()}")

    print(f"=== full-scale sweep: {len(args.descriptors)} descriptors x "
          f"{len(args.conditions)} conditions ===")
    result = run_grid(ds.X, ds.y, descriptors=tuple(args.descriptors),
                      conditions=tuple(args.conditions), clusterers=("minibatch",),
                      k=ds.n_classes, dataset=ds.name, embedding=EMBED,
                      seed=args.seed, log_every=args.log_every)
    save_grid(result, f"fullscale_{args.dataset}")

    frames = [result.to_dataframe()]
    if not args.no_confirm:
        print("\n=== confirmation: exact k-means and GMM on the clean data ===")
        confirm = run_grid(ds.X, ds.y, descriptors=tuple(args.descriptors),
                           conditions=CONFIRM_CONDITIONS,
                           clusterers=CONFIRM_CLUSTERERS, k=ds.n_classes,
                           dataset=ds.name, embedding=EMBED, seed=args.seed,
                           log_every=args.log_every)
        save_grid(confirm, f"fullscale_{args.dataset}_confirm")
        frames.append(confirm.to_dataframe())

    import pandas as pd

    df = pd.concat(frames, ignore_index=True)
    print(f"\n=== mean ACC by descriptor and condition (n = {len(ds)}) ===")
    print(df.pivot_table(index="descriptor", columns=["condition", "clusterer"],
                         values="acc").round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
