"""Cluster stability and data-driven choice of the number of clusters.

Two questions that a clustering paper has to answer but that a single table of
ACC cannot:

1. *Are the clusters reproducible?*  Measured by the subsampling stability of
   Ben-Hur, Elisseeff and Guyon (2002): two overlapping 80% subsamples are
   clustered independently and the adjusted Rand index is computed on the shared
   points.  A descriptor that clusters the sampling noise scores low even when
   its ACC looks acceptable.

2. *Does the number of clusters have to be supplied?*  For every descriptor the
   number of clusters is chosen from the data alone by maximising the average
   silhouette over ``k = 2..20``; the script reports how often the choice lands on
   the true value ``k = 10``.

    python experiments/run_stability.py --dataset mnist --n 8000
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
from msocd.clustering import EmbeddingConfig, embed, select_k  # noqa: E402
from msocd.metrics import clustering_accuracy, evaluate_clustering  # noqa: E402
from msocd.registry import make_extractor  # noqa: E402
from msocd.stability import subsample_stability  # noqa: E402
from msocd.utils import Timer  # noqa: E402

DESCRIPTORS = ("msocd", "raw", "rank", "hist64", "randproj", "gabor", "lbp", "hog")
CONDITIONS = ("identity", "per_image_gamma")
EMBED = EmbeddingConfig(n_components=50, whiten=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["digits", "mnist", "cifar10"])
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--k-max", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--descriptors", nargs="*", default=list(DESCRIPTORS))
    args = ap.parse_args(argv)

    ensure_dirs()
    from msocd.datasets import (load_cifar10, load_digits_small, load_mnist,  # noqa: E402
                                subsample_dataset)

    loaders = {"digits": load_digits_small, "mnist": load_mnist,
               "cifar10": load_cifar10}
    ds = loaders[args.dataset]()
    if args.dataset != "digits" and args.n < len(ds):
        ds = subsample_dataset(ds, args.n, seed=args.seed)
    print(f"dataset: {ds.summary()}")

    from msocd.distortions import apply_distortion

    rows: list[dict] = []
    for descriptor in args.descriptors:
        extract = make_extractor(descriptor)
        for condition in CONDITIONS:
            Xd = ds.X if condition == "identity" else apply_distortion(
                ds.X, condition, seed=args.seed)
            with Timer(f"{descriptor}/{condition} features"):
                Z = extract(Xd)
            Ze = embed(Z, EMBED, seed=args.seed)
            with Timer(f"{descriptor}/{condition} stability"):
                stab = subsample_stability(Ze, "kmeans", ds.n_classes,
                                           n_pairs=args.n_pairs, frac=0.8,
                                           seed=args.seed)
            with Timer(f"{descriptor}/{condition} select-k"):
                choice = select_k(Ze, method="kmeans",
                                  k_grid=tuple(range(2, args.k_max + 1)),
                                  criterion="silhouette", seed=args.seed)
            # ACC at the data-driven k, to see the cost of not knowing k.
            from msocd.clustering import cluster

            labels_hat = cluster(Ze, "kmeans", choice.k, seed=args.seed)
            # Always computed.  An earlier version wrote NaN unless the selected
            # k happened to equal the number of classes, which -- since no
            # descriptor ever selects ten -- left the column empty in every row
            # and hid the one number that shows the cost of a wrong k.
            # clustering_accuracy handles the rectangular case by padding, so
            # the value is the best relabelling of the partition found against
            # the true classes, and it drops when k is wrong, which is the point.
            acc_hat = clustering_accuracy(ds.y, labels_hat)
            rows.append({
                "dataset": ds.name,
                "descriptor": descriptor,
                "condition": condition,
                "n": len(ds),
                "stability_mean_ari": stab.mean_ari,
                "stability_sd_ari": stab.sd_ari,
                "stability_pairs": stab.n_pairs,
                "k_selected": choice.k,
                "k_true": ds.n_classes,
                "k_correct": int(choice.k == ds.n_classes),
                "silhouette_at_selected": choice.scores.get(choice.k, float("nan")),
                "acc_at_selected_k": acc_hat,
                "n_features_raw": int(Z.shape[1]),
            })
            print(f"  {descriptor:10s} {condition:20s} "
                  f"stability={stab.mean_ari:.3f}  k_hat={choice.k} "
                  f"(true {ds.n_classes})", flush=True)

    frame = pd.DataFrame(rows)
    stem = f"stability_{args.dataset}"
    frame.to_csv(TABLES_DIR / f"{stem}.csv", index=False)
    # Record the embedding as well as the CLI arguments: the whitening flag is
    # the one protocol detail that silently differed between drivers once, and
    # scripts/verify_results.py now checks it across every table.
    save_json({"args": vars(args), "embedding": EMBED.__dict__,
               "environment": environment_info()},
              TABLES_DIR / f"{stem}.meta.json")
    print(f"\nwrote {TABLES_DIR / (stem + '.csv')}")
    print(frame[["descriptor", "condition", "stability_mean_ari",
                 "k_selected", "k_correct"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
