#!/usr/bin/env python
"""Learned-representation baseline on MNIST and CIFAR-10.

Trains a two-layer neural autoencoder on the clean images of each dataset
(unsupervised; no labels) and uses its 64-dimensional bottleneck as a learned
image representation. The same trained encoder is then applied to the clean
images and to tone-mapped images, followed by the same PCA embedding and four
clustering back-ends used in the main factorial.

Output: ``results/tables/learned_baseline.csv`` (+ meta).

    python experiments/run_learned_baseline.py --dataset mnist --n 4000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import TABLES_DIR, ensure_dirs, environment_info, save_json  # noqa: E402
from msocd.clustering import EmbeddingConfig, cluster, embed  # noqa: E402
from msocd.distortions import apply_distortion  # noqa: E402
from msocd.metrics import evaluate_clustering  # noqa: E402
from msocd.registry import make_extractor  # noqa: E402

EMBED = EmbeddingConfig(n_components=50, whiten=False)
DESCRIPTORS = ("msocd", "hog", "mlp_ae")
CONDITIONS = ("identity", "gamma_0.45", "per_image_gamma", "per_image_logistic")
CLUSTERERS = ("kmeans", "gmm", "ward", "spectral")


def load_dataset(name: str):
    from msocd.datasets import load_cifar10, load_mnist

    return load_mnist() if name == "mnist" else load_cifar10()


def flatten_unit(X: np.ndarray) -> np.ndarray:
    a = np.asarray(X, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., None]
    return a.reshape(len(a), -1) / 255.0


def hidden_features(model: MLPRegressor, X: np.ndarray) -> np.ndarray:
    """Bottleneck activations of the fitted autoencoder (before output layer)."""
    H = flatten_unit(X)
    for W, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        H = np.maximum(H @ W + b, 0.0)
    return H


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["mnist", "cifar10"])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--distortion-seed", type=int, default=0)
    args = ap.parse_args(argv)

    from msocd.datasets import subsample_dataset

    ensure_dirs()
    ds = load_dataset(args.dataset)
    if args.n < len(ds):
        ds = subsample_dataset(ds, args.n, seed=args.seed)
    print(f"dataset: {ds.summary()}", flush=True)

    Xflat = flatten_unit(ds.X)
    t0 = time.perf_counter()
    print("fitting MLP autoencoder on clean images...", flush=True)
    ae = MLPRegressor(
        hidden_layer_sizes=(256, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=60,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=8,
        random_state=args.seed,
        verbose=False,
    )
    ae.fit(Xflat, Xflat)
    fit_seconds = time.perf_counter() - t0
    print(f"  autoencoder fit: {fit_seconds:.1f}s, epochs={ae.n_iter_}", flush=True)

    rows = []
    for condition in CONDITIONS:
        Xd = (ds.X if condition == "identity"
              else apply_distortion(ds.X, condition, seed=args.distortion_seed))
        for name in DESCRIPTORS:
            if name == "mlp_ae":
                Z = hidden_features(ae, Xd)
            else:
                Z = make_extractor(name)(Xd)
            Ze = embed(Z, EMBED, seed=args.seed)
            for clusterer in CLUSTERERS:
                labels = cluster(Ze, clusterer, ds.n_classes, seed=args.seed)
                scores = evaluate_clustering(ds.y, labels)
                rows.append({
                    "dataset": args.dataset,
                    "descriptor": name,
                    "condition": condition,
                    "clusterer": clusterer,
                    "n": len(ds),
                    "k": ds.n_classes,
                    "dim_raw": Z.shape[1],
                    "dim_emb": Ze.shape[1],
                    "acc": scores["acc"],
                    "nmi": scores["nmi"],
                    "ari": scores["ari"],
                })
            print(f"  {condition:18s} {name:7s} done", flush=True)

    frame = pd.DataFrame(rows)
    stem = f"learned_baseline_{args.dataset}"
    frame.to_csv(TABLES_DIR / f"{stem}.csv", index=False)
    save_json({
        "dataset": args.dataset,
        "n": len(ds),
        "seed": args.seed,
        "distortion_seed": args.distortion_seed,
        "descriptors": list(DESCRIPTORS),
        "conditions": list(CONDITIONS),
        "clusterers": list(CLUSTERERS),
        "embedding": EMBED.__dict__,
        "autoencoder": {
            "hidden_layer_sizes": [256, 64],
            "epochs": int(ae.n_iter_),
            "fit_seconds": fit_seconds,
        },
        "environment": environment_info(),
    }, TABLES_DIR / f"{stem}.meta.json")
    print(f"wrote {TABLES_DIR / (stem + '.csv')} ({len(frame)} rows)")
    print(frame.pivot_table(index="descriptor", columns="condition",
                            values="acc").round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
