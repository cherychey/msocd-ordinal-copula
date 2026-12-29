"""Real-data stress test under unknown per-image tone curves.

The main factorial of Section 6.4 applies the *same* tone map to every image, so
a global normalisation could in principle remove it.  Here each image receives
its own random strictly increasing tone curve (``per_image_spline``), which is
what happens when the camera response or the auto-contrast differs across a
collection: no single normalisation can undo it.  MSOCD is invariant to each
curve in exact arithmetic; the competing descriptors are not.

Output: ``results/tables/practical_<dataset>.csv`` (+ meta), one row per
(descriptor, condition, clusterer).

    python experiments/run_practical.py --dataset mnist --n 4000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import TABLES_DIR, ensure_dirs, environment_info, run_grid, save_json  # noqa: E402
from msocd.clustering import EmbeddingConfig  # noqa: E402

EMBED = EmbeddingConfig(n_components=50, whiten=False)
DESCRIPTORS = ("msocd", "hog", "raw", "rank", "hist64", "lbp", "randproj")
CONDITIONS = ("identity", "per_image_spline", "per_image_logistic")
CLUSTERERS = ("kmeans", "gmm", "ward", "spectral")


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
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["mnist", "cifar10"])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--distortion-seed", type=int, default=0)
    ap.add_argument("--feature-chunk", type=int, default=1000)
    args = ap.parse_args(argv)

    from msocd.datasets import subsample_dataset

    ensure_dirs()
    ds = load_dataset(args.dataset)
    if args.n < len(ds):
        ds = subsample_dataset(ds, args.n, seed=args.seed)

    print(f"dataset: {ds.summary()}")
    print(f"descriptors: {DESCRIPTORS}")
    print(f"conditions: {CONDITIONS}")

    t0 = time.perf_counter()
    result = run_grid(
        ds.X, ds.y,
        descriptors=DESCRIPTORS,
        conditions=CONDITIONS,
        clusterers=CLUSTERERS,
        k=ds.n_classes,
        dataset=ds.name,
        embedding=EMBED,
        seed=args.seed,
        distortion_seed=args.distortion_seed,
        feature_chunk=args.feature_chunk,
        log_every=7,
    )
    frame = result.to_dataframe()
    stem = f"practical_{args.dataset}"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES_DIR / f"{stem}.csv", index=False)
    save_json({
        "dataset": args.dataset,
        "n": int(len(ds)),
        "seed": args.seed,
        "distortion_seed": args.distortion_seed,
        "descriptors": list(DESCRIPTORS),
        "conditions": list(CONDITIONS),
        "clusterers": list(CLUSTERERS),
        "embedding": EMBED.__dict__,
        "wall_seconds": time.perf_counter() - t0,
        "environment": environment_info(),
    }, TABLES_DIR / f"{stem}.meta.json")
    print(f"\nwrote {TABLES_DIR / (stem + '.csv')}  ({len(frame)} rows)")
    print("\n=== mean ACC by descriptor and condition ===")
    print(frame.pivot_table(index="descriptor", columns="condition",
                            values="acc").round(3).to_string())
    print("\n=== degradation (clean - per_image_spline) ===")
    piv = frame.pivot_table(index="descriptor", columns="condition", values="acc")
    if "identity" in piv and "per_image_spline" in piv:
        print((piv["identity"] - piv["per_image_spline"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
