#!/usr/bin/env python
"""Replicate the headline comparison over independent subsamples.

The single-run factorial in ``grid_*_main.csv`` gives one accuracy per cell, and
a difference of 0.02 between two cells is not interpretable without knowing how
much that number moves when the subsample and the clustering restarts change.
This driver answers exactly that: it repeats a *narrow* design (every descriptor,
the clean condition plus two tone maps, two back-ends) over ``--reps``
independent class-balanced subsamples, so that every replication yields a
**paired** contrast between a tone map and the clean image of the same images.

The pairing matters. Comparing `ACC(tone)` in one run against `ACC(clean)` in
another would fold the subsample variance into the effect; here both arms of the
contrast are computed on the same drawings, per replication, and the analysis in
``scripts/analyse_replication.py`` tests the resulting paired differences against
zero.

Output: ``results/tables/replication_<dataset>.csv``, one row per
(replication, descriptor, condition, clusterer).

    python experiments/run_replication.py --dataset mnist --reps 20 --n 2000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import TABLES_DIR, ensure_dirs, environment_info, run_grid, save_json  # noqa: E402
from msocd.clustering import EmbeddingConfig  # noqa: E402

EMBED = EmbeddingConfig(n_components=50, whiten=False)

#: Every descriptor compared in Table 3 of the paper.
DESCRIPTORS = ("msocd", "raw", "rank", "hist64", "randproj", "lbp", "hog")

#: The clean reference plus the two tone maps the paper discusses by name.
CONDITIONS = ("identity", "gamma_0.45", "per_image_gamma")

#: k-means covers the partitional side, Ward the hierarchical side.  GMM and
#: spectral are omitted because the replication budget is better spent on more
#: subsamples than on more back-ends.
CLUSTERERS = ("kmeans", "ward")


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
    ap.add_argument("--dataset", required=True, choices=["digits", "mnist", "cifar10"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--feature-chunk", type=int, default=2000)
    # The default design is the headline comparison.  Passing --descriptors with
    # the ablation variants turns this into a replication of the ablation, which
    # is what justifies choosing three scales, a 1+2+4 pyramid and an entropy
    # coordinate at all: a single-run ablation cannot.
    ap.add_argument("--descriptors", nargs="+", default=list(DESCRIPTORS))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--clusterers", nargs="+", default=list(CLUSTERERS))
    ap.add_argument("--stem", default=None,
                    help="output stem (default replication_<dataset>)")
    args = ap.parse_args(argv)

    from msocd.datasets import subsample_dataset

    stem = args.stem or f"replication_{args.dataset}"
    ensure_dirs()
    ds = load_dataset(args.dataset)
    print(f"loaded {ds.summary()}")
    print(f"design: {len(args.descriptors)} descriptors x {len(args.conditions)} "
          f"conditions x {len(args.clusterers)} back-ends, {args.reps} replications")

    frames: list[pd.DataFrame] = []
    t_start = time.perf_counter()
    for rep in range(1, args.reps + 1):
        seed = args.seed + rep
        sub = subsample_dataset(ds, args.n, seed=seed) if args.n < len(ds) else ds
        t0 = time.perf_counter()
        result = run_grid(
            sub.X, sub.y,
            descriptors=tuple(args.descriptors),
            conditions=tuple(args.conditions),
            clusterers=tuple(args.clusterers),
            k=sub.n_classes,
            dataset=f"{args.dataset}[rep{rep}]",
            embedding=EMBED,
            seed=seed,
            distortion_seed=rep,
            feature_chunk=args.feature_chunk,
            verbose=False,
        )
        frame = result.to_dataframe()
        frame.insert(0, "replication", rep)
        frame.insert(1, "subsample_seed", seed)
        frames.append(frame)
        print(f"  replication {rep:3d}/{args.reps}  n={len(sub):5d}  "
              f"({time.perf_counter() - t0:5.1f}s, "
              f"{time.perf_counter() - t_start:6.1f}s total)", flush=True)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(TABLES_DIR / f"{stem}.csv", index=False)
    save_json({
        "dataset": args.dataset,
        "replications": args.reps,
        "n": args.n,
        "seed": args.seed,
        "descriptors": list(args.descriptors),
        "conditions": list(args.conditions),
        "clusterers": list(args.clusterers),
        "embedding": EMBED.__dict__,
        "wall_seconds": time.perf_counter() - t_start,
        "environment": environment_info(),
    }, TABLES_DIR / f"{stem}.meta.json")
    print(f"\nwrote {TABLES_DIR / (stem + '.csv')}  ({len(out)} rows)")

    pivot = out[out.condition == "identity"].pivot_table(
        index="descriptor", columns="clusterer", values="acc", aggfunc="mean")
    print("\nmean clean ACC over replications:")
    print(pivot.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
