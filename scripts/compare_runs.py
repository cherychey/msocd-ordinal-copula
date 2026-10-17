#!/usr/bin/env python
"""Compare two runs of the same table, cell by cell.

Used to characterise what changed when a frozen step in the protocol is edited:
the shift between two runs of the *same* protocol is a noise estimate, whereas
the shift caused by changing the protocol is a bias, and the two must not be
confused. This script prints the statistics needed to tell them apart.

    python scripts/compare_runs.py --old old.csv --new new.csv
    python scripts/compare_runs.py --old old.csv --new new.csv --by clusterer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["descriptor", "condition", "clusterer"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True, type=Path)
    ap.add_argument("--new", required=True, type=Path)
    ap.add_argument("--metric", default="acc")
    ap.add_argument("--by", nargs="+", default=["clusterer"],
                    help="columns to group the summary by")
    args = ap.parse_args(argv)

    old = pd.read_csv(args.old)
    new = pd.read_csv(args.new)
    missing = [k for k in KEY if k not in old.columns or k not in new.columns]
    if missing:
        print(f"both files must have {KEY}; missing {missing}")
        return 1

    merged = old.merge(new, on=KEY, suffixes=("_old", "_new"))
    if merged.empty:
        print("no overlapping cells: the two runs cover different designs")
        return 1
    if len(merged) != len(old) or len(merged) != len(new):
        print(f"note: {len(old)} old rows, {len(new)} new rows, "
              f"{len(merged)} matched cells")

    delta = merged[f"{args.metric}_new"] - merged[f"{args.metric}_old"]
    absd = delta.abs()
    worst = absd.idxmax()

    print(f"{args.old.name}  ->  {args.new.name}")
    print(f"cells                : {len(merged)}")
    print(f"mean |delta {args.metric}| : {absd.mean():.4f}")
    print(f"median               : {absd.median():.4f}")
    print(f"max                  : {absd.max():.4f}  "
          f"({merged.loc[worst, 'descriptor']} / {merged.loc[worst, 'condition']} / "
          f"{merged.loc[worst, 'clusterer']})")
    print(f"mean signed delta    : {delta.mean():+.4f}  "
          "(a consistent sign means a systematic change, not run noise)")
    print(f"share of cells with delta > 0 : {(delta > 0).mean():.1%}")

    for col in args.by:
        if col not in merged.columns:
            continue
        print(f"\nby {col}:")
        g = merged.groupby(col).apply(
            lambda d: pd.Series({
                "mean_delta": (d[f"{args.metric}_new"] - d[f"{args.metric}_old"]).mean(),
                "mean_abs": (d[f"{args.metric}_new"] - d[f"{args.metric}_old"]).abs().mean(),
                "n": len(d),
            }), include_groups=False)
        for name, row in g.iterrows():
            print(f"  {str(name):12s} mean={row['mean_delta']:+.4f}  "
                  f"|delta|={row['mean_abs']:.4f}  n={int(row['n'])}")

    # Two runs of one protocol give two draws per cell; half their spread is a
    # crude standard error for any single cell, and it is exactly the quantity
    # that decides whether a quoted difference is measurable at all.
    sd = float(np.sqrt(((delta - delta.mean()) ** 2).mean()))
    print(f"\nspread of the shift (sd) : {sd:.4f}")
    print(f"implies SE per cell ~ {sd / np.sqrt(2):.4f} if both runs are "
          "comparable draws of one protocol")
    print("if the signed mean dominates this spread, the two runs differ by a "
          "protocol change, not by noise -- see CHANGELOG.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
