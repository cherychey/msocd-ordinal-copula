#!/usr/bin/env python
"""Paired analysis of the replication study.

Reads ``results/tables/replication_<dataset>.csv`` and writes
``replication_<dataset>_summary.csv``, which the macro generator and the paper
consume.

The contrast is **paired**: for replication ``r`` and descriptor ``d``

    deg_r = ACC_r(identity) - mean_{tone} ACC_r(tone)

uses the same 2000 images, the same feature extraction seed and the same
clustering seed in both arms, so the subsample variance cancels. What remains is
the effect of the tone map plus the restart variance of the clustering, and the
confidence interval over replications quantifies both.

Three numbers are reported per (descriptor, back-end):

* ``deg_mean`` with a percentile bootstrap 95% interval over replications;
* a two-sided Wilcoxon signed-rank p-value against the null of no change. The
  signed-rank test is used rather than a t-test because with twenty paired
  replications the normality of the differences is not something we can assume;
* the same for the clean accuracy, so the paper can quote a CI on it.

    python scripts/analyse_replication.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
TABLES = REPO / "results" / "tables"

N_BOOT = 10000
RNG = np.random.default_rng(20260101)


def bootstrap_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    idx = RNG.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    lo = float(np.quantile(means, (1 - level) / 2))
    hi = float(np.quantile(means, 1 - (1 - level) / 2))
    return lo, hi


def wilcoxon_p(x: np.ndarray) -> float:
    """Two-sided signed-rank p-value; 1.0 when every difference is zero."""
    if len(x) < 2 or np.allclose(x, 0.0):
        return 1.0
    try:
        return float(stats.wilcoxon(x, alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def analyse(stem: str, label: str | None = None) -> pd.DataFrame | None:
    path = TABLES / f"{stem}.csv"
    if not path.exists():
        print(f"  missing {path.name}")
        return None
    df = pd.read_csv(path)
    dataset = label or stem.replace("replication_", "")

    rows: list[dict] = []
    for (desc, cl), g in df.groupby(["descriptor", "clusterer"]):
        wide = g.pivot_table(index="replication", columns="condition", values="acc")
        if "identity" not in wide.columns:
            continue
        tones = [c for c in wide.columns if c != "identity"]
        deg = (wide["identity"] - wide[tones].mean(axis=1)).to_numpy()
        clean = wide["identity"].to_numpy()

        clean_lo, clean_hi = bootstrap_ci(clean)
        deg_lo, deg_hi = bootstrap_ci(deg)
        rows.append({
            "dataset": dataset,
            "descriptor": desc,
            "clusterer": cl,
            "n_reps": len(deg),
            "acc_clean_mean": float(clean.mean()),
            "acc_clean_lo": clean_lo,
            "acc_clean_hi": clean_hi,
            "deg_mean": float(deg.mean()),
            "deg_lo": deg_lo,
            "deg_hi": deg_hi,
            "deg_sd": float(deg.std(ddof=1)) if len(deg) > 1 else float("nan"),
            "deg_p_wilcoxon": wilcoxon_p(deg),
            # Significance is decided by the signed-rank test, not by the
            # bootstrap interval.  The two can disagree -- an interval of the
            # mean can exclude zero while the median difference does not, when
            # one replication carries a large deviation -- and when they do it is
            # the rank test that should be believed, because it does not assume
            # the differences are symmetric.  The interval stays in the table as
            # a description of the spread.
            "deg_significant": bool(wilcoxon_p(deg) < 0.05),
        })

    out = pd.DataFrame(rows).sort_values(["clusterer", "deg_mean"])
    out.to_csv(TABLES / f"{stem}_summary.csv", index=False)
    print(f"  wrote {stem}_summary.csv  ({len(out)} rows)")

    print(f"\n=== {dataset.upper()}: clean ACC, deg = ACC(clean) - mean ACC(tone maps) ===")
    for cl in out["clusterer"].unique():
        sub = out[out.clusterer == cl]
        print(f"\n  back-end: {cl}")
        print(f"  {'descriptor':10s} {'clean [95% CI]':>26s} "
              f"{'deg [95% CI]':>26s} {'p':>8s}  sig")
        for _, r in sub.iterrows():
            print(f"  {r.descriptor:10s} "
                  f"{r.acc_clean_mean:6.3f} [{r.acc_clean_lo:5.3f},{r.acc_clean_hi:5.3f}] "
                  f"{r.deg_mean:+7.3f} [{r.deg_lo:+5.3f},{r.deg_hi:+5.3f}] "
                  f"{r.deg_p_wilcoxon:8.4f}  {'yes' if r.deg_significant else 'no'}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"],
                    help="short names: mnist, cifar10, or a full stem such as "
                         "replication_ablation_mnist")
    args = ap.parse_args(argv)

    print("=== paired analysis of the replication study ===")
    found = 0
    for name in args.datasets:
        stem = name if name.startswith("replication_") else f"replication_{name}"
        label = stem.replace("replication_", "")
        if analyse(stem, label) is not None:
            found += 1
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
