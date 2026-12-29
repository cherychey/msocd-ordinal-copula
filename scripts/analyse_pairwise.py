#!/usr/bin/env python
"""Paired contrasts of MSOCD against each competing descriptor.

Reads the raw paired-replication tables, computes per-replication clean ACC and
tone-map degradation (clean minus the mean of the two tone conditions), then
forms the paired difference MSOCD minus each competitor.  Reports the mean
difference, a percentile bootstrap 95% interval and a two-sided Wilcoxon
signed-rank p-value, with Holm correction over the complete family of
descriptor-contrast tests.

Output: ``results/tables/replication_pairwise_summary.csv``.

    python scripts/analyse_pairwise.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
TABLES = REPO / "results" / "tables"
OUT = TABLES / "replication_pairwise_summary.csv"
COMPETITORS = ("hog", "raw", "hist64", "randproj", "rank", "lbp")
SEED = 20260101
N_BOOT = 10000


def load(ds: str) -> pd.DataFrame:
    d = pd.read_csv(TABLES / f"replication_{ds}.csv")
    dims = ["replication", "clusterer", "descriptor"]
    wide = d.pivot_table(index=dims, columns="condition", values="acc").reset_index()
    wide["deg"] = wide["identity"] - 0.5 * (
        wide["gamma_0.45"] + wide["per_image_gamma"]
    )
    return wide


def bootstrap_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    rng = np.random.default_rng(SEED)
    rows = []
    for ds in ("mnist", "cifar10"):
        wide = load(ds)
        for clusterer in sorted(wide["clusterer"].unique()):
            sub = wide[wide["clusterer"] == clusterer]
            clean = sub.pivot(index="replication", columns="descriptor", values="identity")
            deg = sub.pivot(index="replication", columns="descriptor", values="deg")
            for outcome, frame in (("clean", clean), ("deg", deg)):
                for competitor in COMPETITORS:
                    if competitor not in frame.columns or "msocd" not in frame.columns:
                        continue
                    diff = (frame["msocd"] - frame[competitor]).to_numpy()
                    lo, hi = bootstrap_ci(diff, rng)
                    try:
                        p = float(wilcoxon(diff, alternative="two-sided",
                                           zero_method="wilcox").pvalue)
                    except ValueError:
                        p = 1.0
                    rows.append({
                        "dataset": ds,
                        "clusterer": clusterer,
                        "outcome": outcome,
                        "contrast": f"msocd-minus-{competitor}",
                        "n_reps": int(len(diff)),
                        "diff_mean": float(np.mean(diff)),
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "p_wilcoxon": p,
                    })

    out = pd.DataFrame(rows)
    # Holm across every paired test in the family.
    order = np.argsort(out["p_wilcoxon"].to_numpy())
    p = out["p_wilcoxon"].to_numpy()
    m = len(out)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    out["p_holm"] = adjusted
    out["significant_holm"] = out["p_holm"] < 0.05
    out = out.sort_values(["dataset", "clusterer", "outcome", "contrast"])
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(out)} rows, family m={m})")
    print(out[out["significant_holm"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
