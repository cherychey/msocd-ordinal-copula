#!/usr/bin/env python
"""Controlled simulation isolating invariance from local spatial structure.

Compares MSOCD with a fixed-quantization sibling of itself. The sibling uses
the same architecture, blocks, scales and pyramid, but rounds intensities to a
fixed number of levels before computing the descriptor. It therefore has the
same local structure but is not invariant to monotone tone maps: the tone map
changes which pixels fall on the same side of a quantization boundary.

Output: ``results/tables/invariance_control_summary.csv``.

    python experiments/run_invariance_control.py --reps 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import TABLES_DIR, ensure_dirs  # noqa: E402
from msocd.clustering import EmbeddingConfig, cluster, embed  # noqa: E402
from msocd.datasets import synthetic_textures  # noqa: E402
from msocd.distortions import apply_distortion  # noqa: E402
from msocd.metrics import evaluate_clustering  # noqa: E402
from msocd.registry import make_extractor  # noqa: E402

EMBED = EmbeddingConfig(n_components=40, whiten=False)
TONE_MAPS = ("identity", "gamma_0.45", "per_image_gamma")
DESCRIPTORS = ("msocd", "msocd_q16", "msocd_q8", "raw", "rank", "hist64", "lbp")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260101)
    args = ap.parse_args(argv)

    ensure_dirs()
    rows = []
    for rep in range(args.reps):
        X, y, _ = synthetic_textures(n_per_class=50, size=32, sigma=0.15,
                                     seed=args.seed + rep)
        for tone in TONE_MAPS:
            Xd = X if tone == "identity" else apply_distortion(X, tone,
                                                               seed=args.seed + rep)
            for name in DESCRIPTORS:
                Z = make_extractor(name)(Xd)
                Ze = embed(Z, EMBED, seed=args.seed + rep)
                labels = cluster(Ze, "kmeans", 6, seed=args.seed + rep)
                scores = evaluate_clustering(y, labels)
                rows.append({
                    "experiment": "invariance_control",
                    "replication": rep,
                    "tone": tone,
                    "descriptor": name,
                    "acc": scores["acc"],
                    "nmi": scores["nmi"],
                    "ari": scores["ari"],
                })
        if (rep + 1) % 10 == 0:
            print(f"  control {rep + 1}/{args.reps}", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES_DIR / "invariance_control_raw.csv", index=False)

    out = []
    for (tone, name), block in raw.groupby(["tone", "descriptor"]):
        vals = block["acc"].to_numpy()
        out.append({
            "experiment": "invariance_control",
            "tone": tone,
            "descriptor": name,
            "n_reps": len(vals),
            "acc_mean": float(np.mean(vals)),
            "acc_sd": float(np.std(vals, ddof=1)),
            "acc_lo": float(np.percentile(vals, 2.5)),
            "acc_hi": float(np.percentile(vals, 97.5)),
        })
    summary = pd.DataFrame(out)
    summary.to_csv(TABLES_DIR / "invariance_control_summary.csv", index=False)
    print(f"wrote {TABLES_DIR / 'invariance_control_summary.csv'} "
          f"({len(summary)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
