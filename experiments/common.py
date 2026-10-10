"""Shared experiment harness.

Every driver in ``experiments/`` reduces to a call to :func:`run_grid`, which
walks the full factorial

    descriptor  x  photometric condition  x  clustering back-end

and returns one row per cell with ACC, NMI, ARI, the realised number of clusters
and the wall-clock cost of both stages.  Keeping the loop in one place is what
makes the tables in the paper reproducible from a single command.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msocd.clustering import (EmbeddingConfig, cluster,  # noqa: E402
                              embed_streaming)
from msocd.distortions import DISTORTIONS, apply_distortion  # noqa: E402
from msocd.metrics import evaluate_clustering  # noqa: E402
from msocd.registry import DESCRIPTOR_LABELS, make_extractor  # noqa: E402
from msocd.utils import (FIGURES_DIR, TABLES_DIR, Timer, ensure_dirs,  # noqa: E402
                         environment_info, save_json, set_seed)


@dataclass
class GridResult:
    """A tidy table plus the metadata needed to restate the protocol."""

    rows: list[dict]
    meta: dict

    def to_dataframe(self):
        import pandas as pd

        return pd.DataFrame(self.rows)


def run_grid(X: np.ndarray, y: np.ndarray, *,
             descriptors: Sequence[str],
             conditions: Sequence[str],
             clusterers: Sequence[str],
             k: int,
             dataset: str,
             embedding: EmbeddingConfig | None = None,
             seed: int = 0,
             distortion_seed: int = 0,
             feature_chunk: int = 1000,
             verbose: bool = True,
             log_every: int = 20) -> GridResult:
    """Run every (descriptor, condition, clusterer) cell and collect the metrics.

    Parameters
    ----------
    X, y:
        Native image batch and integer labels.
    descriptors:
        Names understood by :func:`msocd.registry.make_extractor`.
    conditions:
        Keys of :data:`msocd.distortions.DISTORTIONS`; ``"identity"`` is the
        clean reference.
    clusterers:
        Names understood by :func:`msocd.clustering.cluster`.
    k:
        Number of clusters, equal to the number of ground-truth classes.
    dataset:
        Label stored in every row.
    """
    ensure_dirs()
    embedding = embedding or EmbeddingConfig()
    set_seed(seed)
    rows: list[dict] = []
    t_start = time.perf_counter()
    total_cells = len(descriptors) * len(conditions)
    cell = 0

    for descriptor in descriptors:
        extractor = make_extractor(descriptor)
        for condition in conditions:
            cell += 1
            Xd = X if condition == "identity" else apply_distortion(
                X, condition, seed=distortion_seed)

            def extract(sl, Xd=Xd, extractor=extractor):
                return extractor(Xd[sl])

            t0 = time.perf_counter()
            # The raw descriptor can be far wider than memory allows (MSOCD on
            # 60000 colour images is several gigabytes), so features are produced
            # and embedded chunk by chunk.
            dim_raw = int(np.asarray(extractor(Xd[:2])).shape[1])
            Ze = embed_streaming(extract, len(Xd), embedding, seed=seed,
                                 chunk=feature_chunk)
            t_feat = time.perf_counter() - t0
            for method in clusterers:
                t1 = time.perf_counter()
                labels = cluster(Ze, method, k, seed=seed)
                t_clu = time.perf_counter() - t1
                scores = evaluate_clustering(y, labels)
                rows.append({
                    "dataset": dataset,
                    "descriptor": descriptor,
                    "descriptor_label": DESCRIPTOR_LABELS.get(descriptor, descriptor),
                    "condition": condition,
                    "clusterer": method,
                    "n": int(len(y)),
                    "k": int(k),
                    "dim_raw": dim_raw,
                    "dim_emb": int(Ze.shape[1]),
                    "acc": scores["acc"],
                    "nmi": scores["nmi"],
                    "ari": scores["ari"],
                    "n_clusters_found": scores["n_clusters_found"],
                    "time_features_s": t_feat,
                    "time_cluster_s": t_clu,
                })
            del Ze, Xd
            if verbose and (cell % log_every == 0 or cell == total_cells):
                print(f"  [{dataset}] cell {cell}/{total_cells} "
                      f"{descriptor:12s} x {condition:22s} "
                      f"({time.perf_counter() - t_start:6.1f}s elapsed)",
                      flush=True)

    meta = {
        "dataset": dataset,
        "n": int(len(y)),
        "image_shape": list(np.shape(X)[1:]),
        "k": int(k),
        "descriptors": list(descriptors),
        "conditions": list(conditions),
        "clusterers": list(clusterers),
        "embedding": embedding.__dict__,
        "seed": seed,
        "distortion_seed": distortion_seed,
        "wall_seconds": time.perf_counter() - t_start,
        "environment": environment_info(),
    }
    return GridResult(rows=rows, meta=meta)


def save_grid(result: GridResult, stem: str, *, save_meta: bool = True) -> Path:
    """Write a grid to ``results/tables/<stem>.csv`` (+ ``.meta.json``)."""
    ensure_dirs()
    df = result.to_dataframe()
    csv_path = TABLES_DIR / f"{stem}.csv"
    df.to_csv(csv_path, index=False)
    if save_meta:
        save_json(result.meta, TABLES_DIR / f"{stem}.meta.json")
    print(f"  wrote {csv_path}  ({len(df)} rows)")
    return csv_path


def load_grid(stem: str):
    import pandas as pd

    return pd.read_csv(TABLES_DIR / f"{stem}.csv")


def summarise(df, index: Iterable[str], column: str = "acc"):
    """Mean of ``column`` over the remaining dimensions, as a pivot table."""
    import pandas as pd

    return pd.pivot_table(df, values=column, index=list(index),
                          aggfunc="mean")
