"""Controlled simulation study with known ground truth.

Five experiments, each replications x tone map x descriptor:

``sim_main``    the headline comparison over five tone maps (200 replications)
``sim_noise``   signal-to-noise sweep at a fixed per-image tone map
``sim_size``    sample-size sweep (10 to 80 images per class)
``sim_scales``  how many dyadic scales to keep
``sim_free``    "free clustering": four back-ends plus a data-driven choice of k

Because the generating process is known, every quantity is measured against the
true partition, and because the tone map is a *design factor*, the invariance
claim is measured rather than asserted.  A ``theory_tv_gap`` column reports, for
each replication, the total variation distance between the block-pattern
histogram of the real-valued transformed image and that of its 8-bit
quantisation -- the quantity bounded in Theorem 2.

Run with::

    python experiments/run_simulation.py --reps 200
    python experiments/run_simulation.py --quick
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
from msocd.clustering import EmbeddingConfig, cluster, embed, select_k  # noqa: E402
from msocd.datasets import synthetic_textures  # noqa: E402
from msocd.descriptors import MSOCD  # noqa: E402
from msocd.distortions import apply_distortion  # noqa: E402
from msocd.metrics import evaluate_clustering  # noqa: E402
from msocd.registry import make_extractor  # noqa: E402
from msocd.stability import bootstrap_interval  # noqa: E402

K_TRUE = 6
#: Same embedding as the main factorial: standardisation plus PCA without
#: whitening (see Section 5.4 of the paper).
EMBED = EmbeddingConfig(n_components=40, whiten=False)

#: Tone maps used as the design factor.
TONE_MAPS = ("identity", "gamma_0.45", "hist_equalisation",
             "per_image_gamma", "per_image_affine_gamma")

MAIN_DESCRIPTORS = ("msocd", "raw", "rank", "hist64", "lbp")
FAST_DESCRIPTORS = ("msocd", "raw", "rank", "hist64")


# --------------------------------------------------------------------------- #
# one replication
# --------------------------------------------------------------------------- #


def _tv_gap_bop(desc, Z_pair: np.ndarray) -> float:
    """Mean TV distance between the level-1 block-pattern blocks of two outputs."""
    a, b = Z_pair
    per_cell = desc.config.per_cell()
    extra = desc.config.per_scale_extra()
    tvs = []
    offset = 0
    for cells in desc.layout_:
        tvs.append(0.5 * np.abs(a[:, offset:offset + 24]
                                - b[:, offset:offset + 24]).sum(axis=1).mean())
        offset += len(cells) * per_cell + extra
    return float(np.mean(tvs)) if tvs else float("nan")


def run_replication(rep: int, *, tones, descriptors, n_per_class: int,
                    size: int, sigma: float, clusterer: str,
                    seed: int) -> list[dict]:
    """One independent draw of the simulation, all tone maps and descriptors."""
    X, y, latent = synthetic_textures(n_per_class=n_per_class, size=size,
                                      sigma=sigma, seed=seed + rep)
    rows: list[dict] = []
    for tone in tones:
        Xd = X if tone == "identity" else apply_distortion(X, tone, seed=seed + rep)
        for name in descriptors:
            extract = make_extractor(name)
            Z = extract(Xd)
            Ze = embed(Z, EMBED, seed=seed + rep)
            labels = cluster(Ze, clusterer, K_TRUE, seed=seed + rep)
            scores = evaluate_clustering(y, labels)
            row = {
                "experiment": "sim_main",
                "replication": rep,
                "tone": tone,
                "sigma": sigma,
                "n_per_class": n_per_class,
                "descriptor": name,
                "clusterer": clusterer,
                "acc": scores["acc"],
                "nmi": scores["nmi"],
                "ari": scores["ari"],
            }
            if name == "msocd":
                # Ideal (real-valued) vs 8-bit description of the same tone map.
                ref = np.clip(latent * 255.0, 0, 255)
                ideal_desc = MSOCD()
                Z_ideal = ideal_desc.fit_transform(ref)
                row["theory_tv_gap"] = _tv_gap_bop(ideal_desc,
                                                   np.stack([Z_ideal, Z]))
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# experiments
# --------------------------------------------------------------------------- #


def sim_main(reps: int, seed: int, descriptors=MAIN_DESCRIPTORS,
             n_per_class: int = 50, sigma: float = 0.15) -> pd.DataFrame:
    rows: list[dict] = []
    for rep in range(reps):
        rows.extend(run_replication(
            rep, tones=TONE_MAPS, descriptors=descriptors,
            n_per_class=n_per_class, size=32, sigma=sigma,
            clusterer="kmeans", seed=seed))
        if (rep + 1) % 20 == 0:
            print(f"  sim_main {rep + 1}/{reps}", flush=True)
    return pd.DataFrame(rows)


def sim_noise(reps: int, seed: int, descriptors=FAST_DESCRIPTORS,
              sigmas=(0.05, 0.15, 0.30, 0.45)) -> pd.DataFrame:
    rows: list[dict] = []
    for sigma in sigmas:
        for rep in range(reps):
            rows.extend(run_replication(
                rep, tones=("identity", "per_image_gamma"),
                descriptors=descriptors, n_per_class=50, size=32, sigma=sigma,
                clusterer="kmeans", seed=seed + int(sigma * 1000)))
        print(f"  sim_noise sigma={sigma} done", flush=True)
    frame = pd.DataFrame(rows)
    frame["experiment"] = "sim_noise"
    return frame


def sim_size(reps: int, seed: int, descriptors=FAST_DESCRIPTORS,
             sizes=(10, 20, 40, 80)) -> pd.DataFrame:
    rows: list[dict] = []
    for n_pc in sizes:
        for rep in range(reps):
            rows.extend(run_replication(
                rep, tones=("identity", "per_image_gamma"),
                descriptors=descriptors, n_per_class=n_pc, size=32, sigma=0.15,
                clusterer="kmeans", seed=seed + n_pc))
        print(f"  sim_size n_per_class={n_pc} done", flush=True)
    frame = pd.DataFrame(rows)
    frame["experiment"] = "sim_size"
    return frame


def sim_scales(reps: int, seed: int,
               descriptors=("msocd_k1", "msocd_k2", "msocd_k4", "raw", "rank"),
               n_per_class: int = 50) -> pd.DataFrame:
    descriptors = tuple(descriptors) + ("msocd",)
    rows: list[dict] = []
    for rep in range(reps):
        rows.extend(run_replication(
            rep, tones=("identity", "per_image_gamma"), descriptors=descriptors,
            n_per_class=n_per_class, size=32, sigma=0.15, clusterer="kmeans",
            seed=seed))
        if (rep + 1) % 20 == 0:
            print(f"  sim_scales {rep + 1}/{reps}", flush=True)
    frame = pd.DataFrame(rows)
    frame["experiment"] = "sim_scales"
    return frame


def sim_free(reps: int, seed: int,
             clusterers=("kmeans", "gmm", "ward", "spectral"),
             descriptors=("msocd", "raw", "rank", "lbp"),
             n_per_class: int = 50) -> pd.DataFrame:
    """Free clustering: any back-end, and k chosen from the data by silhouette."""
    rows: list[dict] = []
    for rep in range(reps):
        X, y, _ = synthetic_textures(n_per_class=n_per_class, size=32,
                                     sigma=0.15, seed=seed + rep)
        for tone in ("identity", "per_image_gamma"):
            Xd = X if tone == "identity" else apply_distortion(X, tone,
                                                               seed=seed + rep)
            for name in descriptors:
                Ze = embed(make_extractor(name)(Xd), EMBED, seed=seed + rep)
                # Data-driven number of clusters, searched on a subsample.
                sub = np.random.default_rng(seed + rep).choice(
                    len(Ze), min(400, len(Ze)), replace=False)
                choice = select_k(Ze[sub], method="kmeans",
                                  k_grid=tuple(range(2, 13)), seed=seed + rep)
                for method in clusterers:
                    labels = cluster(Ze, method, K_TRUE, seed=seed + rep)
                    scores = evaluate_clustering(y, labels)
                    rows.append({
                        "experiment": "sim_free", "replication": rep, "tone": tone,
                        "sigma": 0.15, "n_per_class": n_per_class,
                        "descriptor": name, "clusterer": method,
                        "acc": scores["acc"], "nmi": scores["nmi"],
                        "ari": scores["ari"], "k_selected": choice.k,
                        "k_true": K_TRUE,
                    })
        if (rep + 1) % 10 == 0:
            print(f"  sim_free {rep + 1}/{reps}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# summarising
# --------------------------------------------------------------------------- #


def summarise_simulation(df: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    """Mean, sd and a percentile bootstrap interval of every index."""
    out: list[dict] = []
    for key, block in df.groupby(group, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group, key))
        for metric in ("acc", "nmi", "ari"):
            if metric not in block:
                continue
            vals = block[metric].to_numpy(dtype=float)
            lo, hi = bootstrap_interval(vals, seed=0)
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_sd"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            row[f"{metric}_lo"] = lo
            row[f"{metric}_hi"] = hi
            row[f"{metric}_n"] = int(vals.size)
        out.append(row)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--reps-small", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--quick", action="store_true",
                    help="tiny run for smoke testing the pipeline")
    ap.add_argument("--only", default=None,
                    choices=["main", "noise", "size", "scales", "free"])
    args = ap.parse_args(argv)

    if args.quick:
        args.reps, args.reps_small = 4, 3

    ensure_dirs()
    frames: list[pd.DataFrame] = []
    plan = [args.only] if args.only else ["main", "noise", "size", "scales", "free"]

    if "main" in plan:
        print(f"=== sim_main ({args.reps} replications) ===")
        frames.append(sim_main(args.reps, args.seed))
    if "noise" in plan:
        print(f"=== sim_noise ({args.reps_small} replications) ===")
        frames.append(sim_noise(args.reps_small, args.seed))
    if "size" in plan:
        print(f"=== sim_size ({args.reps_small} replications) ===")
        frames.append(sim_size(args.reps_small, args.seed))
    if "scales" in plan:
        print(f"=== sim_scales ({args.reps_small} replications) ===")
        frames.append(sim_scales(args.reps_small, args.seed))
    if "free" in plan:
        print(f"=== sim_free ({max(args.reps_small // 2, 3)} replications) ===")
        frames.append(sim_free(max(args.reps_small // 2, 3), args.seed))

    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(TABLES_DIR / "simulation_raw.csv", index=False)
    print(f"wrote {TABLES_DIR / 'simulation_raw.csv'} ({len(raw)} rows)")

    group = ["experiment", "tone", "sigma", "n_per_class", "descriptor", "clusterer"]
    summary = summarise_simulation(raw, group)
    summary.to_csv(TABLES_DIR / "simulation_summary.csv", index=False)
    print(f"wrote {TABLES_DIR / 'simulation_summary.csv'} ({len(summary)} rows)")

    if "theory_tv_gap" in raw:
        gap = (raw.dropna(subset=["theory_tv_gap"])
                  .groupby(["tone"])["theory_tv_gap"]
                  .agg(["mean", "max", "count"]))
        gap.to_csv(TABLES_DIR / "simulation_theory_gap.csv")
        print("\n8-bit vs real-valued bop total variation by tone map:")
        print(gap.to_string())

    print("\n=== mean ACC by tone map and descriptor (sim_main) ===")
    head = summary[summary["experiment"] == "sim_main"]
    print(head.pivot_table(index="descriptor", columns="tone",
                           values="acc_mean").to_string())

    save_json({"args": vars(args), "environment": environment_info(),
               "rows": int(len(raw))}, TABLES_DIR / "simulation.meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
