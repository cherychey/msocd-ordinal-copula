#!/usr/bin/env python
"""Build every figure used in the paper from the CSV tables in ``results/tables``.

Run after the experiment drivers::

    python scripts/make_figures.py

Figures are written to ``results/figures`` and copied to ``paper/figures`` so that
``main.tex`` can include them with a relative path.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TABLES = REPO / "results" / "tables"
FIGURES = REPO / "results" / "figures"
PAPER_FIGURES = REPO / "paper" / "figures"

from msocd.distortions import DISTORTION_LABELS  # noqa: E402
from msocd.registry import ABLATION_ORDER, DESCRIPTOR_LABELS, MAIN_ORDER  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.autolayout": False,
})

#: Colour-blind safe palette (Okabe-Ito).
OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
         "#0072B2", "#D55E00", "#CC79A7"]

ORDER_MAIN = [d for d in MAIN_ORDER]
ORDER_ABLATION = [d for d in ABLATION_ORDER]
CONDITION_ORDER = [
    "identity", "gamma_0.45", "gamma_2.20", "log1p", "affine",
    "hist_equalisation", "per_image_gamma", "per_image_affine_gamma",
    "inversion", "brightness_clip", "gaussian_noise_0.05",
]

#: Positive controls (strictly increasing) vs negative controls.
MONOTONE = {"identity", "gamma_0.45", "gamma_2.20", "log1p", "affine",
            "hist_equalisation", "per_image_gamma", "per_image_affine_gamma"}


def label(name: str) -> str:
    return DESCRIPTOR_LABELS.get(name, name)


def cond_label(name: str) -> str:
    return DISTORTION_LABELS.get(name, name)


def save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out, PAPER_FIGURES / name)
    print(f"  wrote {out.name}")
    return out


def read(stem: str) -> pd.DataFrame | None:
    path = TABLES / f"{stem}.csv"
    if not path.exists():
        print(f"  [skip] {path.name} not found")
        return None
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# 1. invariance battery
# --------------------------------------------------------------------------- #


def fig_invariance() -> None:
    df = read("theory_invariance")
    if df is None:
        return
    order = [d for d in ORDER_MAIN if d in set(df["descriptor"])]
    exact = df.groupby("descriptor")["exact_mean_abs"].mean().reindex(order)
    quant = df.groupby("descriptor")["quant_mean_abs"].mean().reindex(order)

    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(x - 0.2, np.maximum(exact.values, 1e-12), width=0.4,
           label="real-valued tone map (exact)", color=OKABE[5])
    ax.bar(x + 0.2, np.maximum(quant.values, 1e-12), width=0.4,
           label="8-bit pipeline", color=OKABE[1])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([label(d) for d in order], rotation=20, ha="right")
    ax.set_ylabel("mean |change| of the descriptor")
    ax.set_title("Theorem 1: change under strictly increasing tone maps")
    for xi, v in zip(x - 0.2, exact.values):
        if v < 1e-9:
            ax.annotate("exact 0", (xi, 1e-11), ha="center", va="bottom",
                        fontsize=6.5, color=OKABE[5])
    ax.legend(loc="upper left")
    save(fig, "fig_invariance.png")


# --------------------------------------------------------------------------- #
# 2. stability chain
# --------------------------------------------------------------------------- #


def fig_flip_bound() -> None:
    df = read("theory_flip_bound")
    if df is None:
        return
    # Two fields, because Corollary 1's assumptions are not equally met.  On
    # i.i.d. uniform noise the density is bounded by 1 and the analytic bound is
    # sharp; on a texture field the marginal is arcsine-like and unbounded, so
    # only the assumption-free part of Theorem 2 applies.  MNIST is omitted: it
    # is integer-valued, nearly every block contains a tie, and every curve
    # saturates at one.
    sources = [s for s in ("iid_uniform", "texture")
               if "source" not in df or s in set(df["source"])]
    kinds = [k for k in ("noise", "quantise") if k in set(df["kind"])]
    if not sources or not kinds:
        print("  [skip] flip-bound table has no usable rows")
        return
    titles = {"iid_uniform": "i.i.d. Uniform(0,1)", "texture": "texture field"}
    fig, axes = plt.subplots(len(sources), len(kinds),
                             figsize=(6.6, 2.6 * len(sources)),
                             sharex=True, sharey=True, squeeze=False)
    for i, source in enumerate(sources):
        for j, kind in enumerate(kinds):
            ax = axes[i][j]
            sub = df[df["kind"] == kind]
            if "source" in df:
                sub = sub[sub["source"] == source]
            sub = sub.sort_values("eps")
            if sub.empty:
                continue
            ax.plot(sub["eps"], sub["density_bound"], "--", color=OKABE[6],
                    label=r"$24M\varepsilon$")
            ax.plot(sub["eps"], sub["union_bound"], ":", color=OKABE[1],
                    label="union bound")
            ax.plot(sub["eps"], sub["p_ambiguous"], "-", color=OKABE[3],
                    label=r"$P[A_\varepsilon]$")
            ax.plot(sub["eps"], sub["change_rate"], "-.", color=OKABE[5],
                    label="pattern change rate")
            ax.plot(sub["eps"], sub["tv"], "-", color=OKABE[0], marker="o", ms=3,
                    label=r"$\|p-\tilde p\|_{TV}$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{titles.get(source, source)}: "
                         + ("uniform noise" if kind == "noise"
                            else "8-bit requantisation"), fontsize=8)
            if i == len(sources) - 1:
                ax.set_xlabel(r"perturbation radius $\varepsilon$")
            if j == 0:
                ax.set_ylabel("probability / distance")
    axes[0][0].legend(loc="lower right", fontsize=6.5)
    fig.suptitle("Theorem 2: the stability chain holds at every radius", y=1.0)
    save(fig, "fig_flip_bound.png")


# --------------------------------------------------------------------------- #
# 3. accuracy by condition
# --------------------------------------------------------------------------- #


def fig_acc_heatmap(dataset: str) -> None:
    df = read(f"grid_{dataset}_main")
    if df is None:
        return
    present = [c for c in CONDITION_ORDER if c in set(df["condition"])]
    order = [d for d in ORDER_MAIN if d in set(df["descriptor"])]
    pivot = (df.groupby(["descriptor", "condition"])["acc"].mean()
               .unstack("condition").reindex(index=order, columns=present))
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis", vmin=0,
                   vmax=float(np.nanmax(pivot.values)))
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([cond_label(c) for c in present], rotation=35, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label(d) for d in order])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if v < 0.55 * np.nanmax(pivot.values) else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="ACC", shrink=0.85)
    ax.set_title(f"{dataset.upper()}: clustering accuracy by descriptor and "
                 "photometric condition")
    save(fig, f"fig_acc_heatmap_{dataset}.png")


# --------------------------------------------------------------------------- #
# 4. invariance gap
# --------------------------------------------------------------------------- #


def fig_invariance_gap(dataset: str) -> None:
    df = read(f"grid_{dataset}_main")
    if df is None:
        return
    order = [d for d in ORDER_MAIN if d in set(df["descriptor"])]
    clean = (df[df["condition"] == "identity"].groupby("descriptor")["acc"].mean()
               .reindex(order))
    mon = (df[df["condition"].isin(MONOTONE - {"identity"})]
           .groupby("descriptor")["acc"].mean().reindex(order))
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(x - 0.2, clean.values, width=0.4, label="clean", color=OKABE[5])
    ax.bar(x + 0.2, mon.values, width=0.4,
           label="mean over strictly increasing tone maps", color=OKABE[1])
    for xi, (c, m) in enumerate(zip(clean.values, mon.values)):
        ax.annotate(f"{m - c:+.2f}", (xi, max(c, m) + 0.012), ha="center",
                    fontsize=6.5,
                    color=OKABE[3] if m - c > -0.01 else OKABE[6])
    ax.set_xticks(x)
    ax.set_xticklabels([label(d) for d in order], rotation=20, ha="right")
    ax.set_ylabel("ACC")
    ax.set_title(f"{dataset.upper()}: the cost of photometric distortion "
                 "(change annotated)")
    ax.legend(loc="upper right")
    save(fig, f"fig_invariance_gap_{dataset}.png")


# --------------------------------------------------------------------------- #
# 5. ablation
# --------------------------------------------------------------------------- #


def fig_ablation(dataset: str) -> None:
    df = read(f"grid_{dataset}_ablation")
    if df is None:
        return
    order = [d for d in ORDER_ABLATION if d in set(df["descriptor"])]
    conditions = [c for c in ("identity", "gamma_0.45", "per_image_gamma")
                  if c in set(df["condition"])]
    pivot = (df.groupby(["descriptor", "condition"])["acc"].mean()
               .unstack("condition").reindex(index=order, columns=conditions))
    x = np.arange(len(order))
    width = 0.8 / max(len(conditions), 1)
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for j, c in enumerate(conditions):
        ax.bar(x + (j - (len(conditions) - 1) / 2) * width, pivot[c].values,
               width=width, label=cond_label(c), color=OKABE[[5, 1, 3][j % 3]])
    ax.set_xticks(x)
    ax.set_xticklabels([label(d) for d in order], rotation=25, ha="right")
    ax.set_ylabel("ACC")
    ax.set_title(f"{dataset.upper()}: ablation of the MSOCD blocks, "
                 "pyramid and number of scales")
    ax.legend(title="condition")
    save(fig, f"fig_ablation_{dataset}.png")


# --------------------------------------------------------------------------- #
# 6. simulation
# --------------------------------------------------------------------------- #


def fig_simulation() -> None:
    df = read("simulation_summary")
    if df is None:
        return
    main = df[df["experiment"] == "sim_main"]
    if main.empty:
        return
    tones = [t for t in ("identity", "gamma_0.45", "hist_equalisation",
                         "per_image_gamma", "per_image_affine_gamma")
             if t in set(main["tone"])]
    descs = [d for d in ("msocd", "raw", "rank", "hist64", "lbp")
             if d in set(main["descriptor"])]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    x = np.arange(len(tones))
    width = 0.8 / max(len(descs), 1)
    for j, d in enumerate(descs):
        sub = main[main["descriptor"] == d].set_index("tone").reindex(tones)
        pos = x + (j - (len(descs) - 1) / 2) * width
        ax.bar(pos, sub["acc_mean"].values, width=width, label=label(d),
               color=OKABE[j % len(OKABE)])
        ax.errorbar(pos, sub["acc_mean"].values,
                    yerr=[sub["acc_mean"] - sub["acc_lo"],
                          sub["acc_hi"] - sub["acc_mean"]],
                    fmt="none", ecolor="0.3", elinewidth=0.7, capsize=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels([cond_label(t) for t in tones], rotation=20, ha="right")
    ax.set_ylabel("ACC (mean, 95% bootstrap interval)")
    ax.set_title("Simulation study: known ground truth, 200 replications")
    ax.legend(ncol=2)
    save(fig, "fig_simulation_main.png")

    # Noise and sample-size sweeps.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, (exp, xcol, xlabel) in zip(axes, [
            ("sim_noise", "sigma", r"noise level $\sigma$"),
            ("sim_size", "n_per_class", "images per class")]):
        sub_all = df[df["experiment"] == exp]
        if sub_all.empty:
            continue
        for j, d in enumerate(sorted(set(sub_all["descriptor"]))):
            for tone, style in (("identity", "-o"), ("per_image_gamma", "--s")):
                s = sub_all[(sub_all["descriptor"] == d) & (sub_all["tone"] == tone)]
                if s.empty:
                    continue
                s = s.sort_values(xcol)
                ax.errorbar(s[xcol], s["acc_mean"],
                            yerr=[s["acc_mean"] - s["acc_lo"],
                                  s["acc_hi"] - s["acc_mean"]],
                            fmt=style, ms=3, lw=1, capsize=1.5,
                            color=OKABE[j % len(OKABE)],
                            label=f"{label(d)} ({'clean' if tone == 'identity' else 'per-image'})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ACC")
    axes[0].legend(fontsize=6, ncol=1)
    fig.suptitle("Robustness to noise and to sample size", y=1.05)
    save(fig, "fig_simulation_sweeps.png")
    # Number of scales.
    scales = df[df["experiment"] == "sim_scales"]
    if not scales.empty:
        fig, ax = plt.subplots(figsize=(5.0, 2.8))
        descs = sorted(set(scales["descriptor"]))
        x = np.arange(len(descs))
        for j, tone in enumerate(("identity", "per_image_gamma")):
            sub = (scales[scales["tone"] == tone].set_index("descriptor")
                   .reindex(descs))
            ax.bar(x + (j - 0.5) * 0.4, sub["acc_mean"].values, width=0.4,
                   label=cond_label(tone), color=OKABE[[5, 1][j]])
            ax.errorbar(x + (j - 0.5) * 0.4, sub["acc_mean"].values,
                        yerr=[sub["acc_mean"] - sub["acc_lo"],
                              sub["acc_hi"] - sub["acc_mean"]],
                        fmt="none", ecolor="0.3", elinewidth=0.7, capsize=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels([label(d) for d in descs], rotation=25, ha="right")
        ax.set_ylabel("ACC")
        ax.set_title("How many dyadic scales?")
        ax.legend()
        save(fig, "fig_simulation_scales.png")

    free = df[df["experiment"] == "sim_free"]
    if not free.empty:
        fig, ax = plt.subplots(figsize=(6.0, 2.9))
        descs = sorted(set(free["descriptor"]))
        methods = sorted(set(free["clusterer"]))
        x = np.arange(len(descs))
        width = 0.8 / max(len(methods), 1)
        for j, m in enumerate(methods):
            sub = (free[(free["clusterer"] == m) & (free["tone"] == "per_image_gamma")]
                   .set_index("descriptor").reindex(descs))
            ax.bar(x + (j - (len(methods) - 1) / 2) * width, sub["acc_mean"].values,
                   width=width, label=m, color=OKABE[j % len(OKABE)])
        ax.set_xticks(x)
        ax.set_xticklabels([label(d) for d in descs], rotation=20, ha="right")
        ax.set_ylabel("ACC")
        ax.set_title("Free clustering: four back-ends, per-image tone map")
        ax.legend(title="back-end", ncol=2)
        save(fig, "fig_simulation_free.png")


# --------------------------------------------------------------------------- #
# 7. reversal / ties
# --------------------------------------------------------------------------- #


def fig_reversal() -> None:
    per_image = read("theory_equivariance_per_image")
    table = read("theory_equivariance")
    if per_image is None or table is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    ax.scatter(per_image["tie_free_fraction"], per_image["tv_unrestricted"],
               s=8, alpha=0.7, color=OKABE[5], label="all blocks")
    ax.scatter(per_image["tie_free_fraction"], per_image["tv_tie_free_only"],
               s=8, alpha=0.7, color=OKABE[3], label="tie-free blocks only")
    rho = float(np.corrcoef(per_image["tie_free_fraction"],
                            per_image["tv_unrestricted"])[0, 1])
    ax.set_xlabel("fraction of tie-free blocks")
    ax.set_ylabel(r"TV distance from exact reversal")
    ax.set_title(f"Remark 2 on MNIST ($\\rho={rho:+.2f}$)")
    ax.legend()

    ax = axes[1]
    sub = table[table["case"] == "tie_free_synthetic"]
    ax.bar(np.arange(len(sub)), np.maximum(sub["bop_reversal_err"].values, 1e-18),
           color=OKABE[3])
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(sub)))
    ax.set_xticklabels([f"stride {int(s)}" for s in sub["scale"]])
    ax.set_ylabel("max |error| of the reversal")
    ax.set_title("Tie-free images: reversal is exact")
    save(fig, "fig_reversal.png")


# --------------------------------------------------------------------------- #
# 8. stability and full scale
# --------------------------------------------------------------------------- #


def fig_stability(dataset: str) -> None:
    df = read(f"stability_{dataset}")
    if df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    for j, cond in enumerate(sorted(set(df["condition"]))):
        sub = df[df["condition"] == cond]
        ax.scatter(sub["stability_mean_ari"], sub["k_correct"],
                   s=30, color=OKABE[j], label=cond, alpha=0.85)
    ax.set_xlabel("subsampling stability (mean ARI)")
    ax.set_ylabel("data-driven $k$ correct (0/1)")
    ax.set_title(f"{dataset.upper()}: stability vs correct model order")
    ax.legend(fontsize=7)
    ax = axes[1]
    order = [d for d in ORDER_MAIN if d in set(df["descriptor"])]
    pivot = df.pivot_table(index="descriptor", columns="condition",
                           values="stability_mean_ari").reindex(order)
    x = np.arange(len(order))
    width = 0.8 / max(pivot.shape[1], 1)
    for j, cond in enumerate(pivot.columns):
        ax.bar(x + (j - (pivot.shape[1] - 1) / 2) * width, pivot[cond].values,
               width=width, label=cond, color=OKABE[j % len(OKABE)])
    ax.set_xticks(x)
    ax.set_xticklabels([label(d) for d in order], rotation=20, ha="right")
    ax.set_ylabel("mean ARI")
    ax.set_title("Cluster stability by descriptor")
    ax.legend(fontsize=7)
    save(fig, f"fig_stability_{dataset}.png")


def fig_replication_ci() -> None:
    """Paired tone-map contrast with its interval, per descriptor and back-end."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    for ax, dataset in zip(axes, ("mnist", "cifar10")):
        df = read(f"replication_{dataset}_summary")
        if df is None:
            continue
        order = [d for d in ORDER_MAIN if d in set(df["descriptor"])]
        clusterers = [c for c in ("kmeans", "ward") if c in set(df["clusterer"])]
        height = 0.8 / max(len(clusterers), 1)
        y = np.arange(len(order))
        for j, cl in enumerate(clusterers):
            sub = df[df["clusterer"] == cl].set_index("descriptor").reindex(order)
            offset = (j - (len(clusterers) - 1) / 2) * height
            ax.barh(y + offset, sub["deg_mean"], height=height,
                    color=OKABE[j % len(OKABE)], label=cl,
                    xerr=[sub["deg_mean"] - sub["deg_lo"],
                          sub["deg_hi"] - sub["deg_mean"]],
                    error_kw={"elinewidth": 0.8, "capsize": 2})
        ax.axvline(0.0, color="0.25", lw=1.0, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([label(d) for d in order], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(r"ACC(clean) $-$ mean ACC(tone maps)")
        pretty = {"mnist": "MNIST", "cifar10": "CIFAR-10"}.get(dataset, dataset.upper())
        ax.set_title(f"{pretty}: paired contrast, 95% CI")
        ax.legend(fontsize=7, title="back-end", title_fontsize=7)
    fig.tight_layout()
    save(fig, "fig_replication_ci.png")


def fig_fullscale(dataset: str) -> None:
    df = read(f"fullscale_{dataset}")
    conf = read(f"fullscale_{dataset}_confirm")
    if df is None:
        return
    frames = [df] + ([conf] if conf is not None else [])
    all_df = pd.concat(frames, ignore_index=True)
    conditions = [c for c in ("identity", "gamma_0.45", "per_image_gamma",
                              "hist_equalisation", "gaussian_noise_0.05")
                  if c in set(all_df["condition"])]
    order = [d for d in ORDER_MAIN if d in set(all_df["descriptor"])]
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    x = np.arange(len(conditions))
    width = 0.8 / max(len(order), 1)
    for j, d in enumerate(order):
        sub = (all_df[all_df["descriptor"] == d]
               .groupby("condition")["acc"].mean().reindex(conditions))
        ax.bar(x + (j - (len(order) - 1) / 2) * width, sub.values,
               width=width, label=label(d), color=OKABE[j % len(OKABE)])
    n = int(all_df["n"].max())
    ax.set_xticks(x)
    ax.set_xticklabels([cond_label(c) for c in conditions], rotation=20, ha="right")
    ax.set_ylabel("ACC")
    ax.set_title(f"{dataset.upper()} at full scale (n = {n:,})")
    ax.legend(ncol=2)
    save(fig, f"fig_fullscale_{dataset}.png")


def fig_examples() -> None:
    """A visual of the perturbation battery on a few MNIST digits."""
    try:
        from msocd.datasets import load_mnist
        from msocd.distortions import apply_distortion

        ds = load_mnist()
    except FileNotFoundError:
        print("  [skip] MNIST not available for the example figure")
        return
    idx = np.array([0, 1, 2, 3, 5, 8, 13, 21])
    X = ds.X[idx]
    conditions = ["identity", "gamma_0.45", "gamma_2.20", "log1p",
                  "hist_equalisation", "per_image_gamma", "inversion",
                  "gaussian_noise_0.05"]
    fig, axes = plt.subplots(len(conditions), len(idx),
                             figsize=(len(idx) * 0.62, len(conditions) * 0.66))
    for i, cond in enumerate(conditions):
        Xd = apply_distortion(X, cond, seed=0)
        for j in range(len(idx)):
            ax = axes[i, j]
            ax.imshow(Xd[j], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(cond_label(cond), fontsize=6.5, rotation=0,
                              ha="right", va="center")
    fig.suptitle("The photometric perturbation battery", y=0.995)
    save(fig, "fig_examples.png")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    want = set(args.only) if args.only else None

    def run(name: str, fn, *a) -> None:
        if want is None or name in want:
            print(f"[{name}]")
            fn(*a)

    run("invariance", fig_invariance)
    run("flip_bound", fig_flip_bound)
    run("examples", fig_examples)
    run("reversal", fig_reversal)
    run("simulation", fig_simulation)
    for ds in ("digits", "mnist", "cifar10"):
        run(f"acc_heatmap_{ds}", fig_acc_heatmap, ds)
        run(f"invariance_gap_{ds}", fig_invariance_gap, ds)
        run(f"ablation_{ds}", fig_ablation, ds)
        run(f"stability_{ds}", fig_stability, ds)
    for ds in ("mnist", "cifar10"):
        run(f"fullscale_{ds}", fig_fullscale, ds)
    run("replication_ci", fig_replication_ci)
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
