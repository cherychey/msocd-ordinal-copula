#!/usr/bin/env python
"""Turn the result tables into LaTeX macros.

Every number quoted in ``paper/main.tex`` is a macro defined here, so the
manuscript cannot drift away from the artefacts that produced it.  Re-run this
after any experiment::

    python scripts/make_macros.py

Output: ``paper/numbers.tex`` (input by ``main.tex``), plus a plain-text
listing on stdout for a quick sanity check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TABLES = REPO / "results" / "tables"
PAPER = REPO / "paper"
sys.path.insert(0, str(REPO / "src"))

from msocd.registry import DESCRIPTOR_LABELS  # noqa: E402

MACROS: dict[str, str] = {}
NOTES: list[str] = []


def read(stem: str) -> pd.DataFrame | None:
    path = TABLES / f"{stem}.csv"
    if not path.exists():
        NOTES.append(f"missing table: {path.name}")
        return None
    return pd.read_csv(path)


def num(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "--"
    return f"{value:.{digits}f}"


# --------------------------------------------------------------------------- #
# Macro names must be letters only.
#
# A TeX control sequence is a backslash followed by *letters*; a digit ends it.
# So ``\ablK1MnistClean`` is not one macro but the macro ``\ablK`` followed by
# the characters ``1MnistClean``, and a file full of such names produces
# "Missing \begin{document}" followed by a hundred errors.  Every generated name
# is therefore transliterated here, and asserted to be letters-only, before it is
# written.  Getting this wrong once cost a full round trip with the journal
# template, so the assertion is deliberately fatal.
# --------------------------------------------------------------------------- #

_DIGIT_WORDS = {
    "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
    "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
}

#: Fragments whose digits are part of an identifier rather than a number to
#: spell out; transliterating them character by character would give names like
#: ``accHistSixFourMnistClean``.  Longest fragment first.
_FRAGMENTS = (
    ("Hist64", "Hist"),        # the 64-bin intensity histogram baseline
    ("gamma045", "gammaLow"),  # the gamma = 0.45 condition
    ("gamma220", "gammaHigh"),  # the gamma = 2.20 condition
    ("noise005", "noiseLow"),  # the sigma = 0.05 condition
    ("noise015", "noiseHigh"),  # the sigma = 0.15 condition
)


def latex_name(name: str) -> str:
    """Transliterate a macro name into one TeX can actually parse."""
    # Underscores and other non-alphanumerics end a control sequence just as
    # digits do, so they are dropped rather than transliterated: the ablation
    # variants are named msocd_global, msocd_pyr12 and so on.
    name = "".join(ch for ch in name if ch.isalnum())
    for fragment, replacement in _FRAGMENTS:
        name = name.replace(fragment, replacement)
    return "".join(_DIGIT_WORDS[ch] if ch.isdigit() else ch for ch in name)


def define(name: str, value: str) -> None:
    safe = latex_name(name)
    if not safe.isalpha():
        raise ValueError(
            f"macro name {name!r} transliterates to {safe!r}, which is not "
            "letters-only; TeX would read the tail as ordinary text"
        )
    MACROS[safe] = value


def pval(p: float) -> str:
    """A p-value for a table cell.

    ``p = 0.00`` is not a p-value, it is a rounding artefact: the smallest
    attainable value of a 20-replication signed-rank test is 2/2^20.  Anything
    below the conventional 0.01 is reported as an inequality instead.
    """
    if p is None or not np.isfinite(p):
        return "--"
    if p < 0.01:
        # \ensuremath keeps the relation in math mode whatever context the
        # macro lands in; a bare "<" sets an inverted punctuation mark in the
        # text fonts of this class.
        return "\\ensuremath{<}0.01"
    return f"{p:.2f}"


def pSentence(p: float) -> str:
    """A p-value for running prose: one token, so no spacing can leak.

    Emitted as a whole math expression rather than as a bare relation, because a
    macro that expands to ``\\ensuremath{<}0.01`` placed after ``p =`` in the
    text sets as ``p =< 0.01`` and, in some fonts, as inverted punctuation.
    """
    if p is None or not np.isfinite(p):
        return "undefined"
    if p < 0.01:
        return "$p<0.01$"
    return f"$p={p:.2f}$"


def define_num(name: str, value: float, digits: int = 3) -> None:
    define(name, num(value, digits))


def main() -> int:
    # ------------------------------------------------------------------ #
    # protocol constants
    # ------------------------------------------------------------------ #
    # MSOCD plus the seven competing descriptors of Table 3.
    define("nDescriptors", "8")
    define("nConditions", "11")
    define("nClusterers", "4")
    define("nMain", "4000")
    define("unitTests", "120")

    # Raw dimensionality of MSOCD at its default settings.
    try:
        import numpy as np  # noqa: F811

        from msocd.descriptors import MSOCD  # noqa: E402

        define_num("nFeaturesMnist",
                   float(MSOCD().fit(np.zeros((1, 28, 28), dtype=np.uint8)).n_features_), 0)
        define_num("nFeaturesCifar",
                   float(MSOCD().fit(np.zeros((1, 32, 32, 3),
                                              dtype=np.uint8)).n_features_), 0)
    except Exception as exc:  # pragma: no cover
        NOTES.append(f"could not compute nFeatures: {exc}")

    # ------------------------------------------------------------------ #
    # misc constants used in prose
    # ------------------------------------------------------------------ #
    define("nBopBins", "24")   # 4! permutations of a 2x2 block

    # ------------------------------------------------------------------ #
    # theory
    # ------------------------------------------------------------------ #
    inv = read("theory_invariance")
    if inv is not None:
        piv = inv.pivot_table(index="descriptor", columns="map",
                              values="exact_mean_abs")
        # "to machine precision" rather than a string of zeros: the measured
        # value is exactly zero, and printing twelve digits of it looks like a
        # numerical accident.
        define_num("invMSOCDExact", float(np.nanmax(piv.loc["msocd"].values)), 6)
        define_num("invMSOCDRGBExact",
                   float(np.nanmax(piv.loc["msocd_rgb"].values)), 6)
        if "rank" in piv.index:
            define_num("invRankExact", float(np.nanmax(piv.loc["rank"].values)), 6)
        # The mean absolute change over the maps is the quantity Table 1 reports;
        # the worst single map is reported separately in the text.  Ordering by
        # the maximum alone put three different descriptors on "0.0" and hid the
        # fact that they differ by an order of magnitude.
        for name in ("raw", "hist64", "lbp", "hog"):
            if name not in piv.index:
                continue
            row = piv.loc[name]
            worst = int(np.nanargmax(row.values))
            define_num(f"inv{name.capitalize()}Exact",
                       float(np.nanmean(row.values)), 4)
            define_num(f"inv{name.capitalize()}ExactWorst",
                       float(row.values[worst]), 3)
            define(f"inv{name.capitalize()}ExactWorstMap",
                   str(row.index[worst]).replace("_", "\\_"))
        q = inv.groupby("descriptor")["quant_mean_abs"].mean()
        for name in ("msocd", "raw", "rank", "hist64", "lbp", "hog", "msocd_rgb"):
            if name in q.index:
                define_num(f"quant{name.capitalize().replace('_','')}", float(q[name]), 5)

    fb = read("theory_flip_bound")
    if fb is not None:
        # The hard-coded "holds" was a claim, not a measurement: the
        # bounded-density link of Corollary 1 fails on two of the three fields.
        # It is now derived, and the shares are reported separately.
        sources = set(fb["source"]) if "source" in fb else {"all"}
        share = (fb["p_ambiguous"] <= fb["density_bound"]).mean()
        define("flipChainHolds",
               "holds at every radius" if share >= 0.999 else
               "holds at every radius on the assumption-free links only")
        for src, key in (("iid_uniform", "Iid"), ("texture", "Texture"),
                         ("mnist", "Mnist")):
            sub = fb[fb["source"] == src]
            if len(sub):
                share = float((sub["p_ambiguous"]
                               <= sub["density_bound"]).mean() * 100.0)
                # The percent sign must be escaped: an unescaped % would comment
                # out the rest of the generated line and the number would vanish.
                define(f"flipBoundShare{key}",
                       f"{share:.0f}\\%")
                define_num(f"flipTVMin{key}",
                           float(sub.sort_values("eps")["tv"].iloc[0]), 5)
        # Quote the i.i.d. uniform field: it satisfies Corollary 1's assumptions
        # exactly (M = 1), so the analytic bound is meaningful rather than
        # vacuous.  The texture field violates them, and MNIST is integer-valued.
        primary = ("iid_uniform" if "iid_uniform" in sources
                   else ("texture" if "texture" in sources else None))
        informative = fb[fb["source"] == primary] if primary else fb
        define_num("flipMaxTV", float(informative["tv"].max()), 3)
        define_num("flipEpsMin", float(informative["eps"].min()), 6)
        define_num("flipEpsMax", float(informative["eps"].max()), 4)
        define_num("flipBoundTightness",
                   float((informative["tv"]
                          / informative["density_bound"].clip(lower=1e-12)).mean()), 3)
        define_num("flipPAvg", float(informative["p_ambiguous"].mean()), 3)
        define_num("flipNChains", float(len(fb)), 0)
        if "texture" in sources:
            define_num("flipTexTV", float(fb[fb["source"] == "texture"]["tv"].max()), 3)
        if "mnist" in sources:
            mnist_rows = fb[fb["source"] == "mnist"]
            if len(mnist_rows):
                define_num("flipMNISTAmbiguous",
                           float(mnist_rows["p_ambiguous"].min()), 3)

    per_image = read("theory_equivariance_per_image")
    if per_image is not None:
        rho = float(np.corrcoef(per_image["tie_free_fraction"],
                                per_image["tv_unrestricted"])[0, 1])
        define_num("reversalCorr", rho, 3)
        define_num("reversalResidual", float(per_image["tv_tie_free_only"].max()), 12)
        define_num("tieFreeMean", float(per_image["tie_free_fraction"].mean()), 3)

    # ------------------------------------------------------------------ #
    # grids
    # ------------------------------------------------------------------ #
    def grid_stats(dataset: str, table: str = "main"):
        df = read(f"grid_{dataset}_{table}")
        if df is None:
            return None
        return df

    def acc_of(df: pd.DataFrame, descriptor: str, condition: str | None = None,
               clusterer: str | None = None) -> float:
        sub = df[df["descriptor"] == descriptor]
        if condition is not None:
            sub = sub[sub["condition"] == condition]
        if clusterer is not None:
            sub = sub[sub["clusterer"] == clusterer]
        return float(sub["acc"].mean()) if len(sub) else float("nan")

    MONOTONE = ["gamma_0.45", "gamma_2.20", "log1p", "affine",
                "hist_equalisation", "per_image_gamma", "per_image_affine_gamma"]

    for ds in ("digits", "mnist", "cifar10"):
        df = grid_stats(ds)
        if df is None:
            continue
        tag = ds.capitalize() if ds != "cifar10" else "Cifar"
        define_num(f"n{tag}", float(df["n"].iloc[0]), 0)
        define_num(f"accMSOCD{tag}Clean", acc_of(df, "msocd", "identity"), 3)
        define_num(f"accMSOCD{tag}Monotone",
                   float(df[(df["descriptor"] == "msocd")
                            & (df["condition"].isin(MONOTONE))]["acc"].mean()), 3)
        define_num(f"degMSOCD{tag}",
                   acc_of(df, "msocd", "identity")
                   - float(df[(df["descriptor"] == "msocd")
                              & (df["condition"].isin(MONOTONE))]["acc"].mean()), 3)
        define_num(f"accMSOCD{tag}Inv", acc_of(df, "msocd", "inversion"), 3)
        # Signed change under inversion.  Reported because it came out positive:
        # the descriptor scores *higher* under a strictly decreasing map, so
        # inversion is not a negative control for it.
        define_num(f"accMSOCD{tag}InvGain",
                   acc_of(df, "msocd", "inversion")
                   - acc_of(df, "msocd", "identity"), 3)
        define_num(f"accMSOCD{tag}Noise",
                   acc_of(df, "msocd", "gaussian_noise_0.05"), 3)
        define_num(f"accMSOCD{tag}Clip",
                   acc_of(df, "msocd", "brightness_clip"), 3)
        # Baseline extremes at the clean condition.  "best competitor" means the
        # best descriptor that is *not* MSOCD: on CIFAR-10 MSOCD now leads, and
        # naming it as its own strongest competitor would be circular.
        clean_all = (df[df["condition"] == "identity"].groupby("descriptor")["acc"]
                     .mean().sort_values(ascending=False))
        clean = clean_all.drop(index=[d for d in ("msocd",) if d in clean_all.index])
        if len(clean):
            best = clean.index[0]
            define(f"best{tag}Clean", DESCRIPTOR_LABELS.get(best, best))
            define_num(f"best{tag}CleanAcc", float(clean.iloc[0]), 3)
            if len(clean) > 1:
                second = clean.index[1]
                define(f"second{tag}Clean", DESCRIPTOR_LABELS.get(second, second))
                define_num(f"second{tag}CleanAcc", float(clean.iloc[1]), 3)
            # Degradation of the strongest clean competitor under tone maps.
            sub = df[(df["descriptor"] == best) & (df["condition"].isin(MONOTONE))]
            define_num(f"deg{tag}Best", float(clean.iloc[0] - sub["acc"].mean()), 3)
        # Where MSOCD itself ranks among all descriptors on clean data.
        if "msocd" in clean_all.index:
            rank = int(np.flatnonzero(clean_all.index == "msocd")[0]) + 1
            define_num(f"rankMSOCD{tag}Clean", float(rank), 0)
            # The ordinal word as well as the digit: "\rankMSOCDMnistClean{}th"
            # printed "3th", which a reviewer caught in the PDF.
            words = {1: "first", 2: "second", 3: "third", 4: "fourth",
                     5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth"}
            define(f"rankMSOCD{tag}CleanOrd", words.get(rank, f"{rank}th"))
        for name in ("hog", "raw", "rank", "lbp", "hist64", "randproj", "gabor"):
            if name in set(df["descriptor"]):
                define_num(f"acc{name.capitalize()}{tag}Clean",
                           acc_of(df, name, "identity"), 3)
                define_num(f"deg{name.capitalize()}{tag}",
                           acc_of(df, name, "identity")
                           - float(df[(df["descriptor"] == name)
                                      & (df["condition"].isin(MONOTONE))]["acc"].mean()),
                           3)
                define_num(f"acc{name.capitalize()}{tag}Monotone",
                           float(df[(df["descriptor"] == name)
                                    & (df["condition"].isin(MONOTONE))]["acc"].mean()), 3)
        # Variation of MSOCD across the monotone conditions.  The four back-ends
        # must be averaged first: pooling them would report the spread between
        # clusterers (which is large) as if it were the spread between tone maps.
        per_cond = (df[(df["descriptor"] == "msocd")
                       & (df["condition"].isin(MONOTONE + ["identity"]))]
                    .groupby("condition")["acc"].mean())
        define_num(f"accMSOCD{tag}Spread",
                   float(per_cond.max() - per_cond.min()), 3)
        # Per-clusterer extremes.
        by_clu = df[df["condition"] == "identity"].groupby("clusterer")["acc"].mean()
        define(f"bestClusterer{tag}", str(by_clu.idxmax()))
        define_num(f"accMSOCD{tag}BestClusterer",
                   acc_of(df, "msocd", "identity", str(by_clu.idxmax())), 3)

        # runtime, for the claim about the descriptor's cost
        for grid_stem, grid_tag in (("grid_mnist_main", "Mnist"),
                                    ("grid_cifar10_main", "Cifar")):
            g = read(grid_stem)
            if g is None:
                continue
            t = g.groupby("descriptor")["time_features_s"].mean()
            if "msocd" in t.index and "hog" in t.index and t["msocd"] > 0:
                define_num(f"timingMsocd{grid_tag}", float(t["msocd"]), 2)
                define_num(f"timingHog{grid_tag}", float(t["hog"]), 2)
                define_num(f"timingRatioMsocdHog{grid_tag}",
                           float(t["hog"] / t["msocd"]), 1)

        # rank of MSOCD among descriptors, per condition
        ranks = []
        for cond, block in df.groupby("condition"):
            means = block.groupby("descriptor")["acc"].mean().sort_values(ascending=False)
            if "msocd" in means.index:
                ranks.append(int(np.flatnonzero(means.index == "msocd")[0]) + 1)
        if ranks:
            define_num(f"rankMSOCD{tag}Monotone", float(np.mean(
                [r for c, r in zip(sorted(df["condition"].unique()), ranks)])), 1)

    # ------------------------------------------------------------------ #
    # ablation
    # ------------------------------------------------------------------ #
    for ds in ("digits", "mnist", "cifar10"):
        df = read(f"grid_{ds}_ablation")
        if df is None:
            continue
        tag = ds.capitalize() if ds != "cifar10" else "Cifar"
        for name in ("msocd", "msocd_global", "msocd_pyr12", "msocd_bop",
                     "msocd_exc", "msocd_rac", "msocd_noent",
                     "msocd_k1", "msocd_k2", "msocd_k4"):
            if name not in set(df["descriptor"]):
                continue
            key = name.replace("msocd", "").strip("_").replace("_", "") or "full"
            define_num(f"abl{key.capitalize()}{tag}Clean",
                       acc_of(df, name, "identity"), 3)
            define_num(f"abl{key.capitalize()}{tag}Monotone",
                       float(df[(df["descriptor"] == name)
                                & (df["condition"] != "identity")]["acc"].mean()), 3)
        # Gain attributable to the spatial pyramid.
        full = acc_of(df, "msocd", "identity")
        pooled = acc_of(df, "msocd_global", "identity")
        if np.isfinite(full) and np.isfinite(pooled):
            define_num(f"pyrGain{tag}", full - pooled, 3)

    # ------------------------------------------------------------------ #
    # simulation
    # ------------------------------------------------------------------ #
    sim = read("simulation_summary")
    if sim is not None:
        main_sim = sim[sim["experiment"] == "sim_main"]
        for tone in ("identity", "gamma_0.45", "hist_equalisation",
                     "per_image_gamma", "per_image_affine_gamma"):
            sub = main_sim[main_sim["tone"] == tone]
            if sub.empty:
                continue
            key = tone.replace(".", "").replace("_", "")
            for name in ("msocd", "raw", "rank", "hist64", "lbp"):
                row = sub[sub["descriptor"] == name]
                if len(row):
                    define_num(f"sim{key}{name.capitalize()}Acc",
                               float(row["acc_mean"].iloc[0]), 3)
                    define_num(f"sim{key}{name.capitalize()}Sd",
                               float(row["acc_sd"].iloc[0]), 3)
                    # The bootstrap interval, for the table cell.  Printed rather
                    # than merely promised in the caption: the overlap between
                    # the clean and per-image columns is the evidence that
                    # Section 6.2 rests on, and it has to be visible.
                    lo = row["acc_lo"].iloc[0]
                    hi = row["acc_hi"].iloc[0]
                    if np.isfinite(lo) and np.isfinite(hi):
                        define(f"sim{key}{name.capitalize()}Ci",
                               f"[{lo:.3f}, {hi:.3f}]")
            define_num(f"sim{key}N", float(sub["acc_n"].iloc[0]), 0)

        # Scale sweep: how many dyadic scales to keep, on the clean condition.
        scales = sim[sim["experiment"] == "sim_scales"]
        scale_keys = {"msocd_k1": "1", "msocd_k2": "2", "msocd": "3", "msocd_k4": "4"}
        for name, key in scale_keys.items():
            row = scales[(scales["descriptor"] == name) & (scales["tone"] == "identity")]
            if len(row):
                define_num(f"simScale{key}Acc", float(row["acc_mean"].iloc[0]), 3)
                define_num(f"simScale{key}Sd", float(row["acc_sd"].iloc[0]), 3)

        free = sim[sim["experiment"] == "sim_free"]
        for name in ("msocd", "lbp", "rank", "raw"):
            row = free[(free["descriptor"] == name) & (free["tone"] == "per_image_gamma")]
            if len(row):
                define_num(f"simFree{name.capitalize()}Acc",
                           float(row["acc_mean"].iloc[0]), 3)

    # ------------------------------------------------------------------ #
    # controlled invariance simulation: MSOCD vs its fixed-quantization
    # sibling (same architecture, non-invariant)
    # ------------------------------------------------------------------ #
    ctrl = read("invariance_control_summary")
    if ctrl is not None:
        define_num("ctrlN", float(ctrl["n_reps"].iloc[0]), 0)
        ctrl_names = {
            "msocd": "Msocd", "msocd_q8": "QEight", "msocd_q16": "QSixteen",
            "raw": "Raw", "rank": "Rank", "hist64": "Hist", "lbp": "Lbp",
        }
        ctrl_tones = {
            "identity": "Clean", "gamma_0.45": "Gamma",
            "per_image_gamma": "PerImageGamma",
        }
        for name, key in ctrl_names.items():
            clean = ctrl[(ctrl["descriptor"] == name) & (ctrl["tone"] == "identity")]
            per = ctrl[(ctrl["descriptor"] == name) &
                       (ctrl["tone"] == "per_image_gamma")]
            for tone, tkey in ctrl_tones.items():
                row = ctrl[(ctrl["descriptor"] == name) & (ctrl["tone"] == tone)]
                if len(row):
                    define_num(f"ctrl{key}{tkey}", float(row["acc_mean"].iloc[0]), 3)
            if len(clean) and len(per):
                define_num(f"ctrl{key}Deg",
                           float(clean["acc_mean"].iloc[0] - per["acc_mean"].iloc[0]), 3)

    # ------------------------------------------------------------------ #
    # learned autoencoder baseline: MNIST and CIFAR-10, four conditions
    # ------------------------------------------------------------------ #
    for ds, tag in (("mnist", "Mnist"), ("cifar10", "Cifar")):
        learn = read(f"learned_baseline_{ds}")
        if learn is None:
            continue
        means = (learn.groupby(["descriptor", "condition"], as_index=False)["acc"]
                 .mean())
        for _, r in means.iterrows():
            desc = {"msocd": "Msocd", "hog": "Hog", "mlp_ae": "Ae"}.get(
                str(r["descriptor"]), str(r["descriptor"]).capitalize())
            cond = {"identity": "Clean", "gamma_0.45": "Gamma",
                    "per_image_gamma": "PerImageGamma",
                    "per_image_logistic": "Logistic"}.get(str(r["condition"]),
                                                          str(r["condition"]).capitalize())
            define_num(f"learn{desc}{tag}{cond}", float(r["acc"]), 3)

    # ------------------------------------------------------------------ #
    # stability
    # ------------------------------------------------------------------ #
    for ds in ("mnist", "cifar10"):
        st = read(f"stability_{ds}")
        if st is None:
            continue
        tag = ds.capitalize() if ds != "cifar10" else "Cifar"
        for cond in ("identity", "per_image_gamma"):
            for name in ("msocd", "raw", "rank", "hist64", "lbp", "hog"):
                row = st[(st["descriptor"] == name) & (st["condition"] == cond)]
                if len(row):
                    key = cond.replace("_", "").replace(".", "")
                    define_num(f"stab{name.capitalize()}{tag}{key}",
                               float(row["stability_mean_ari"].iloc[0]), 3)
        kc = st[st["condition"] == "identity"]
        define_num(f"kCorrect{tag}", float(kc["k_correct"].mean()), 2)
        # The value the silhouette criterion actually picks for MSOCD, quoted in
        # Section 6.6 as an example of how badly the criterion fails here.
        row = st[(st["descriptor"] == "msocd") & (st["condition"] == "identity")]
        if len(row):
            define_num(f"kSelMsocd{tag}", float(row["k_selected"].iloc[0]), 0)

    # ------------------------------------------------------------------ #
    # replication study: the only table in the paper that carries an
    # uncertainty interval, so it is what licenses (or forbids) calling a
    # difference between two conditions real.
    # ------------------------------------------------------------------ #
    for ds in ("mnist", "cifar10"):
        rp = read(f"replication_{ds}_summary")
        if rp is None:
            continue
        tag = "Mnist" if ds == "mnist" else "Cifar"
        define_num(f"nReps{tag}", float(rp["n_reps"].iloc[0]), 0)
        define_num(f"nRepSig{tag}", float(rp["deg_significant"].sum()), 0)
        define_num(f"nRepRows{tag}", float(len(rp)), 0)
        for _, r in rp.iterrows():
            key = f"{r['descriptor'].capitalize()}{tag}{r['clusterer'].capitalize()}"
            define_num(f"rep{key}Clean", float(r["acc_clean_mean"]), 3)
            define_num(f"rep{key}CleanLo", float(r["acc_clean_lo"]), 3)
            define_num(f"rep{key}CleanHi", float(r["acc_clean_hi"]), 3)
            define_num(f"rep{key}Deg", float(r["deg_mean"]), 3)
            define_num(f"rep{key}DegLo", float(r["deg_lo"]), 3)
            define_num(f"rep{key}DegHi", float(r["deg_hi"]), 3)
            define(f"rep{key}P", pval(float(r["deg_p_wilcoxon"])))
            define(f"rep{key}PSentence", pSentence(float(r["deg_p_wilcoxon"])))


    # ------------------------------------------------------------------ #
    # Holm thresholds across the family of replication tests, and the set that
    # survives.  Computed, not quoted by hand: an earlier draft did the
    # arithmetic in the text, got it wrong, and under-reported its own result.
    # ------------------------------------------------------------------ #
    fam = []
    for ds in ("mnist", "cifar10"):
        rp = read(f"replication_{ds}_summary")
        if rp is None:
            continue
        for _, r in rp.iterrows():
            fam.append((ds, str(r["descriptor"]), str(r["clusterer"]),
                        float(r["deg_p_wilcoxon"])))
    if fam:
        fam.sort(key=lambda x: x[3])
        n_tests = len(fam)
        define_num("nHolmTests", float(n_tests), 0)
        survivors = [x for i, x in enumerate(fam) if x[3] <= 0.05 / (n_tests - i)]
        define_num("nHolmSurvivors", float(len(survivors)), 0)
        define("holmAllNonInvariant",
               "yes" if all(s[1] in {"raw", "randproj", "hist64", "lbp"}
                            for s in survivors) else "no")
        for i, letter in enumerate("ABCDE"):
            if i < len(fam):
                define_num(f"holm{letter}", 0.05 / (n_tests - i), 5)

    # ------------------------------------------------------------------ #
    # direct paired contrasts of MSOCD against each competitor (clean ACC
    # and degradation), with Holm correction over the complete family.
    # ------------------------------------------------------------------ #
    pair = read("replication_pairwise_summary")
    if pair is not None:
        define_num("pairNTotal", float(len(pair)), 0)
        define_num("pairNSig", float(pair["significant_holm"].sum()), 0)
        define_num("pairNSigClean",
                   float((pair["outcome"].eq("clean") & pair["significant_holm"]).sum()), 0)
        define_num("pairNSigDeg",
                   float((pair["outcome"].eq("deg") & pair["significant_holm"]).sum()), 0)
        for ds, tag in (("mnist", "Mnist"), ("cifar10", "Cifar")):
            for clusterer, ctag in (("kmeans", "Kmeans"), ("ward", "Ward")):
                for outcome, otag in (("clean", "Clean"), ("deg", "Deg")):
                    row = pair[
                        pair["dataset"].eq(ds)
                        & pair["clusterer"].eq(clusterer)
                        & pair["outcome"].eq(outcome)
                        & pair["contrast"].eq("msocd-minus-hog")
                    ]
                    if not len(row):
                        continue
                    r = row.iloc[0]
                    key = f"MsocdHog{tag}{ctag}{otag}"
                    define_num(f"pair{key}", float(r["diff_mean"]), 3)
                    define_num(f"pair{key}Lo", float(r["ci_lo"]), 3)
                    define_num(f"pair{key}Hi", float(r["ci_hi"]), 3)
                    define_num(f"pair{key}PHolm", float(r["p_holm"]), 3)

    # k selected by the silhouette criterion, per descriptor: the stability
    # table's caption promises the column, so the column has to exist.
    for ds in ("mnist", "cifar10"):
        st = read(f"stability_{ds}")
        if st is None:
            continue
        tag = "Mnist" if ds == "mnist" else "Cifar"
        for _, r in st[st["condition"] == "identity"].iterrows():
            name = str(r["descriptor"]).capitalize()
            define_num(f"kSel{name}{tag}", float(r["k_selected"]), 0)

    # ------------------------------------------------------------------ #
    # full-scale confirmation runs (mini-batch vs exact k-means vs GMM), used by
    # the supplementary table that the main text's Table~5 caption refers to.
    # ------------------------------------------------------------------ #
    conf = read("fullscale_mnist_confirm")
    if conf is not None:
        for _, r in conf.iterrows():
            key = f"{str(r['descriptor']).capitalize()}{str(r['clusterer']).capitalize()}"
            define_num(f"conf{key}Acc", float(r["acc"]), 3)

    # ------------------------------------------------------------------ #
    # ablation, replicated: the single-run ablation of Table 4 was not
    # reproducible at the level it suggested, so the table the paper shows is
    # this one, with intervals.
    # ------------------------------------------------------------------ #
    ra = read("replication_ablation_mnist_summary")
    if ra is not None:
        define_num("nAblReps", float(ra["n_reps"].iloc[0]), 0)
        base = ra[ra["descriptor"] == "msocd"]
        base_acc = float(base["acc_clean_mean"].iloc[0]) if len(base) else float("nan")
        define_num("ablRepFullClean", base_acc, 3)
        for _, r in ra.iterrows():
            name = str(r["descriptor"])
            # msocd -> full, msocd_global -> global, ...
            short = "full" if name == "msocd" else name.replace("msocd_", "")
            key = short.capitalize()
            define_num(f"ablRep{key}Clean", float(r["acc_clean_mean"]), 3)
            define_num(f"ablRep{key}Lo", float(r["acc_clean_lo"]), 3)
            define_num(f"ablRep{key}Hi", float(r["acc_clean_hi"]), 3)
            define_num(f"ablRep{key}Delta", float(r["acc_clean_mean"]) - base_acc, 3)
            define_num(f"ablRep{key}Deg", float(r["deg_mean"]), 3)
            define(f"ablRep{key}P", pval(float(r["deg_p_wilcoxon"])))
            define(f"ablRep{key}PSentence", pSentence(float(r["deg_p_wilcoxon"])))


    # ------------------------------------------------------------------ #
    # full scale
    # ------------------------------------------------------------------ #
    for ds in ("mnist", "cifar10"):
        fs = read(f"fullscale_{ds}")
        if fs is None:
            continue
        tag = ds.capitalize() if ds != "cifar10" else "Cifar"
        define_num(f"nFull{tag}", float(fs["n"].iloc[0]), 0)
        for cond in ("identity", "per_image_gamma", "gamma_0.45",
                     "hist_equalisation", "gaussian_noise_0.05"):
            sub = fs[fs["condition"] == cond]
            if sub.empty:
                continue
            key = cond.replace(".", "").replace("_", "")
            for name in ("msocd", "raw", "rank", "lbp", "hist64", "randproj"):
                row = sub[sub["descriptor"] == name]
                if len(row):
                    define_num(f"full{name.capitalize()}{tag}{key}",
                               float(row["acc"].mean()), 3)
        # The mean over the tone maps this run actually contains.  The table
        # caption used to claim an average over "the eight strictly increasing
        # conditions" while the column held a single condition; these macros make
        # the column an honest average over the conditions that were run, and
        # record how many that is.
        tones = [c for c in fs["condition"].unique() if c != "identity"]
        define_num(f"nFullTones{tag}", float(len(tones)), 0)
        define(f"fullToneList{tag}", ", ".join(sorted(tones)).replace("_", "\\_"))
        # Degradation at full scale, per descriptor.  This is the quantity the
        # paper used to assert was "unchanged" from the subsample; it is not, and
        # on MNIST MSOCD is the descriptor that loses most.
        for name in ("msocd", "raw", "rank", "lbp"):
            cl = fs[(fs["descriptor"] == name) & (fs["condition"] == "identity")]["acc"].mean()
            tn = fs[(fs["descriptor"] == name) & (fs["condition"].isin(tones))]["acc"].mean()
            if np.isfinite(cl) and np.isfinite(tn):
                define_num(f"fullDeg{name.capitalize()}{tag}", float(cl - tn), 3)
        # How much each descriptor moves when the sample goes from the
        # subsample of Section 5.1 to the full release: the paper used to claim
        # the degradation pattern is "unchanged", which is false for two of the
        # four descriptors.
        sub_stem = "grid_mnist_main" if ds == "mnist" else "grid_cifar10_main"
        sub = read(sub_stem)
        if sub is not None:
            subclean = sub[sub["condition"] == "identity"].groupby("descriptor")["acc"].mean()
            for name in ("msocd", "raw", "rank", "lbp"):
                full_clean = fs[(fs["descriptor"] == name)
                                & (fs["condition"] == "identity")]["acc"].mean()
                if name in subclean.index and np.isfinite(full_clean):
                    define_num(f"fullGain{name.capitalize()}{tag}",
                               float(full_clean - subclean[name]), 3)
        for name in ("msocd", "raw", "rank", "lbp", "hist64", "randproj"):
            sub = fs[(fs["descriptor"] == name) & (fs["condition"].isin(tones))]
            if len(sub):
                define_num(f"full{name.capitalize()}{tag}Tones",
                           float(sub["acc"].mean()), 3)

    # ------------------------------------------------------------------ #
    # practical stress test: unknown per-image tone curves
    # ------------------------------------------------------------------ #
    PRACTICAL_NAMES = ("msocd", "hog", "raw", "rank", "hist64", "lbp", "randproj")
    for ds in ("mnist", "cifar10"):
        pr = read(f"practical_{ds}")
        if pr is None:
            continue
        tag = "Mnist" if ds == "mnist" else "Cifar"
        for cond, key in (("identity", "Clean"),
                          ("per_image_logistic", "Logistic"),
                          ("per_image_spline", "Spline")):
            sub = pr[pr["condition"] == cond]
            if sub.empty:
                continue
            for name in PRACTICAL_NAMES:
                row = sub[sub["descriptor"] == name]
                if len(row):
                    define_num(f"prac{name.capitalize()}{tag}{key}",
                               float(row["acc"].mean()), 3)
        for cond, key in (("per_image_logistic", "Logistic"),
                          ("per_image_spline", "Spline")):
            for name in PRACTICAL_NAMES:
                cl = pr[(pr["descriptor"] == name)
                        & (pr["condition"] == "identity")]["acc"].mean()
                tn = pr[(pr["descriptor"] == name)
                        & (pr["condition"] == cond)]["acc"].mean()
                if np.isfinite(cl) and np.isfinite(tn):
                    define_num(f"pracDeg{name.capitalize()}{tag}{key}",
                               float(cl - tn), 3)
        define_num(f"pracN{tag}", float(pr["n"].iloc[0]), 0)

    # ------------------------------------------------------------------ #
    # environment / runtime
    # ------------------------------------------------------------------ #
    meta = TABLES / "grid_mnist_main.meta.json"
    if meta.exists():
        info = json.loads(meta.read_text(encoding="utf-8"))
        env = info.get("environment", {})
        define("pyVersion", str(env.get("python", "--")))
        pkgs = env.get("packages", {})
        define("numpyVersion", str(pkgs.get("numpy", "--")))
        define("sklearnVersion", str(pkgs.get("sklearn", "--")))
        define("skimageVersion", str(pkgs.get("skimage", "--")))
        define("pandasVersion", str(pkgs.get("pandas", "--")))

    # ------------------------------------------------------------------ #
    # write
    # ------------------------------------------------------------------ #
    PAPER.mkdir(parents=True, exist_ok=True)
    out = PAPER / "numbers.tex"
    lines = [
        "% ---------------------------------------------------------------------------",
        "% GENERATED FILE -- do not edit by hand.",
        "% Produced by scripts/make_macros.py from results/tables/*.csv.",
        "% Every numeric claim in main.tex is one of these macros.",
        "% ---------------------------------------------------------------------------",
        "",
    ]
    for key in sorted(MACROS):
        value = MACROS[key]
        if value == "--":
            value = r"\textsc{na}"
        lines.append(f"\\newcommand{{\\{key}}}{{{value}}}")
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}  ({len(MACROS)} macros)")
    if NOTES:
        print("notes:")
        for note in NOTES:
            print(f"  - {note}")
    print("\n--- sample ---")
    for key in sorted(MACROS)[:25]:
        print(f"  \\{key} = {MACROS[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
