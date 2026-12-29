# Simulated Q1 referee report

**Manuscript:** *Invariance Is Not Free: A Multi-Scale Ordinal–Correlation Descriptor for Photometrically Robust Clustering*
**Authors:** Husty Serviana Husain, Utari Wijayanti, Fitriani Agustina
**Review date:** 30 December 2026
**Basis:** JCR Q1 methodological-journal standard (statistics / image-representation methodology). This is an internal self-review, not an editor's decision.

## Recommendation

- For a **Q1 methodological statistics/data-mining journal**: **reject** in current form; the contribution is not a new statistical methodology of Q1 novelty or depth.
- For a **Q2 applied image/vision journal**: **major revision**, mainly by correcting claims, clarifying the evidence, and adding a fair comparison against a non-invariant counterpart and at least one modern baseline or an additional real dataset.

## Summary of the submission

The paper introduces MSOCD, a training-free image descriptor formed by concatenating (i) histograms of the 24 orderings of 2x2 blocks, (ii) neighbour-exceedance histograms, and (iii) rank autocorrelations over dyadic scales and a spatial pyramid. The authors prove exact invariance to strictly increasing tone maps (Theorem 1), bound the deviation of the **block-pattern histogram** under bounded perturbations (Theorem 2 and Corollary 1), characterise decreasing maps, and add an estimator view with an asymptotic-normality proposition (Proposition 1). A reproducible empirical study compares MSOCD against classical descriptors on synthetic textures, sklearn digits, MNIST and CIFAR-10, including paired replication, ablations, a reduced full-scale run and a per-image tone-curve stress test.

## Strengths

1. **Exactness and clarity of the invariance argument.** Theorem 1 is simple and correctly motivated; the distinction between 8-bit requantisation and the continuous map is important and the paper treats it explicitly.
2. **Honest reporting.** The paper reports mixed and negative results, uses paired replication, Holm correction and confidence intervals, and discusses its own limitations in unusual detail. This is a genuine strength.
3. **Reproducibility infrastructure.** Public code, Zenodo DOI, generated LaTeX macros from CSV tables, unit tests, notebooks and download scripts are strong.
4. **Useful stress test.** The per-image logistic and spline curves in Section 6.9 address a real limitation of global tone-map evaluations.

## Major comments

### M1. The methodological contribution is below Q1 novelty standard

The three descriptor blocks are combinations/generalizations of existing constructions: block-permutation histograms generalize census/ordinal-pattern ideas; the exceedance histogram is a coarsened LBP; rank autocorrelation is a standard rank dependence summary. Theorem 1 is an immediate consequence of order preservation; Theorem 2/Corollary 1 are elementary union/perturbation bounds; Proposition 1 invokes a standard CLT for bounded α-mixing arrays. No new estimator, model, algorithm, selection procedure or inferential test is developed beyond concatenating these blocks and applying standard PCA/clustering. The previous CSSC reviewer already identified this as the central problem. For a Q1 statistics/data-mining venue, this is not enough. A Q1 contribution would need a genuinely new statistical procedure with non-trivial properties and demonstrated utility, not a new feature concatenation plus an off-the-shelf CLT.

### M2. Claims of “photometric robustness” and practical benefit exceed the evidence

The real-data results are explicitly mixed:

- On clean MNIST, HOG reaches 0.641 ACC while MSOCD reaches 0.527; on clean CIFAR-10 they are 0.252 vs 0.254 in the main factorial and 0.260 vs 0.275 in the replication.
- Only 5 of 28 tone-map contrasts survive Holm correction, and all five belong to descriptors with no invariance mechanism; no contrast involving MSOCD is resolvable, and every resolvable effect is at most 0.012 ACC.
- In the per-image stress test, MSOCD degrades by 0.032 ACC on CIFAR-10 under the logistic curve while HOG degrades by 0.001. On MNIST MSOCD is the most stable descriptor under logistic curves (0.002 vs 0.027 for HOG), but its absolute ACC remains below HOG's (0.525 vs 0.614).

Thus the evidence supports “exact invariance is available cheaply and is relatively stable under per-image tone curves on MNIST” — not a general practical advantage of MSOCD for photometrically robust clustering. The title, abstract and repeated “benefit” language overstate this. The conclusion that “the benefit is established by theory and simulation, not by these benchmarks” is honest but should be reflected in the title and abstract, or the claims should be narrowed. The earlier contradiction “no cost on colour images” has been corrected in the working manuscript, but the structural tension remains.

### M3. The synthetic simulation confounds invariance with local spatial structure

MSOCD reaches 0.878 in the simulation while the rank baseline reaches 0.348. Both are exactly invariant to the tone maps. The large gap between them is therefore due to the local/pyramidal ordinal structure, not to invariance. Comparing MSOCD with non-invariant descriptors mixes two effects (invariance and spatial structure). The sentence that the simulation shows “what decides the ordering under a tone map is ... how much invariance the descriptor has built in” is too strong. A clean design needs a non-invariant counterpart of MSOCD (e.g., MSOCD computed on intensity magnitudes with normalization or on a non-invariant version of the same blocks), and HOG/random-projection controls should be included in the same simulation. Without this, the simulation cannot isolate the effect of invariance, and the paper's main positive evidence is confounded.

### M4. Real-data scope and baselines are insufficient for Q1

The real benchmarks are MNIST and CIFAR-10, plus 8x8 digits. The paper acknowledges that learned representations would likely beat all numbers and that the clustering back-ends are classical. Classical HOG, LBP, intensity histogram, raw pixels and random projection are not a sufficient comparison for a Q1 image/vision or data-mining paper. A Q1 reviewer would require at least one modern learned representation or a current invariant/robust descriptor, and ideally one genuinely photometric real dataset (different cameras, exposure curves, or illumination). The reduced full-scale run has only four descriptors and four conditions; it cannot support a claim that “the comparison is repeated at full scale” for the main factorial, especially because HOG is absent. These points must either be added or the paper must be repositioned honestly as a reproducible negative/mixed-result study for a Q2 applied venue.

### M5. Proposition 1 is not a developed statistical result

Proposition 1 assumes strict stationarity and α-mixing of the local statistics with summable coefficients, but these assumptions are neither justified nor checked for natural images. The proof is a sketch; the rank-field perturbation is asserted to be uniformly O_p(N^{-1/2}), the ratio/ρ(u) delta-method step is not written out, and the block-bootstrap consistency is conditional on “standard additional conditions” that are not stated. No coverage or calibration experiment is reported. The proposition is not used anywhere in the experiments. For Q1 standards, this reads as a decorative addition. Either prove it under explicit conditions and validate the bootstrap, or remove it from the contribution list and present it as an outlook.

### M6. No direct inference between descriptors

The 28 tests compare each descriptor's tone-map degradation with zero. They do not provide paired tests of MSOCD versus HOG or versus the rank baseline, yet the text repeatedly claims that one descriptor “leads” or is “first.” Overlapping bootstrap intervals are used descriptively, which is acceptable, but the key ranking claims need direct paired contrasts (e.g., paired differences over replications with CIs and multiplicity control) or should be stated as descriptive. This is especially important for the small CIFAR-10 clean difference (0.254 vs 0.252 in the main table). The paper should add direct tests or remove “first/leads” language.

### M7. The full-scale and ablation sections do not support the stated generality

- Full-scale: only MSOCD, raw pixels, rank pixels and LBP; no HOG, histogram or random projection; one mini-batch run, no replication. The text acknowledges the caution but still concludes that the clean ordering is supported at full scale; with HOG absent this is not a comparison of the full factorial.
- Ablations: only on MNIST; no CIFAR-10 ablation. The ablation is informative but cannot establish that the pyramid is the key component for the descriptor generally.
- Stability: the data-driven silhouette never selects true k; this is an honest negative result, but it raises the question of how a practitioner would use the descriptor without knowing k. The paper should either show a practical alternative or avoid implying that the descriptor is ready for unsupervised use.

### M8. Relation to the literature is thin

The manuscript has 32 references and only four related-work paragraphs. A Q1 submission needs a fuller positioning against (i) ordinal-pattern/permutation-entropy methods in image analysis and texture, (ii) rank/census-transform descriptors and their invariant properties, (iii) invariant/robust image representations and modern self-supervised clustering, and (iv) the statistical literature on distribution-free inference and block bootstrap. The current paper cites only a few of these and does not compare with recent alternatives. This also feeds back into M1: without a thorough literature map, the claimed novelty of the combination cannot be assessed.

## Minor comments and technical corrections

1. **Test count mismatch (fixed in working copy).** `\unitTests` was hard-coded as 116, while the test suite currently reports 120 passed. It has been updated to 120; the repository README was also updated.
2. **Stale journal-class text (fixed in working copy).** The Data and code availability section previously said `smoke_compile.py` compiles against a “journal class which cannot be redistributed”; this was a leftover from the Taylor & Francis template. It now correctly says the script compiles from a clean copy. The phrase “the URL is the one registered for this manuscript” was also removed; the repository retains its legacy `msocd-ordinal-copula` name for archival continuity.
3. **Contribution 4 exactness claim (fixed in working copy).** “residual error is exactly the fraction of blocks that contain a tie” was too strong; it is now “controlled by the fraction of blocks that contain a tie.”
4. **Descriptor count (fixed in working copy).** The paper now says “up to eight descriptors” and “up to seven competitors,” and clarifies that Gabor energies appear only on the small benchmark; six other competitors appear on all three image benchmarks, and four appear in the simulation.
5. **Full-scale scope (fixed in working copy).** The text and Table 6 caption now call the run “reduced” and list the four descriptors/conditions; the previous wording implied the whole factorial was repeated.
6. **Colour-cost claims (fixed in working copy).** Abstract, introduction, results, discussion and conclusion now distinguish globally shared tone maps from the per-image logistic stress test, which costs MSOCD 0.032 ACC on CIFAR-10.
7. **Simulation attribution (fixed in working copy).** The introduction now notes that MSOCD and the rank baseline are both invariant, so their 0.878 vs 0.348 gap reflects local structure as well; the simulation alone does not isolate invariance. The underlying design issue (M3) remains for future revision.
8. **Hard-coded 91.8%.** The sentence “on MNIST just \tieFreeMean{} of blocks are tie-free, so the rest --- 91.8% of them --- can move” mixes a macro with a hard-coded complement. Either derive the complement from the same table or compute it in the prose generator. Minor but worth fixing before submission.
9. **Table 4 caption wording.** “its numbers differ from these by more than the differences it was being used to argue about” is awkward and could be shortened to a plain explanation that the single-run table is descriptive and superseded by the replicated intervals.
10. **NMI/ARI not shown.** The protocol says all three indices are stored and conclusions do not depend on the choice, but the main results report only ACC. Provide a supplementary table or a sentence quantifying the NMI/ARI results; otherwise the claim is not visible to a reader.
11. **Per-image stress test sample size.** The stress test uses n≈4000 and four back-ends but no independent replication; the 0.002 vs 0.027 difference is promising but should be reported with a paired interval or explicitly labelled exploratory. The current text calls it a “stress test,” which is fine, but a reviewer may ask for replication.
12. **Repository name.** The legacy URL contains `ordinal-copula` while the method was renamed to Ordinal–Correlation. The manuscript now says the URL retains its original registered name; for a new submission, consider creating a redirect or a new archive with a neutral URL in addition to the DOI.

## Scores against Q1 criteria

| Criterion | Score (1–5) | Comment |
|---|---:|---|
| Originality / methodological novelty | 2 | combination of known descriptors; standard theorem/CLT |
| Theoretical depth | 2 | Theorem 1 elementary; Theorem 2 limited to block histogram; Prop. 1 proof sketch |
| Empirical rigour | 3 | strong replication and honest reporting; narrow data scope |
| Practical significance | 2 | no real-data advantage established; mixed/negative results |
| Reproducibility | 5 | code, DOI, generated macros, tests, notebooks |
| Clarity and presentation | 3 | generally clear but long and repetitive; some overclaims |
| Fit to Q1 methodological journal | 1–2 | primarily an applied descriptor/benchmark study |

## What would move the paper toward Q1/Q2 acceptance

1. **For Q1:** develop a genuinely new statistical procedure (e.g., a validated inferential/bootstrap framework for the descriptor with coverage theory, a formal invariance test, or a principled scale/pyramid selection criterion with non-trivial theory), add multiple real datasets including genuinely heterogeneous photometry, add modern learned/invariant baselines, add direct paired tests between methods, and shorten the paper around the new contribution. This is a substantial new paper, not copy-editing.
2. **For Q2 without APC:** the realistic path is to reposition as a rigorous applied image-representation study, fix the claims and evidence gaps that do not require new theory (direct pairwise tests, clearer scope, full-scale correct framing, maybe one additional dataset if time allows), and target a Q2 image/vision journal with subscription option (see the shortlist in `submission/q2_no_apc_shortlist.md`).

## Addendum after the review: direct paired contrasts added

The working manuscript now includes `scripts/analyse_pairwise.py` and `results/tables/replication_pairwise_summary.csv`: paired differences MSOCD minus each competitor for clean ACC and degradation over the 20 replications, with percentile bootstrap CIs and Wilcoxon tests, Holm-corrected across all 48 contrasts. Table S6 in the supplement reports the MSOCD–HOG contrasts. Of the 48 contrasts, 19 survive Holm, all for clean ACC; none of the 24 degradation contrasts survives. The main text now states that the CIFAR-10 clean lead over HOG is small and not significant after family-wise correction, and that the real-data experiments do not establish a relative robustness advantage over HOG. This addresses M6 in part but does not remove M1–M5 or M7–M8.

Further additions after the review:

- **M3 (simulation confound):** a fixed-quantization sibling, MSOCD-Q8, has the same blocks, scales and pyramid as MSOCD but rounds each image to eight fixed intensity levels and is therefore not invariant to tone maps. In 100 controlled replications it matches MSOCD reasonably on clean data (0.871 vs 0.881) but falls to 0.798 under per-image gamma (a drop of 0.074), while MSOCD moves from 0.881 to 0.880. This gives a same-architecture non-invariant control and directly isolates the effect of invariance; it is now reported in Section 6.2 and Table `TabControl`.
- **M4 (modern baseline):** a two-hidden-layer neural autoencoder (256–64) trained unsupervised on clean images is now included as a shallow learned-representation baseline on MNIST and CIFAR-10 (Section 6.10, Table `TabLearned`). It underperforms MSOCD on clean data (0.427 vs 0.527 on MNIST; 0.185 vs 0.254 on CIFAR-10) and is less stable under tone maps. This is a learned baseline but **not** a modern deep self-supervised model; the stronger comparison remains open.
- **M5 (theory):** Corollary 2 now gives an explicit finite-sample stability bound for the exceedance histogram (32Mε under bounded-density i.i.d. intensities), and the proof sketch of Proposition 1 notes the multivariate Cramér–Wold extension. Proposition 1 remains a proof sketch with untested α-mixing assumptions; the rank correlogram still lacks an explicit stability rate. This improves but does not complete the theory.

After these additions, M2 is partially mitigated by claim revisions, M3 is substantially addressed for the simulation, M4 is partially addressed with a shallow (not modern deep) learned baseline, M5 is improved but not complete, and M6 is partly addressed. **M1 (methodological novelty), M7 (scope/generality) and M8 (thin literature) remain major open issues for a Q1 submission.** For JVCI/Q2 the paper is now more defensible, but a reviewer may still ask for a modern self-supervised baseline and a clearer single methodological contribution.
