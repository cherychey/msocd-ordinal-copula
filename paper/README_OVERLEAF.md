# Compiling the manuscript

## Quick way: a self-contained bundle

`main.tex` reads its numbers from `numbers.tex` through `\input{numbers}`. To
avoid a missing-file error on Overleaf or a journal portal, build the bundle:

```bash
python scripts/bundle_paper.py
```

It writes `paper/overleaf/` and `paper/overleaf.zip`, with `numbers.tex` inlined
into `main.tex`. The manuscript uses the standard `article` class (Wiley
free-format submission), so no publisher class file is required. Upload the zip
at *New Project → Upload Project*, or upload `paper/overleaf.zip` to the
journal portal. See `paper/overleaf/CARA_UPLOAD.md` for the Indonesian version.

## The supplement

`paper/supplement.tex` is a standalone `article`-class document with the
invariance table and figure (Table S1, Figure S1), the cluster-stability table
and figure (Table S2, Figure S2), the single-run ablation kept for comparison
(Table S3), and the full-scale confirmation runs (Table S4). It can be compiled
separately and uploaded as a supplementary PDF. The main text refers to its
objects by literal number (`Table~S1`), because LaTeX cannot resolve references
across separately compiled documents.

The bundle is generated after any change to the tables or macros. It contains
only the figures the manuscript actually includes.

## Uploading the maintained source

| File | What it is |
|---|---|
| `main.tex` | the manuscript (`article` class, 12 pt, line numbers, author-year references) |
| `numbers.tex` | **generated** — every number quoted in `main.tex`, as a macro; must be shipped with the source |
| `references.bib` | bibliography, compiled with `apacite` |
| `figures/` | the figures referenced by `main.tex` |

Set `main.tex` as the main document and compiler **pdfLaTeX**; recompile two or
three times so that `apacite` settles.

## Compiling locally

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Verify before uploading

```bash
python scripts/check_macros.py                              # macros defined and legal
python scripts/check_macros.py --tex paper/overleaf/main.tex  # bundled copy too
python scripts/smoke_compile.py                             # compiles a clean copy
```

`check_macros.py` enforces that every macro name is letters-only and that every
cross-reference resolves. `smoke_compile.py` compiles a clean copy with Tectonic
(or `pdflatex`) to catch undefined control sequences, malformed tables or figures
and missing files.

## Do not edit `numbers.tex` by hand

It is produced by `scripts/make_macros.py`, which reads `results/tables/*.csv`:

```bash
python experiments/run_all.py          # or run the stages you need
python scripts/make_figures.py         # regenerates figures/ and results/figures/
python scripts/make_macros.py          # regenerates numbers.tex
python scripts/check_macros.py         # macros defined, names legal, refs resolve
python scripts/bundle_paper.py         # self-contained Overleaf folder + zip
python scripts/smoke_compile.py        # compiles a clean copy
python scripts/verify_results.py       # the paper's claims follow from the tables
```
