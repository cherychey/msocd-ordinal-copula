# Compiling the manuscript

## The quick way: a self-contained bundle

`main.tex` pulls its numbers from `numbers.tex` with `\input{numbers}`. If that
file is not uploaded, the compile stops with

```
LaTeX Error: File `numbers.tex' not found.
```

To avoid that class of error entirely, build the bundle:

```bash
python scripts/bundle_paper.py
```

It writes `paper/overleaf/` **and** `paper/overleaf.zip`, in which `numbers.tex`
is inlined into `main.tex`. Upload the zip at
*New Project → Upload Project*, add `interact.cls`, and compile. Nothing else is
needed. See `paper/overleaf/CARA_UPLOAD.md` for the same instructions in
Indonesian, shipped inside the bundle.

## The supplement

`paper/supplement.tex` holds the material the journal page budget does not allow
in the main text: the per-descriptor invariance table and its figure (Table S1,
Figure S1), the cluster-stability table and its figure (Table S2, Figure S2), the
single-run ablation kept for comparison (Table S3), and the full-scale
confirmation runs (Table S4).

It is deliberately **standalone**: it uses plain `article.cls`, so it compiles
without `interact.cls` and can be produced as a separate PDF for submission. The
main text refers to its objects by literal number (`Table~S1`) rather than by
`\ref`, because the two documents are compiled separately and LaTeX cannot
resolve a reference across them. If the journal asks for a single merged PDF,
change those literals back to `\ref` after merging the two files.

> If you later move an object between the two documents, update both the literal
> `S`-number in `main.tex` and the `\label` in `supplement.tex`. Nothing checks
> this automatically; it is the one place where a number can drift by hand.

The bundle is a build artefact and is **not** committed (see `.gitignore`);
regenerate it after any change to the tables or the macros. It contains only the
ten figures the manuscript actually includes.

## The maintained way: upload this folder as it is

| File | What it is |
|---|---|
| `main.tex` | the manuscript (Taylor & Francis `interact` class, APA references) |
| `numbers.tex` | **generated** — every number quoted in `main.tex`, as a macro. **Must be uploaded.** |
| `references.bib` | bibliography, compiled with `apacite` |
| `figures/` | the ten figures referenced by `main.tex` |

In Overleaf: *New Project → Upload Project*, upload the **contents of this
folder** (keeping the `figures/` subdirectory), set `main.tex` as the main
document, compiler **pdfLaTeX**, then recompile two or three times so that
`apacite` and BibTeX settle.

Do not upload the repository root: `figures/...` is resolved relative to the
project root, so `main.tex` must sit at the top level next to `figures/`.

## What is *not* here

`interact.cls` is not redistributed. Download the **Interact-APA** bundle from
the Taylor & Francis author instructions for *Communications in Statistics* and
place `interact.cls` next to `main.tex`. The bibliography style is `apacite`,
which ships with TeX Live and MiKTeX and is already available on Overleaf.

## Compiling locally

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Verify before uploading

Two minutes here saves a round trip through the Overleaf error log:

```bash
python scripts/check_macros.py                              # macros defined and legal
python scripts/check_macros.py --tex paper/overleaf/main.tex  # the bundle too
python scripts/smoke_compile.py                             # actually compiles it
```

`check_macros.py` enforces that every macro **name** is letters-only. TeX ends a
control sequence at the first non-letter, so `\ablK1MnistClean` is not one macro
but `\ablK` followed by the text `1MnistClean`; a manuscript full of such names
fails with `Missing \begin{document}` and then a hundred follow-on errors. That
mistake reached a real submission once.

`smoke_compile.py` substitutes a small stub for `interact.cls` and compiles the
manuscript with Tectonic (or `pdflatex`). It validates the body — every control
sequence exists, the tables and figures are well formed, the bibliography
resolves — but **not** the Taylor & Francis layout, which only the real class can
do. It found the undeclared `theorem` environment that would otherwise have been
the next error on Overleaf.

## Do not edit `numbers.tex` by hand

It is produced by `scripts/make_macros.py`, which reads `results/tables/*.csv`:

```bash
python experiments/run_all.py          # or run the stages you need
python scripts/make_figures.py         # regenerates figures/ and results/figures/
python scripts/make_macros.py          # regenerates numbers.tex
python scripts/check_macros.py         # macros defined, names legal, refs resolve
python scripts/bundle_paper.py         # self-contained Overleaf folder + zip
python scripts/smoke_compile.py        # compiles the body against a stub class
python scripts/verify_results.py       # the paper's claims follow from the tables
```

`check_macros.py --tex paper/overleaf/main.tex` validates the bundled copy as
well, which is worth doing before uploading.

Editing a number in the prose rather than in the tables is the one thing that
breaks the guarantee that the text, the tables and the code agree.
