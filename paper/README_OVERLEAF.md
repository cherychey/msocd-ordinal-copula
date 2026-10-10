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

## Do not edit `numbers.tex` by hand

It is produced by `scripts/make_macros.py`, which reads `results/tables/*.csv`:

```bash
python experiments/run_all.py          # or run the stages you need
python scripts/make_figures.py         # regenerates figures/ and results/figures/
python scripts/make_macros.py          # regenerates numbers.tex
python scripts/check_macros.py         # macros defined, values LaTeX-safe, refs resolve
python scripts/bundle_paper.py         # self-contained Overleaf folder + zip
python scripts/verify_results.py       # the paper's claims follow from the tables
```

`check_macros.py --tex paper/overleaf/main.tex` validates the bundled copy as
well, which is worth doing before uploading.

Editing a number in the prose rather than in the tables is the one thing that
breaks the guarantee that the text, the tables and the code agree.
