# Compiling the manuscript

## Files in this folder

| File | What it is |
|---|---|
| `main.tex` | the manuscript (Taylor & Francis `interact` class, APA references) |
| `numbers.tex` | **generated** — every number quoted in `main.tex`, as a macro |
| `references.bib` | bibliography, compiled with `apacite` |
| `figures/` | the ten figures referenced by `main.tex` |

## What is *not* here

`interact.cls` is not redistributed. Download the **Interact-APA** bundle from the
Taylor & Francis author instructions for *Communications in Statistics* and place
`interact.cls` next to `main.tex`. The bibliography style is `apacite`, which ships
with TeX Live and MiKTeX and is already available on Overleaf.

## Overleaf

1. Create a new project and upload the contents of this folder, keeping the
   `figures/` subdirectory.
2. Upload `interact.cls` as well.
3. Set the compiler to **pdfLaTeX**.
4. Compile three times (or use `latexmk`), because `apacite` needs a BibTeX pass and
   two further LaTeX passes to resolve the citations.

Locally:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Do not edit `numbers.tex` by hand

It is produced by `scripts/make_macros.py`, which reads `results/tables/*.csv`:

```bash
python experiments/run_all.py       # or run the stages you need
python scripts/make_figures.py      # regenerates figures/ and results/figures/
python scripts/make_macros.py       # regenerates numbers.tex
python scripts/check_macros.py      # every macro used in main.tex is defined
python scripts/verify_results.py    # the paper's claims follow from the tables
```

Editing a number in the prose rather than in the tables is the one thing that breaks
the guarantee that the text, the tables and the code agree.
