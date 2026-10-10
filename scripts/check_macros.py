#!/usr/bin/env python
"""Check that every macro used in ``paper/main.tex`` is defined in ``numbers.tex``.

A missing macro would silently compile into a bold ``??`` or an error at exactly
the moment the manuscript is submitted, so this is checked explicitly rather than
left to the LaTeX run::

    python scripts/check_macros.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"

#: Macros that come from the document class, the standard packages or LaTeX
#: maths mode, so they are not expected in numbers.tex.
BUILTIN = {
    "documentclass", "usepackage", "begin", "end", "section", "subsection",
    "subsubsection", "paragraph", "title", "author", "name", "affil", "thanks",
    "maketitle", "articletype", "label", "ref", "eqref", "cite", "citet",
    "citep", "bibliographystyle", "bibliography", "input", "includegraphics",
    "caption", "centering", "toprule", "midrule", "bottomrule", "cmidrule",
    "multicolumn", "textwidth", "textsuperscript", "url", "emph", "textbf",
    "textit", "texttt", "textsc", "text", "mathrm", "mathbb", "mathcal",
    "mathbf", "frac", "tfrac", "dfrac", "binom", "sum", "prod", "int", "iint",
    "min", "max", "log", "exp", "infty", "varepsilon", "gamma", "theta", "pi",
    "rho", "tau", "sigma", "delta", "ell", "Omega", "tilde", "bar", "hat",
    "circ", "cdot", "times", "le", "ge", "neq", "approx", "sim", "in",
    "subset", "subseteq", "cup", "cap", "forall", "exists", "mid", "mapsto",
    "iff", "prec", "setminus", "dots", "to", "left", "right", "big", "Big", "qquad",
    "quad", "hspace", "vspace", "newline", "item", "enumerate", "figure",
    "table", "tabular", "subfig", "setlength", "renewcommand", "newcommand",
    "fontsize", "selectfont", "bibhang", "bibliographytypesize",
    "Pr", "TV", "msocd",
}

#: Macros defined inside main.tex by \\newcommand.
DEFINED_IN_TEX = {"msocd", "TV"}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tex", default=str(PAPER / "main.tex"),
                    help="manuscript to check; point it at paper/overleaf/main.tex "
                         "to validate the self-contained Overleaf bundle")
    args = ap.parse_args(argv)

    tex_path = Path(args.tex)
    if not tex_path.exists():
        print(f"FAIL: {tex_path} does not exist")
        return 1
    tex = tex_path.read_text(encoding="utf-8")

    # numbers.tex is only needed when the manuscript actually includes it; the
    # bundled copy has the macros inlined already.
    numbers = ""
    if re.search(r"\\input\{numbers\}", tex):
        numbers_path = tex_path.parent / "numbers.tex"
        if not numbers_path.exists():
            print(f"FAIL: {tex_path.name} does \\input{{numbers}} but "
                  f"{numbers_path} does not exist.")
            print("      Upload paper/numbers.tex, or use the self-contained "
                  "bundle from scripts/bundle_paper.py.")
            return 1
        numbers = numbers_path.read_text(encoding="utf-8")
    else:
        print(f"({tex_path.name} has the macros inlined; numbers.tex not needed)")

    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z][A-Za-z0-9]*)\}", numbers))
    defined |= set(re.findall(r"\\newcommand\{\\([A-Za-z][A-Za-z0-9]*)\}", tex))
    defined |= DEFINED_IN_TEX

    # Strip comments so that commented-out text does not raise false alarms.
    body = "\n".join(line.split("%")[0] for line in tex.splitlines())
    # Control sequences may contain digits (\ablK4MnistClean), so the pattern
    # must not stop at the first non-letter.
    used = set(re.findall(r"\\([A-Za-z][A-Za-z0-9]*)", body))

    missing = sorted(m for m in used - defined - BUILTIN
                     # ``\times4`` and ``\tfrac12`` are maths macros followed by
                     # digits, not project macros.
                     if re.sub(r"[0-9]+$", "", m) not in BUILTIN)
    unused = sorted(d for d in defined if d not in used)

    # A macro value containing an unescaped % would comment out the rest of the
    # line and silently break the PDF, so check the values too.
    unsafe: list[str] = []
    for name, value in re.findall(
            r"\\newcommand\{\\([A-Za-z][A-Za-z0-9]*)\}\{([^}]*)\}", numbers or tex):
        cleaned = value.replace(r"\%", "").replace(r"\&", "").replace(r"\#", "")
        if any(ch in cleaned for ch in "%&#"):
            unsafe.append(f"\\{name} = {value}")

    # Cross-references must resolve, or LaTeX prints ?? in the PDF.
    defined_labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    referenced = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex))
    dangling = sorted(referenced - defined_labels)

    print(f"macros defined : {len(defined)}")
    print(f"macros used    : {len(used)}")
    print(f"labels         : {len(defined_labels)} defined, {len(referenced)} referenced")
    if missing:
        print(f"\nMISSING ({len(missing)}): these appear in {tex_path.name} but are not defined")
        for m in missing:
            print(f"  \\{m}")
    if unsafe:
        print(f"\nUNSAFE VALUES ({len(unsafe)}): an unescaped % &# breaks the PDF")
        for entry in unsafe:
            print(f"  {entry}")
    if dangling:
        print(f"\nDANGLING REFERENCES ({len(dangling)}): these would print ??")
        for entry in dangling:
            print(f"  \\ref{{{entry}}}")
    if unused:
        print(f"\nunused definitions: {len(unused)} (harmless: they are quoted in"
              " the tables and figures but not in the prose)")
    if not (missing or unsafe or dangling):
        print("\nOK: every macro used is defined, every value is LaTeX-safe, "
              "and every reference resolves.")
    return 1 if (missing or unsafe or dangling) else 0


if __name__ == "__main__":
    sys.exit(main())
