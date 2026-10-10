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


def main() -> int:
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    numbers_path = PAPER / "numbers.tex"
    if not numbers_path.exists():
        print(f"FAIL: {numbers_path} does not exist; run scripts/make_macros.py")
        return 1
    numbers = numbers_path.read_text(encoding="utf-8")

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

    print(f"macros defined : {len(defined)}")
    print(f"macros used    : {len(used)}")
    if missing:
        print(f"\nMISSING ({len(missing)}): these appear in main.tex but are not defined")
        for m in missing:
            print(f"  \\{m}")
    if unused:
        print(f"\nunused definitions: {len(unused)} (harmless: they are quoted in"
              " the tables and figures but not in the prose)")
    if not missing:
        print("\nOK: every macro used in main.tex is defined.")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
