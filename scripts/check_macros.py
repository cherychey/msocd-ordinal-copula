#!/usr/bin/env python
"""Static checks on the manuscript, short of running LaTeX.

Five things are verified, and the second one exists because it was missed once
and cost a full round trip with the journal template:

1. every control sequence used in ``main.tex`` is defined in ``numbers.tex``,
   in ``main.tex`` itself, or is a known LaTeX/maths command;
2. **every macro name is letters-only.**  TeX ends a control sequence at the
   first non-letter, so ``\\ablK1MnistClean`` is the macro ``\\ablK`` followed by
   the text ``1MnistClean``; the file then fails with ``Missing \\begin{document}``
   and dozens of follow-on errors.  An earlier version of this script had a
   comment asserting the opposite and passed a manuscript that could not compile;
3. no macro *value* contains an unescaped ``%``, ``&`` or ``#``, which would
   silently comment out the rest of the line;
4. every ``\\ref``/``\\eqref`` resolves to a ``\\label``, or LaTeX prints ``??``;
5. no stray ``\\word123`` patterns that look like an intended macro name.

Usage::

    python scripts/check_macros.py
    python scripts/check_macros.py --tex paper/overleaf/main.tex   # the bundle
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"

#: Commands provided by the document class, the standard packages or maths mode.
#: A control sequence not in this set and not defined by the project is a bug.
BUILTIN = {
    # document structure
    "documentclass", "usepackage", "begin", "end", "section", "subsection",
    "subsubsection", "paragraph", "subparagraph", "title", "author", "name",
    "affil", "thanks", "maketitle", "articletype", "label", "ref", "eqref",
    "pageref", "cite", "citet", "citep", "citeauthor", "citeyear",
    "bibliographystyle", "bibliography", "input", "include", "includegraphics",
    "caption", "centering", "toprule", "midrule", "bottomrule", "cmidrule",
    "multicolumn", "textwidth", "textsuperscript", "url", "href", "emph",
    "textbf", "textit", "texttt", "textsc", "textrm", "textsf", "text",
    "mathrm", "mathbb", "mathcal", "mathbf", "mathit", "operatorname",
    "frac", "tfrac", "dfrac", "binom", "sqrt", "sum", "prod", "int", "iint",
    "oint", "min", "max", "log", "ln", "exp", "sup", "inf", "lim", "arg",
    "infty", "varepsilon", "epsilon", "gamma", "Gamma", "theta", "Theta",
    "pi", "Pi", "rho", "tau", "sigma", "Sigma", "delta", "Delta", "ell",
    "Omega", "omega", "lambda", "Lambda", "mu", "nu", "xi", "zeta", "eta",
    "alpha", "beta", "phi", "varphi", "Phi", "psi", "chi", "kappa",
    "tilde", "bar", "hat", "widehat", "widetilde", "overline", "underline",
    "circ", "cdot", "cdots", "ldots", "dots", "times", "le", "leq", "ge",
    "geq", "neq", "approx", "sim", "simeq", "equiv", "propto", "in", "notin",
    "subset", "subseteq", "supset", "cup", "cap", "forall", "exists", "mid",
    "mapsto", "iff", "implies", "prec", "succ", "setminus", "left", "right",
    "big", "Big", "bigg", "Bigg", "qquad", "quad", "hspace", "vspace",
    "Longrightarrow", "Rightarrow", "longrightarrow", "Longleftarrow",
    "mathcal", "mathbb", "operatorname", "widehat", "widetilde",
    "newline", "linebreak", "item", "enumerate", "itemize", "figure",
    "table", "tabular", "subfig", "subfloat", "setlength", "renewcommand",
    "date", "linenumbers", "theoremstyle", "emergencystretch",
    "providecommand", "fontsize", "selectfont", "bibhang",
    "bibliographytypesize", "small", "footnotesize", "scriptsize", "tiny",
    "normalsize", "large", "Large", "huge", "Huge", "textbackslash",
    "textasciitilde", "Pr", "to", "mapsto", "newcommand", "renewcommand",
    "providecommand", "DeclareMathOperator", "ensuremath", "mbox", "hbox",
    "vbox", "noindent", "par", "relax", "protect", "expandafter",
    "makeatletter", "makeatother", "newtheorem", "path", "sloppy",
    "fussy", "raggedright", "clearpage", "newpage", "vfill", "hfill",
    "setcounter", "addtocounter", "value", "arabic", "roman", "alph",
    "TeX", "LaTeX", "LaTeXe", "BibTeX", "TeXLive", "today",
    "addlinespace", "pm", "mp", "textnormal", "mathnormal", "bm",
    "boldsymbol", "shortstack", "tablenote", "setlength", "addtolength",
}

#: Names defined inside main.tex with \\newcommand.
DEFINED_IN_TEX = {"msocd", "TV"}

#: Preamble commands whose argument is a name, not text: `\name{...}` in the
#: interact class, `\newcommand{\foo}` anywhere.
_NAME_DEFINING = ("newcommand", "renewcommand", "providecommand")


def check(tex_path: Path) -> int:
    tex = tex_path.read_text(encoding="utf-8")

    # numbers.tex is only needed when the manuscript includes it; the bundled
    # copy has the macros inlined already.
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

    # ------------------------------------------------------------------ #
    # 1 + 2. macro definitions must exist and be letters-only
    # ------------------------------------------------------------------ #
    definitions = re.findall(
        r"\\(?:" + "|".join(_NAME_DEFINING) + r")\s*\{\\([^}]*)\}", numbers + tex)
    bad_names = [d for d in definitions if not d.isalpha()]
    defined = {d for d in definitions if d.isalpha()}
    defined |= DEFINED_IN_TEX

    # ------------------------------------------------------------------ #
    # TeX semantics: a control sequence is \ followed by letters only.
    # ------------------------------------------------------------------ #
    body = "\n".join(line.split("%")[0] for line in tex.splitlines())
    used = set(re.findall(r"\\([A-Za-z]+)", body))
    missing = sorted(used - defined - BUILTIN)

    # Anything of the form \word123 can only be a macro name that TeX will not
    # read as intended, or an accidental collision with the following text.
    # Math commands (\times4) are legitimate and are filtered out by checking
    # whether the letters part is a known command.
    suspicious = sorted({
        f"\\{letters}{digits}"
        for letters, digits in re.findall(r"\\([A-Za-z]+)([0-9]+)", body)
        if letters in defined or letters not in BUILTIN
    })

    # ------------------------------------------------------------------ #
    # 3. macro values must be LaTeX-safe
    # ------------------------------------------------------------------ #
    unsafe: list[str] = []
    for name, value in re.findall(
            r"\\(?:newcommand|renewcommand)\{\\([A-Za-z]+)\}\{([^}]*)\}",
            numbers or tex):
        cleaned = value.replace(r"\%", "").replace(r"\&", "").replace(r"\#", "")
        if any(ch in cleaned for ch in "%&#"):
            unsafe.append(f"\\{name} = {value}")

    # ------------------------------------------------------------------ #
    # 4. cross-references must resolve
    # ------------------------------------------------------------------ #
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    referenced = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex))
    dangling = sorted(referenced - labels)

    # ------------------------------------------------------------------ #
    # report
    # ------------------------------------------------------------------ #
    print(f"macros defined : {len(defined)}")
    print(f"macros used    : {len(used)}")
    print(f"labels         : {len(labels)} defined, {len(referenced)} referenced")

    if bad_names:
        print(f"\nILLEGAL MACRO NAMES ({len(bad_names)}): TeX stops a control "
              "sequence at the first non-letter")
        for name in sorted(set(bad_names)):
            print(f"  \\{name}  ->  TeX reads \\{re.match(r'[A-Za-z]+', name).group(0)}"
                  f" then {name[len(re.match(r'[A-Za-z]+', name).group(0)):]!r}")
    if suspicious:
        print(f"\nSUSPICIOUS CONTROL SEQUENCES ({len(suspicious)}): "
              "a macro name followed by digits")
        for entry in suspicious:
            print(f"  {entry}")
    if missing:
        print(f"\nMISSING ({len(missing)}): used but not defined")
        for name in missing:
            print(f"  \\{name}")
    if unsafe:
        print(f"\nUNSAFE VALUES ({len(unsafe)}): an unescaped % &# breaks the PDF")
        for entry in unsafe:
            print(f"  {entry}")
    if dangling:
        print(f"\nDANGLING REFERENCES ({len(dangling)}): these would print ??")
        for entry in dangling:
            print(f"  \\ref{{{entry}}}")

    problems = bool(bad_names or suspicious or missing or unsafe or dangling)
    if not problems:
        print("\nOK: all macro names are letters-only, every macro used is "
              "defined,\nevery value is LaTeX-safe, and every reference resolves.")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tex", default=str(PAPER / "main.tex"),
                    help="manuscript to check; point it at paper/overleaf/main.tex "
                         "to validate the self-contained Overleaf bundle")
    args = ap.parse_args(argv)
    tex_path = Path(args.tex)
    if not tex_path.exists():
        print(f"FAIL: {tex_path} does not exist")
        return 1
    return check(tex_path)


if __name__ == "__main__":
    sys.exit(main())
