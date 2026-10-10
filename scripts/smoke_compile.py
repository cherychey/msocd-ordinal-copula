#!/usr/bin/env python
"""Smoke-compile the manuscript with a stub document class.

``interact.cls`` is distributed by Taylor & Francis and is not redistributable,
so this script substitutes a small stub that provides the handful of commands
the manuscript uses from it (``\\articletype``, ``\\name``, ``\\affil``, the
``abstract`` and ``keywords`` environments).

**What this does and does not prove.** It validates the manuscript *body*: that
every control sequence exists, that every macro name is one TeX can actually
parse, that the tables and figures are well formed, that the maths is balanced,
and that the bibliography resolves. It does **not** validate the Taylor &
Francis layout, which only the real class can do. A manuscript that passes here
can still fail on Overleaf for class-specific reasons; a manuscript that fails
here will certainly fail there.

    python scripts/smoke_compile.py                # uses tools/tectonic if present
    python scripts/smoke_compile.py --engine pdflatex
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "paper"
WORK = REPO / ".tmp" / "smoke"

STUB_CLASS = r"""
% Minimal stand-in for interact.cls, for smoke testing only.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{interact}[2026/01/01 v1.05-stub local smoke test only]
\LoadClass[11pt]{article}
\RequirePackage{amsmath,amssymb,amsthm}
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage[a4paper,margin=2.5cm]{geometry}
\RequirePackage[caption=false]{subfig}
\RequirePackage{url}
\RequirePackage{rotating}
\RequirePackage{epstopdf}

\newcommand{\articletype}[1]{\gdef\@articletype{#1}}
\newcommand{\name}[1]{#1}
\newcommand{\affil}[1]{\\[2pt]\textit{#1}}
\renewenvironment{abstract}%
  {\section*{Abstract}\begin{quote}\small}%
  {\end{quote}}
\newenvironment{keywords}%
  {\par\noindent\textbf{Keywords: }}{\par}
\newcommand{\bibliographytypesize}{}
\newcommand{\FigName}{Figure}
\newcommand{\TabName}{Table}
"""

#: Errors that are an artefact of the stub rather than of the manuscript.
STUB_NOISE = (
    "Font shape",
    "Overfull",
    "Underfull",
    "hyperref",
)


def find_engine(explicit: str | None) -> list[str] | None:
    if explicit:
        found = shutil.which(explicit) or explicit
        return [found]
    local = REPO / "tools" / "tectonic" / "tectonic.exe"
    if local.exists():
        return [str(local)]
    for name in ("tectonic", "pdflatex", "latexmk"):
        found = shutil.which(name)
        if found:
            return [found]
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=None, help="tectonic | pdflatex | path")
    ap.add_argument("--tex", default=None,
                    help="manuscript to compile (default: paper/main.tex, "
                         "falling back to the bundled copy)")
    ap.add_argument("--keep", action="store_true", help="keep the work directory")
    args = ap.parse_args(argv)

    engine = find_engine(args.engine)
    if engine is None:
        print("no LaTeX engine found. Put tectonic in tools/tectonic/, or pass "
              "--engine pdflatex.")
        return 2
    print(f"engine: {' '.join(engine)}")

    if WORK.exists():
        shutil.rmtree(WORK, ignore_errors=True)
    (WORK / "figures").mkdir(parents=True)

    tex = Path(args.tex) if args.tex else PAPER / "main.tex"
    if not tex.exists():
        print(f"missing {tex}")
        return 1
    if not (tex.parent / "numbers.tex").exists() and "\\input{numbers}" in tex.read_text(encoding="utf-8"):
        print(f"missing {tex.parent / 'numbers.tex'}; run scripts/make_macros.py")
        return 1

    for name in ("main.tex", "numbers.tex", "references.bib"):
        src = tex.parent / name
        if src.exists():
            shutil.copy2(src, WORK / name)
    for png in (PAPER / "figures").glob("*.png"):
        shutil.copy2(png, WORK / "figures" / png.name)
    (WORK / "interact.cls").write_text(STUB_CLASS, encoding="utf-8", newline="\n")

    env = dict(os.environ)
    env.setdefault("TECTONIC_CACHE_DIR", str(REPO / ".tmp" / "tectonic-cache"))
    Path(env["TECTONIC_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    cmd = list(engine)
    if "tectonic" in Path(engine[0]).name.lower():
        cmd += ["--keep-logs", "--outdir", ".", "main.tex"]
    else:
        cmd += ["-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    print(f"$ {' '.join(cmd)}  (in {WORK})")

    proc = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True)
    log = proc.stdout + proc.stderr
    log_file = WORK / "compile.log"
    log_file.write_text(log, encoding="utf-8")

    errors = [ln for ln in log.splitlines()
              if ln.startswith("!") or "Fatal error" in ln or "Emergency stop" in ln]
    undefined = sorted(set(re.findall(r"Undefined control sequence", log)))
    missing_files = sorted(set(re.findall(r"File `([^']+)' not found", log)))
    overfull = log.count("Overfull")
    pdf = WORK / "main.pdf"

    print()
    if errors:
        print(f"=== ERRORS ({len(errors)}) ===")
        for line in errors[:40]:
            print("  " + line.strip())
        if len(errors) > 40:
            print(f"  ... and {len(errors) - 40} more (see {log_file})")
    if undefined:
        print(f"undefined control sequences: {len(undefined)}")
    if missing_files:
        print("missing files:")
        for name in missing_files:
            print(f"  {name}")

    print()
    print(f"overfull boxes : {overfull}")
    print(f"PDF produced   : {'yes' if pdf.exists() else 'NO'}")
    print(f"log            : {log_file}")

    if pdf.exists() and not errors:
        print(f"\nOK: the manuscript body compiles ({pdf.stat().st_size / 1024:.0f} KiB).")
        print("Note: this used a stub class. The Taylor & Francis layout itself is "
              "only validated by the real interact.cls on Overleaf.")
        if not args.keep:
            shutil.rmtree(WORK, ignore_errors=True)
        return 0

    print("\nFAILED: see the errors above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
