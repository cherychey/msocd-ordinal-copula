#!/usr/bin/env python
"""Build a self-contained LaTeX upload folder for Overleaf or a journal portal.

``main.tex`` normally pulls its numbers from ``numbers.tex`` with
``\\input{numbers}``.  That is the right design locally --- one generated file
feeds the prose, the tables and the code --- but it means a project uploaded
without ``numbers.tex`` stops at ``LaTeX Error: File `numbers.tex' not found``.

This script produces a folder that cannot fail that way:

    paper/overleaf/
        main.tex          main.tex with numbers.tex inlined
        references.bib
        figures/*.png
        CARA_UPLOAD.md

and a zip of it at ``paper/overleaf.zip``.  The manuscript uses the standard
``article`` class, so no publisher class file is required.

    python scripts/bundle_paper.py
    python scripts/bundle_paper.py --no-zip
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "paper"
OUT = PAPER / "overleaf"
ZIP = PAPER / "overleaf.zip"

INLINE_BANNER = r"""% ---------------------------------------------------------------------------
% numbers.tex is INLINED below by scripts/bundle_paper.py.
% Do not edit these macros here: edit results/tables/*.csv, rerun
%   python scripts/make_macros.py && python scripts/bundle_paper.py
% ---------------------------------------------------------------------------
"""

UPLOAD_MD = """# Cara mengunggah ke Overleaf

Folder ini sudah lengkap dan kompilasinya tidak memerlukan kelas jurnal
khusus: naskah memakai kelas `article` standar.

## Langkah

1. Di Overleaf: **New Project -> Upload Project**, lalu unggah
   `overleaf.zip` (atau seluruh isi folder ini).
2. Pastikan **Main document** proyek adalah `main.tex`.
3. Compiler: **pdfLaTeX**.
4. Compile. Karena daftar pustaka memakai `apacite`, butuh beberapa lintasan:
   jalankan **Recompile** dua sampai tiga kali, atau pasang `latexmk`.

## Isi folder

| Berkas | Keterangan |
|---|---|
| `main.tex` | naskah lengkap; seluruh angka sudah tertanam di dalamnya |
| `references.bib` | daftar pustaka, dikompilasi dengan `apacite` |
| `figures/` | gambar yang dirujuk naskah |
| `supplement.tex` | suplemen; kompilasi terpisah |

## Catatan

`main.tex` di folder ini adalah hasil salin-tempel dari `paper/main.tex`
ditambah isi `paper/numbers.tex`. Berkas aslinya tetap memakai
`\\input{numbers}`, yang lebih mudah dipelihara. Setelah menjalankan ulang
`scripts/make_macros.py`, jalankan `scripts/bundle_paper.py` lagi agar angka di
bundel ikut diperbarui.

Berkas yang tidak boleh diubah di sini: apa pun yang berada di dalam
`figures/`, dan blok makro di awal `main.tex`.
"""


def inline_numbers(main_tex: str, numbers_tex: str) -> str:
    """Replace ``\\input{numbers}`` with the body of numbers.tex."""
    body = "\n".join(
        line for line in numbers_tex.splitlines()
        if not line.startswith("% GENERATED FILE")
        and not line.startswith("% Produced by")
        and not line.startswith("% Every numeric claim")
        and not line.startswith("% ---")
    ).strip("\n")
    replacement = INLINE_BANNER + body + "\n"
    new, count = re.subn(r"\\input\{numbers\}", lambda _m: replacement, main_tex)
    if count != 1:
        raise SystemExit(
            f"expected exactly one \\input{{numbers}} in main.tex, found {count}. "
            "If it has already been inlined, restore it from git first."
        )
    return new


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-zip", action="store_true", help="skip the zip archive")
    args = ap.parse_args(argv)

    main_path = PAPER / "main.tex"
    numbers_path = PAPER / "numbers.tex"
    bib_path = PAPER / "references.bib"
    fig_dir = PAPER / "figures"

    for required in (main_path, numbers_path, bib_path):
        if not required.exists():
            print(f"missing {required}; run scripts/make_macros.py first")
            return 1
    if not fig_dir.is_dir() or not any(fig_dir.glob("*.png")):
        print(f"missing figures in {fig_dir}; run scripts/make_figures.py first")
        return 1

    main_tex = main_path.read_text(encoding="utf-8")
    numbers_tex = numbers_path.read_text(encoding="utf-8")
    bundled = inline_numbers(main_tex, numbers_tex)

    if OUT.exists():
        shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "figures").mkdir(parents=True)

    (OUT / "main.tex").write_text(bundled, encoding="utf-8", newline="\n")
    shutil.copy2(bib_path, OUT / "references.bib")

    # The supplementary material is a separate, standalone article-class document.
    # Its macros are inlined the same way, so it does not need numbers.tex either.
    supp_path = PAPER / "supplement.tex"
    if supp_path.exists():
        supp = supp_path.read_text(encoding="utf-8")
        if "\\input{numbers}" in supp:
            supp = inline_numbers(supp, numbers_tex)
        (OUT / "supplement.tex").write_text(supp, encoding="utf-8", newline="\n")

    # Copy only the figures actually included: results/figures also holds plots
    # that never reach the PDF, and shipping them would bloat the zip.  Both
    # documents are scanned, because the supplement now owns two of the figures.
    sources = bundled + (supp if "supp" in dir() else "")
    wanted = sorted({m.group(1) for m in
                     re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",
                                 sources)})
    missing: list[str] = []
    figures: list[Path] = []
    for rel in wanted:
        src = PAPER / rel
        if not src.exists():
            missing.append(rel)
            continue
        dest = OUT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        figures.append(src)
    if missing:
        print("PERINGATAN: gambar yang dirujuk tidak ditemukan:")
        for rel in missing:
            print(f"  {rel}")
        return 1

    (OUT / "CARA_UPLOAD.md").write_text(UPLOAD_MD, encoding="utf-8", newline="\n")

    macros = len(re.findall(r"\\newcommand\{\\", bundled))
    print(f"wrote {OUT}")
    print(f"  main.tex         {len(bundled) / 1024:.1f} KiB "
          f"({macros} macro tertanam, \\input{{numbers}} dihapus)")
    print(f"  references.bib   {bib_path.stat().st_size / 1024:.1f} KiB")
    if (OUT / "supplement.tex").exists():
        print(f"  supplement.tex   {(OUT / 'supplement.tex').stat().st_size / 1024:.1f} KiB "
              "(compile separately)")
    print(f"  figures/         {len(figures)} berkas (hanya yang dirujuk naskah)")
    print(f"  CARA_UPLOAD.md")

    if not args.no_zip:
        with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(OUT.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(OUT))
        print(f"\nwrote {ZIP}  ({ZIP.stat().st_size / 1024:.0f} KiB)")
        print("unggah berkas zip ini ke Overleaf; tidak diperlukan berkas kelas tambahan")

    print("\ncatatan: naskah memakai kelas article standar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
