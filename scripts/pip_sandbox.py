"""Run pip with a temp-directory implementation the DSH file sandbox accepts.

``tempfile.mkdtemp`` creates its directory with mode ``0o700`` and later calls
``os.chmod`` during cleanup.  Under the harness file sandbox those two operations
are denied, so pip dies with ``PermissionError`` while unpacking its very first
wheel.  This shim replaces ``mkdtemp`` with an equivalent that uses a plain
``os.makedirs`` (default mode) and points every temp variable at a directory
inside the workspace.  Nothing else about pip changes.

Usage
-----
    python scripts/pip_sandbox.py <temp-dir> install --target <dir> <packages...>
"""

from __future__ import annotations

import os
import sys
import tempfile

if len(sys.argv) < 3:
    print(__doc__)
    raise SystemExit(2)

TMP = os.path.abspath(sys.argv[1])
os.makedirs(TMP, exist_ok=True)
for var in ("TEMP", "TMP", "TMPDIR"):
    os.environ[var] = TMP

_names = tempfile._get_candidate_names()  # noqa: SLF001 - documented private helper


def mkdtemp(suffix: str | None = None, prefix: str | None = None,
            dir: str | None = None, **_kwargs: object) -> str:
    base = os.path.abspath(dir or TMP)
    os.makedirs(base, exist_ok=True)
    for _ in range(10_000):
        candidate = os.path.join(base, f"{prefix or ''}{next(_names)}{suffix or ''}")
        try:
            os.makedirs(candidate)  # default mode, unlike tempfile's 0o700
        except FileExistsError:
            continue
        return candidate
    raise FileNotFoundError(f"unable to create a temporary directory in {base}")


def mkstemp(suffix: str | None = None, prefix: str | None = None,
            dir: str | None = None, text: bool = False, **_kwargs: object):
    base = os.path.abspath(dir or TMP)
    os.makedirs(base, exist_ok=True)
    for _ in range(10_000):
        candidate = os.path.join(base, f"{prefix or ''}{next(_names)}{suffix or ''}")
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_RDWR)
        except FileExistsError:
            continue
        if text:
            return fd, candidate
        return fd, candidate
    raise FileNotFoundError(f"unable to create a temporary file in {base}")


tempfile.mkdtemp = mkdtemp  # type: ignore[assignment]
tempfile.mkstemp = mkstemp  # type: ignore[assignment]
tempfile._get_default_tempdir = lambda: TMP  # noqa: SLF001

from pip._internal.cli.main import main as pip_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(pip_main(sys.argv[2:]))
