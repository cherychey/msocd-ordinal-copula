#!/usr/bin/env python
"""Execute the notebooks in ``notebooks/`` headlessly and report the outcome.

This is the check that keeps the notebooks honest: prose and code in a notebook
rot silently, and a cell that raises is invisible until a reader runs it.

    python scripts/run_notebooks.py              # full run
    python scripts/run_notebooks.py --quick      # small samples, ~2 minutes
    python scripts/run_notebooks.py --only 01_tour_deskriptor

Jupyter's configuration, data and runtime directories are redirected into
``<repo>/.jupyter`` so that running this never touches the user's global Jupyter
setup, and so that it works on machines where the home directory is not writable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO / "notebooks"
JUPYTER_HOME = REPO / ".jupyter"

#: Values used by --quick, to keep a smoke test to a couple of minutes.
QUICK_ENV = {
    "MSOCD_NB_REPS": "3",
    "MSOCD_NB_N": "600",
    "MSOCD_NB_DATASET": "mnist",
    "MSOCD_NB_SUBSET": "1500",
    "MSOCD_NB_NSTAB": "1000",
    "MSOCD_NB_NPAIRS": "3",
}


def configure_jupyter() -> None:
    """Point every Jupyter directory at a writable location inside the repo."""
    paths = {
        "JUPYTER_CONFIG_DIR": JUPYTER_HOME / "config",
        "JUPYTER_DATA_DIR": JUPYTER_HOME / "data",
        "JUPYTER_RUNTIME_DIR": JUPYTER_HOME / "runtime",
        "IPYTHONDIR": JUPYTER_HOME / "ipython",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    for var, path in paths.items():
        os.environ.setdefault(var, str(path))

    # Make the interpreter running this script the notebook kernel, so that the
    # notebooks see the same packages.  Registered under the project venv, which
    # jupyter_client discovers through sys.prefix.
    spec_dir = Path(sys.prefix) / "share" / "jupyter" / "kernels" / "python3"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (msocd)",
        "language": "python",
    }
    spec_file = spec_dir / "kernel.json"
    if not spec_file.exists() or json.loads(spec_file.read_text(encoding="utf-8")) != spec:
        spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    os.environ.setdefault("JUPYTER_PATH", str(Path(sys.prefix) / "share" / "jupyter"))


def execute(path: Path, timeout: int, allow_errors: bool = False) -> tuple[bool, float, str]:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        allow_errors=allow_errors,
        resources={"metadata": {"path": str(path.parent)}},
        record_timing=False,
    )
    started = time.perf_counter()
    try:
        client.execute()
        return True, time.perf_counter() - started, ""
    except Exception as exc:  # noqa: BLE001 - report whatever the kernel raised
        detail = f"{type(exc).__name__}: {exc}"
        for line in reversed(str(exc).splitlines()):
            if line.strip():
                detail = line.strip()
                break
        return False, time.perf_counter() - started, detail


def execute_in_process(path: Path) -> tuple[bool, float, str]:
    """Run a notebook's code cells in this interpreter, without a kernel.

    Some sandboxes refuse to launch a kernel process at all (the failure is an
    ``OSError`` while creating the subprocess, before any cell runs).  This
    fallback executes the concatenated code cells in one namespace, which is what
    *Run All* does, and is enough to catch a cell that raises.  IPython magics and
    shell escapes are stripped; none of these notebooks use them.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import nbformat

    nb = nbformat.read(path, as_version=4)
    chunks: list[str] = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        kept = [line for line in cell.source.splitlines()
                if not line.lstrip().startswith(("%", "!"))]
        chunks.append("\n".join(kept))

    namespace: dict = {"__name__": "__main__"}
    original_show = plt.show
    plt.show = lambda *a, **k: None          # no display in a headless run
    cwd = Path.cwd()
    started = time.perf_counter()
    try:
        os.chdir(path.parent)                # as VS Code does for a notebook
        exec(compile("\n\n".join(chunks), str(path), "exec"), namespace)
        return True, time.perf_counter() - started, ""
    except Exception as exc:  # noqa: BLE001
        import traceback
        detail = f"{type(exc).__name__}: {exc}"
        tb = traceback.format_exc().splitlines()
        for line in reversed(tb):
            if line.strip() and "line" in line:
                detail += " | " + line.strip()
                break
        return False, time.perf_counter() - started, detail
    finally:
        plt.show = original_show
        os.chdir(cwd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None,
                    help="notebook stems to run (default: all, in order)")
    ap.add_argument("--timeout", type=int, default=5400,
                    help="per-cell timeout in seconds")
    ap.add_argument("--quick", action="store_true",
                    help="override the sample sizes for a fast smoke test")
    ap.add_argument("--in-process", action="store_true",
                    help="run the code cells in this interpreter instead of a "
                         "kernel (fallback for sandboxes that block subprocesses)")
    ap.add_argument("--clean", action="store_true",
                    help="remove the .jupyter scratch directory first")
    args = ap.parse_args(argv)

    if args.clean and JUPYTER_HOME.exists():
        shutil.rmtree(JUPYTER_HOME, ignore_errors=True)
    if not args.in_process:
        configure_jupyter()
    if args.quick:
        os.environ.update(QUICK_ENV)
        print("quick mode:", ", ".join(f"{k}={v}" for k, v in QUICK_ENV.items()))

    stems = args.only or sorted(p.stem for p in NOTEBOOK_DIR.glob("*.ipynb"))
    if not stems:
        print(f"no notebooks found in {NOTEBOOK_DIR}; run scripts/build_notebooks.py")
        return 1

    # Make `import msocd` work for the in-process fallback.
    src = str(REPO / "src")
    if src not in sys.path:
        sys.path.insert(0, src)

    results: list[tuple[str, bool, float, str]] = []
    for stem in stems:
        path = NOTEBOOK_DIR / f"{stem}.ipynb"
        if not path.exists():
            print(f"[skip] {stem}: not found")
            results.append((stem, False, 0.0, "notebook missing"))
            continue
        print(f"[run ] {stem} ...", flush=True)
        if args.in_process:
            ok, seconds, detail = execute_in_process(path)
        else:
            ok, seconds, detail = execute(path, args.timeout)
        mark = "ok  " if ok else "FAIL"
        print(f"[{mark}] {stem}  ({seconds:.1f}s)" + (f"  {detail}" if detail else ""),
              flush=True)
        results.append((stem, ok, seconds, detail))

    print("\n=== summary ===")
    width = max(len(s) for s, *_ in results) + 2
    for stem, ok, seconds, detail in results:
        print(f"  {'ok  ' if ok else 'FAIL'} {stem:<{width}} {seconds:7.1f}s  {detail}")
    failed = [s for s, ok, *_ in results if not ok]
    total = sum(s for _, _, s, _ in results)
    print(f"\n{len(results) - len(failed)}/{len(results)} notebooks executed "
          f"({total:.0f}s total)")
    if failed:
        print(f"failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
