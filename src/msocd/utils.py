"""Small shared helpers: seeding, timing, JSON I/O and array chunking."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = REPO_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
PAPER_FIG_DIR = REPO_ROOT / "paper" / "figures"
LOGS_DIR = RESULTS_DIR / "logs"


def ensure_dirs() -> None:
    for d in (RAW_DIR, TABLES_DIR, FIGURES_DIR, PAPER_FIG_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #


def set_seed(seed: int) -> np.random.Generator:
    """Seed every RNG we may touch and return a fresh Generator."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #


class Timer:
    """Context manager measuring wall-clock seconds.

    >>> with Timer() as t:
    ...     pass
    >>> t.seconds >= 0
    True
    """

    def __init__(self, label: str = "") -> None:
        self.label = label
        self.seconds = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self._t0
        if self.label:
            print(f"[time] {self.label}: {self.seconds:.2f}s", flush=True)


@contextlib.contextmanager
def timed(label: str) -> Iterator[Timer]:
    t = Timer(label)
    with t:
        yield t


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #


def chunks(n: int, size: int) -> Iterator[slice]:
    """Yield slices covering ``range(n)`` in blocks of at most ``size``."""
    if size <= 0:
        raise ValueError("size must be positive")
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def batch_iter(X: np.ndarray, size: int) -> Iterator[np.ndarray]:
    for sl in chunks(len(X), size):
        yield X[sl]


# --------------------------------------------------------------------------- #
# JSON / CSV output
# --------------------------------------------------------------------------- #


def to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def save_json(obj: Any, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(to_jsonable(obj), fh, indent=2, sort_keys=False)
        fh.write("\n")
    return path


def load_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Environment record (for the reproducibility section of the paper)
# --------------------------------------------------------------------------- #


def _pkg_version(name: str) -> str:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "unknown")
    except Exception:  # pragma: no cover - optional dependency
        return "absent"


def _git_revision() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=REPO_ROOT, capture_output=True, text=True,
                             timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
        # fall back to reading .git/HEAD without the git binary
        head = (REPO_ROOT / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = REPO_ROOT / ".git" / head[5:].strip()
            if ref.exists():
                return ref.read_text(encoding="utf-8").strip()[:7]
        return head[:7]
    except Exception:
        return "unknown"


def environment_info() -> dict:
    """Everything needed to restate the computing environment."""
    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {
            name: _pkg_version(name)
            for name in ("numpy", "scipy", "sklearn", "skimage", "matplotlib",
                         "pandas", "msocd")
        },
        "git_revision": _git_revision(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    return info


def print_environment() -> dict:
    info = environment_info()
    print("=== environment ===")
    for k, v in info.items():
        if k != "packages":
            print(f"  {k:14s} {v}")
    for k, v in info["packages"].items():
        print(f"  pkg {k:12s} {v}")
    return info


def mean_std(x: Iterable[float]) -> tuple[float, float]:
    a = np.asarray(list(x), dtype=float)
    if a.size == 0:
        return float("nan"), float("nan")
    if a.size == 1:
        return float(a[0]), 0.0
    return float(a.mean()), float(a.std(ddof=1))
