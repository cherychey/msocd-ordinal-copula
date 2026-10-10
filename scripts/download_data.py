#!/usr/bin/env python
"""Download MNIST and CIFAR-10 into ``data/raw`` and cache them as ``.npz``.

The script is deliberately dependency-free (standard library only) so that it can
run before the project virtual environment exists.  Every artefact is verified
against a published checksum before it is accepted, and each dataset is tried
against a list of mirrors, so a single unreachable host does not abort the run.

Usage
-----
    python scripts/download_data.py                # both datasets
    python scripts/download_data.py --only mnist
    python scripts/download_data.py --only cifar10 --force

Outputs
-------
    data/raw/mnist/train-images-idx3-ubyte.gz  ... (as downloaded)
    data/raw/mnist.npz                         X uint8 (70000, 28, 28), y uint8
    data/raw/cifar10/cifar-10-batches-py/...   (as extracted)
    data/raw/cifar10.npz                       X uint8 (60000, 32, 32, 3), y uint8
                                               Xte, yte for the test split
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "data" / "raw"

USER_AGENT = "msocd-dataset-fetcher/1.0 (+https://github.com/)"

# --------------------------------------------------------------------------- #
# Mirrors and checksums
# --------------------------------------------------------------------------- #

MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}

MNIST_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "http://yann.lecun.com/exdb/mnist/",
]

# CIFAR-10 python tarball (the canonical "python" version).
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR_TARBALL = "cifar-10-python.tar.gz"
CIFAR_MIRRORS = [
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "https://ossci-datasets.s3.amazonaws.com/cifar10/cifar-10-python.tar.gz",
    "https://huggingface.co/datasets/cvdp/cifar10/resolve/main/cifar-10-python.tar.gz",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, expected_md5: str | None = None,
             retries: int = 2) -> bool:
    """Download ``url`` to ``dest``; verify MD5 when given.  True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_md5 and md5_of(dest) == expected_md5:
        print(f"  [cache] {dest.name} already present and verified")
        return True

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                next_mark = 0
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
                    done += len(block)
                    if total and done >= next_mark:
                        pct = 100.0 * done / total
                        print(f"    {dest.name}: {pct:5.1f}% "
                              f"({done / 2**20:7.1f}/{total / 2**20:.1f} MiB)",
                              flush=True)
                        next_mark += total // 10
            dt = time.time() - t0
            got = md5_of(tmp)
            if expected_md5 and got != expected_md5:
                print(f"  [warn] checksum mismatch from {url}: "
                      f"{got} != {expected_md5}; trying next mirror")
                tmp.unlink(missing_ok=True)
                continue
            shutil.move(str(tmp), str(dest))
            print(f"  [ok]   {dest.name} ({dest.stat().st_size / 2**20:.1f} MiB "
                  f"in {dt:.1f}s)")
            return True
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                TimeoutError) as exc:  # noqa: PERF203
            print(f"  [fail] attempt {attempt} on {url}: "
                  f"{type(exc).__name__}: {exc}")
            tmp.unlink(missing_ok=True)
    return False


def fetch_with_mirrors(mirrors: list[str], filename: str, dest: Path,
                       expected_md5: str | None) -> bool:
    for base in mirrors:
        url = base + filename if base.endswith("/") else base
        if download(url, dest, expected_md5):
            return True
    return False


#: Members of the CIFAR-10 python archive, used to verify a completed extraction.
CIFAR_MEMBERS = ("batches.meta",) + tuple(
    f"data_batch_{i}" for i in range(1, 6)) + ("test_batch",)


def safe_extract(tarball: Path, dest: Path, attempts: int = 6) -> None:
    """Extract a tarball member by member, retrying transient write failures.

    Restrictive sandboxes (and some real-time virus scanners) intermittently
    refuse a write into a directory that was created moments earlier, which
    aborts ``TarFile.extractall`` halfway through.  Extracting one member at a
    time and retrying keeps the operation idempotent and makes progress on every
    pass without re-downloading anything.
    """
    dest = dest.resolve()
    with tarfile.open(tarball, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest)):
                raise RuntimeError(f"unsafe path in archive: {member.name}")
        for member in members:
            if member.isdir():
                (dest / member.name).mkdir(parents=True, exist_ok=True)
                continue
            target = dest / member.name
            if target.exists() and target.stat().st_size == member.size:
                continue  # already extracted by an earlier pass
            last: Exception | None = None
            for attempt in range(attempts):
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        break
                    with target.open("wb") as out:
                        shutil.copyfileobj(extracted, out, length=1 << 20)
                    break
                except (PermissionError, OSError) as exc:
                    last = exc
                    print(f"  [retry {attempt + 1}/{attempts}] {member.name}: "
                          f"{type(exc).__name__}: {exc}")
                    time.sleep(0.5 * (attempt + 1))
            else:
                raise RuntimeError(
                    f"could not extract {member.name} after {attempts} attempts"
                ) from last


def verify_extraction(extracted: Path) -> None:
    """Fail loudly unless every expected CIFAR-10 batch file is present."""
    for name in CIFAR_MEMBERS:
        path = extracted / name
        if not path.exists():
            raise RuntimeError(f"archive member missing after extraction: {name}")
        if path.stat().st_size == 0:
            raise RuntimeError(f"archive member is empty after extraction: {name}")


def extraction_complete(extracted: Path) -> bool:
    """True only when every expected member is present and non-empty."""
    if not extracted.is_dir():
        return False
    return all((extracted / name).is_file() and (extracted / name).stat().st_size > 0
               for name in CIFAR_MEMBERS)


# --------------------------------------------------------------------------- #
# MNIST
# --------------------------------------------------------------------------- #


def _read_idx(path_gz: Path) -> "object":
    import gzip
    import numpy as np

    with gzip.open(path_gz, "rb") as fh:
        magic = int.from_bytes(fh.read(4), "big")
        ndim = magic & 0xFF
        dims = [int.from_bytes(fh.read(4), "big") for _ in range(ndim)]
        buf = fh.read()
    dtype = np.uint8 if magic >> 8 == 0x08 else np.dtype(">u4")
    return np.frombuffer(buf, dtype=dtype).reshape(dims)


def prepare_mnist(force: bool = False) -> bool:
    import numpy as np

    out = RAW / "mnist.npz"
    if out.exists() and not force:
        print(f"[mnist] cache already built: {out}")
        return True

    d = RAW / "mnist"
    print("[mnist] downloading 4 idx files ...")
    ok = True
    for name, checksum in MNIST_FILES.items():
        if not fetch_with_mirrors(MNIST_MIRRORS, name, d / name, checksum):
            print(f"[mnist] FAILED to obtain {name}")
            ok = False
    if not ok:
        return False

    print("[mnist] decoding idx files ...")
    Xtr = _read_idx(d / "train-images-idx3-ubyte.gz")
    ytr = _read_idx(d / "train-labels-idx1-ubyte.gz")
    Xte = _read_idx(d / "t10k-images-idx3-ubyte.gz")
    yte = _read_idx(d / "t10k-labels-idx1-ubyte.gz")
    assert Xtr.shape == (60000, 28, 28), Xtr.shape
    assert Xte.shape == (10000, 28, 28), Xte.shape
    assert ytr.shape == (60000,) and yte.shape == (10000,)

    # Fit the canonical 70k benchmark split: train first, then test.
    X = np.concatenate([Xtr, Xte], axis=0)
    y = np.concatenate([ytr, yte], axis=0).astype(np.uint8)
    np.savez_compressed(out, X=X, y=y, Xte=Xte, yte=yte)
    print(f"[mnist] wrote {out}  X={X.shape} y={y.shape} "
          f"({out.stat().st_size / 2**20:.1f} MiB)")
    return True


# --------------------------------------------------------------------------- #
# CIFAR-10
# --------------------------------------------------------------------------- #


def prepare_cifar10(force: bool = False) -> bool:
    import pickle

    import numpy as np

    out = RAW / "cifar10.npz"
    if out.exists() and not force:
        print(f"[cifar10] cache already built: {out}")
        return True

    d = RAW / "cifar10"
    tarball = d / CIFAR_TARBALL
    print("[cifar10] downloading tarball (about 163 MiB) ...")
    if not fetch_with_mirrors(CIFAR_MIRRORS, CIFAR_TARBALL, tarball, CIFAR_MD5):
        print("[cifar10] FAILED to obtain tarball from any mirror")
        return False

    extracted = d / "cifar-10-batches-py"
    if force and extracted.exists():
        shutil.rmtree(extracted, ignore_errors=True)

    def decode(raw: bytes):
        # The distributed pickles were written by Python 2, so the dictionary
        # keys are byte strings and must be decoded as such.
        batch = pickle.loads(raw, encoding="bytes")
        X = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        y = np.asarray(batch[b"labels"], dtype=np.uint8)
        return X, y

    def load_from_disk(name: str):
        with (extracted / name).open("rb") as fh:
            return decode(fh.read())

    def load_from_tarball(name: str):
        with tarfile.open(tarball, "r:gz") as tf:
            member = tf.getmember(f"cifar-10-batches-py/{name}")
            handle = tf.extractfile(member)
            if handle is None:
                raise RuntimeError(f"{name} is not a regular file in the archive")
            return decode(handle.read())

    # Prefer the extracted copy, but fall back to reading the members straight
    # out of the tarball.  Some sandboxes leave an extracted directory with an
    # ACL that denies even os.listdir, so on-disk extraction is best-effort.
    load_batch = None
    if not extraction_complete(extracted):
        print("[cifar10] extracting ...")
        try:
            safe_extract(tarball, d)
            verify_extraction(extracted)
            print(f"[cifar10] extracted {len(list(extracted.iterdir()))} files")
        except Exception as exc:  # noqa: BLE001 - any failure falls back to streaming
            print(f"[cifar10] on-disk extraction unavailable "
                  f"({type(exc).__name__}: {exc})")
    if extraction_complete(extracted):
        try:
            list(extracted.iterdir())  # a broken ACL shows up here first
            load_batch = load_from_disk
        except Exception as exc:  # noqa: BLE001
            print(f"[cifar10] extracted copy is unreadable "
                  f"({type(exc).__name__}: {exc})")
            load_batch = None
    if load_batch is None:
        print("[cifar10] reading the five batches directly from the tarball")
        load_batch = load_from_tarball

    xs, ys = [], []
    for i in range(1, 6):
        X, y = load_batch(f"data_batch_{i}")
        xs.append(X)
        ys.append(y)
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    Xte, yte = load_batch("test_batch")

    assert X.shape == (50000, 32, 32, 3), X.shape
    assert Xte.shape == (10000, 32, 32, 3), Xte.shape
    np.savez_compressed(out, X=X, y=y, Xte=Xte, yte=yte)
    print(f"[cifar10] wrote {out}  X={X.shape} y={y.shape} "
          f"({out.stat().st_size / 2**20:.1f} MiB)")
    return True


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["mnist", "cifar10"], default=None,
                    help="restrict to one dataset")
    ap.add_argument("--force", action="store_true",
                    help="rebuild caches even if they exist")
    args = ap.parse_args(argv)

    RAW.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.only in (None, "mnist"):
        results["mnist"] = prepare_mnist(args.force)
    if args.only in (None, "cifar10"):
        results["cifar10"] = prepare_cifar10(args.force)

    print("\n=== summary ===")
    for k, v in results.items():
        print(f"  {k:10s} {'OK' if v else 'FAILED'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
