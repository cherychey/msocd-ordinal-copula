#!/usr/bin/env python
"""Build the Jupyter notebooks in ``notebooks/``.

The notebooks are generated from this file rather than edited by hand, so that
the prose, the imports and the API calls cannot drift apart, and so that a change
to the package shows up as a diff in one place.

    python scripts/build_notebooks.py            # write notebooks/
    python scripts/build_notebooks.py --check    # only report what would change
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO / "notebooks"


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


# --------------------------------------------------------------------------- #
# Shared preamble: every notebook starts by locating the repository.
# --------------------------------------------------------------------------- #

PREAMBLE = r"""
# --- Bootstrap: temukan root repo, lalu tambahkan src/ dan experiments/ -------
import pathlib
import sys

REPO = pathlib.Path.cwd().resolve()
while REPO != REPO.parent and not (REPO / "src" / "msocd").exists():
    REPO = REPO.parent
assert (REPO / "src" / "msocd").exists(), (
    "Jalankan notebook ini dari dalam folder MSOCD-Ordinal-Copula-Descriptor, "
    "atau dari subfolder notebooks/ di dalamnya."
)
for _extra in ("src", "experiments"):
    _p = str(REPO / _extra)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("repo    :", REPO)
print("python  :", sys.version.split()[0])
print("numpy   :", np.__version__)
"""


SETUP_MD = """
# 00 — Persiapan dan data

Notebook ini memeriksa lingkungan, memastikan struktur repositori lengkap, dan
menyiapkan tiga dataset (sintetik, `digits`, MNIST, CIFAR-10) untuk notebook
berikutnya.

## Menjalankan di Visual Studio Code

1. Buka **folder** `MSOCD-Ordinal-Copula-Descriptor` di VS Code
   (`File > Open Folder...`), bukan berkas notebooknya saja.
2. Pasang ekstensi **Jupyter** (Microsoft) bila belum ada.
3. Klik pemilih kernel di kanan atas notebook, pilih
   **`.venv\\Scripts\\python.exe`**. Jika tidak muncul, jalankan
   `Python: Select Interpreter` dari command palette lalu pilih venv tersebut.
   VS Code menemukan venv secara otomatis karena `ipykernel` sudah terpasang di
   dalamnya.
4. Jalankan sel dari atas ke bawah (`Shift+Enter`), atau
   **Run All** dari toolbar.

Bila venv belum ada:

```bash
python -m venv .venv
.venv\\Scripts\\activate            # Windows
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
```

Semua notebook memakai ukuran sampel kecil secara bawaan agar selesai dalam
hitungan menit. Setiap notebook punya sel "skala penuh" di bagian akhir yang
menunjukkan cara memperbesar.
"""


# --------------------------------------------------------------------------- #
# 00 -- setup and data
# --------------------------------------------------------------------------- #


def nb_setup():
    return new_notebook(cells=[
        md(SETUP_MD),
        code(PREAMBLE),
        md("""
## 1. Versi paket

Angka-angka di naskah dihasilkan dengan versi yang tercatat di
`results/tables/*.meta.json`. Jalankan sel berikut untuk melihat versi Anda.
"""),
        code(r"""
from msocd.utils import environment_info

info = environment_info()
print(f"{'python':10s} {info['python']}")
print(f"{'platform':10s} {info['platform']}")
print(f"{'cpu_count':10s} {info['cpu_count']}")
for name, version in info["packages"].items():
    print(f"{name:10s} {version}")
"""),
        md("""
## 2. Struktur repositori

Hanya berkas yang wajib ada yang diperiksa. `data/`, `.venv/` dan `tools/`
sengaja tidak ikut di-commit (lihat `.gitignore`).
"""),
        code(r"""
wajib = [
    "src/msocd/descriptors.py",
    "src/msocd/theory.py",
    "src/msocd/clustering.py",
    "experiments/run_grid.py",
    "scripts/download_data.py",
    "scripts/make_macros.py",
    "tests/test_descriptors.py",
    "paper/main.tex",
]
for rel in wajib:
    ada = (REPO / rel).exists()
    print(("OK   " if ada else "HILANG ") + rel)

tabel = sorted((REPO / "results" / "tables").glob("*.csv"))
print(f"\ntabel hasil yang tersedia: {len(tabel)}")
for p in tabel:
    print("  ", p.name)
"""),
        md("""
## 3. Dataset

MNIST dan CIFAR-10 **tidak** disertakan di repositori. Keduanya diunduh dari
sumber aslinya oleh `scripts/download_data.py`, yang memverifikasi checksum MD5
sebelum dipakai.

Unduhan totalnya sekitar 175 MB dan hanya perlu sekali. Ubah `UNDUH = True` pada
sel berikut bila `data/raw/` masih kosong.
"""),
        code(r"""
UNDUH = False        # <-- ubah menjadi True untuk mengunduh MNIST + CIFAR-10

import importlib.util

spec = importlib.util.spec_from_file_location(
    "download_data", REPO / "scripts" / "download_data.py")
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)

if UNDUH:
    ok_mnist = download_data.prepare_mnist()
    ok_cifar = download_data.prepare_cifar10()
    print("mnist:", ok_mnist, "| cifar10:", ok_cifar)
else:
    for nama in ("mnist.npz", "cifar10.npz"):
        p = REPO / "data" / "raw" / nama
        print(f"{nama:14s} {'ada' if p.exists() else 'BELUM ADA'}"
              + (f"  ({p.stat().st_size / 2**20:.1f} MiB)" if p.exists() else ""))
"""),
        md("""
## 4. Dataset kecil: `digits`

1797 citra tulisan tangan 8×8, sepuluh kelas. Selalu tersedia (berasal dari
scikit-learn) sehingga seluruh alur dapat diuji tanpa mengunduh apa pun.
"""),
        code(r"""
from msocd.datasets import load_digits_small

digits = load_digits_small()
print(digits.summary())

fig, axes = plt.subplots(2, 10, figsize=(10, 2.2))
for k in range(10):
    idx = np.flatnonzero(digits.y == k)[:2]
    for r in range(2):
        axes[r, k].imshow(digits.X[idx[r]], cmap="gray", vmin=0, vmax=255)
        axes[r, k].set_xticks([]); axes[r, k].set_yticks([]); axes[r, k].grid(False)
        if r == 0:
            axes[r, k].set_title(str(k), fontsize=9)
fig.suptitle("digits: dua contoh per kelas", y=1.02)
plt.tight_layout(); plt.show()
"""),
        md("""
## 5. Dataset besar

Baris berikut memuat MNIST dan CIFAR-10 bila sudah terunduh. Pada notebook ini
hanya beberapa citra yang ditampilkan; notebook 05 menjalankan klastering pada
seluruh 70.000 dan 60.000 citra.
"""),
        code(r"""
from msocd.datasets import load_cifar10, load_mnist

besar = {}
try:
    besar["mnist"] = load_mnist()
except FileNotFoundError as exc:
    print("[lewati] MNIST:", exc)

try:
    besar["cifar10"] = load_cifar10()
except FileNotFoundError as exc:
    print("[lewati] CIFAR-10:", exc)

for nama, ds in besar.items():
    print(ds.summary())
    print("  sebaran kelas:", np.bincount(ds.y).tolist())
"""),
        code(r"""
if "mnist" in besar:
    X = besar["mnist"].X[:8]
    fig, axes = plt.subplots(1, 8, figsize=(9, 1.4))
    for ax, img in zip(axes, X):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("MNIST", y=1.05); plt.show()

if "cifar10" in besar:
    X = besar["cifar10"].X[:8]
    fig, axes = plt.subplots(1, 8, figsize=(9, 1.4))
    for ax, img in zip(axes, X):
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("CIFAR-10", y=1.05); plt.show()
"""),
        md("""
## 6. Dataset sintetik

Studi simulasi memakai tekstur acak dengan tanda spektral yang diketahui: enam
kelas, masing-masing ditentukan oleh frekuensi spasial dan orientasi dominan.
Karena partisi sebenarnya diketahui, akurasi dapat dihitung terhadap kebenaran.
"""),
        code(r"""
from msocd.datasets import SYNTHETIC_CLASSES, SYNTHETIC_CLASS_LABELS, synthetic_textures

N_CONTOH = 6
X_syn, y_syn, latent = synthetic_textures(n_per_class=N_CONTOH, size=32, sigma=0.15, seed=0)
print("X", X_syn.shape, X_syn.dtype, "| kelas:", SYNTHETIC_CLASSES)

fig, axes = plt.subplots(6, N_CONTOH, figsize=(1.05 * N_CONTOH, 6.6))
for k in range(6):
    contoh = X_syn[y_syn == k]
    for j in range(N_CONTOH):
        ax = axes[k, j]
        ax.imshow(contoh[j], cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        if j == 0:
            ax.set_ylabel(SYNTHETIC_CLASS_LABELS[k], fontsize=7, rotation=0,
                          ha="right", va="center")
fig.suptitle("Kelas tekstur sintetik", y=0.92); plt.show()
print("\nbidang laten disimpan agar kuantisasi 8-bit dapat dipisahkan dari peta nada")
print("latent:", latent.shape, "rentang", float(latent.min()), "-", float(latent.max()))
"""),
        md("""
---
**Selanjutnya:** `01_tour_deskriptor.ipynb` membedah deskriptor MSOCD itu sendiri.
"""),
    ])


# --------------------------------------------------------------------------- #
# 01 -- descriptor tour
# --------------------------------------------------------------------------- #


def nb_descriptor():
    return new_notebook(cells=[
        md("""
# 01 — Bedah deskriptor MSOCD

Notebook ini memperlihatkan apa yang sebenarnya dihitung oleh
*Multi-Scale Ordinal–Correlation Descriptor*: tiga blok ordinal, piramida spasial,
dan mengapa invariansinya eksak.
"""),
        code(PREAMBLE),
        md("""
## 1. Bangun deskriptor

Bawaan: tiga skala diadik (1, 2, 4) dan piramida spasial (1, 2, 4). Untuk
`digits` yang hanya 8×8, skala 4 tidak muat sehingga otomatis dipangkas.
"""),
        code(r"""
from msocd import MSOCD
from msocd.descriptors import BLOCK_CODES, RING_OFFSETS, pyramid_cells
from msocd.datasets import load_digits_small, load_mnist

try:
    ds = load_mnist()
    X = ds.X[:400]
    nama_ds = "MNIST"
except FileNotFoundError:
    ds = load_digits_small()
    X = ds.X
    nama_ds = "digits"
print("dataset:", nama_ds, X.shape)

desc = MSOCD(n_scales=3, pyramid_levels=(1, 2, 4))
Z = desc.fit_transform(X)
print()
for k, v in desc.describe().items():
    print(f"{k:32s} {v}")
print("\nZ:", Z.shape, "| n_features_:", desc.n_features_)
"""),
        md("""
## 2. Tata letak koordinat

Setiap sel piramida menyumbang 24 koordinat pola blok dan 9 koordinat
*exceedance*. Korelasi peringkat (8) dan entropi permutasi (1) ditambahkan sekali
per skala, bukan per sel.
"""),
        code(r"""
nama = desc.get_feature_names_out()
print("jumlah koordinat:", len(nama))
print("pertama :", nama[:3])
print("terakhir:", nama[-3:])

dari_blok = sum(n.startswith("bop") for n in nama)
dari_exc = sum(n.startswith("exc") for n in nama)
dari_rac = sum(n.startswith("rac") for n in nama)
dari_ent = sum(n.startswith("ent") for n in nama)
print(f"\nbop={dari_blok}  exc={dari_exc}  rac={dari_rac}  ent={dari_ent}")

per_skala = {}
for s, cells in zip(desc.strides_, desc.layout_):
    per_skala[s] = len(cells)
print("sel piramida per skala:", per_skala)
"""),
        md("""
## 3. Tiga blok untuk satu citra

Ambil satu citra dan hitung ketiga blok secara langsung, tanpa membungkusnya
dalam kelas `MSOCD`.
"""),
        code(r"""
from msocd.descriptors import (block_ordinal_histograms, exceedance_histograms,
                               pattern_entropy, rank_autocorrelations)

img = X[0:1].astype(np.float64)
bop = block_ordinal_histograms(img)[0]          # 24 pola
exc = exceedance_histograms(img)[0]             # 9 hitungan
rac = rank_autocorrelations(img)[0]             # 8 pergeseran

fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))

axes[0].bar(range(24), bop, color="#0072B2")
axes[0].set_title(f"blok ordinal (bop)\nentropi = {pattern_entropy(bop[None])[0]:.3f}")
axes[0].set_xlabel("indeks pola permutasi"); axes[0].set_ylabel("probabilitas")

axes[1].bar(range(9), exc, color="#009E73")
axes[1].set_title("profil exceedance (exc)\njumlah tetangga > pusat")
axes[1].set_xlabel("k = 0..8")

pos = {u: i for i, u in enumerate(RING_OFFSETS)}
grid = np.full((3, 3), np.nan)
for (dy, dx), v in zip(RING_OFFSETS, rac):
    grid[dy + 1, dx + 1] = v
im = axes[2].imshow(grid, cmap="RdBu_r", vmin=-1, vmax=1)
for (dy, dx), v in zip(RING_OFFSETS, rac):
    axes[2].text(dx + 1, dy + 1, f"{v:+.2f}", ha="center", va="center", fontsize=8)
axes[2].set_title("korelasi peringkat (rac)\nper geseran satuan")
axes[2].set_xticks([]); axes[2].set_yticks([]); axes[2].grid(False)
fig.colorbar(im, ax=axes[2], shrink=0.8)
plt.tight_layout(); plt.show()
"""),
        md("""
## 4. Piramida spasial

Level 1 adalah seluruh citra; level 2 membaginya menjadi empat sel; level 4
menjadi enam belas. Sel yang sisinya kurang dari tiga piksel dibuang.

Inilah keputusan desain yang paling berpengaruh. Tanpa piramida, ACC pada MNIST
turun dari 0,568 ke 0,302 — di bawah baseline peringkat piksel yang sepele.
"""),
        code(r"""
h, w = X.shape[1], X.shape[2]
sel = pyramid_cells(h, w, (1, 2, 4))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, level in zip(axes, (1, 2, 4)):
    ax.imshow(X[0], cmap="gray", vmin=0, vmax=255)
    for (L, i, j, y0, y1, x0, x1) in sel:
        if L != level:
            continue
        ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                                   fill=False, edgecolor="#D55E00", lw=1.2))
    n_sel = sum(1 for c in sel if c[0] == level)
    blok = max(0, (h // level - 1)) * max(0, (w // level - 1))
    ax.set_title(f"level {level}: {n_sel} sel, ~{blok} blok/sel", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.suptitle("Piramida spasial pada citra 28x28", y=1.03)
plt.tight_layout(); plt.show()

print("Total sel yang dipakai:", len(sel))
print("Dimensi mentah (1 kanal):", desc.n_features_)
"""),
        md("""
## 5. Teorema 1 dalam praktik

Untuk setiap peta yang **naik tegas** dan bernilai riil, deskriptor tidak berubah
**sama sekali**. Yang mengubahnya hanyalah penyimpanan 8-bit: pembulatan dapat
menggabungkan dua aras kelabu yang tadinya berbeda, sehingga urutannya berubah.
"""),
        code(r"""
from msocd.distortions import MONOTONE_MAPS, apply_distortion
from msocd.theory import invariance_deviations

desc.fit(X)
extract = lambda A: desc.transform(A)      # noqa: E731

peta_riil = {
    "gamma 0.45": lambda A: (A.astype(np.float64) / 255.0) ** 0.45 * 255.0,
    "gamma 2.20": lambda A: (A.astype(np.float64) / 255.0) ** 2.20 * 255.0,
    "log1p": lambda A: 255.0 * np.log1p(A / 255.0) / np.log(2.0),
    "afin 0.55x+56": lambda A: 255.0 * (0.55 * A / 255.0 + 0.22),
    "spline monoton acak": lambda A: 255.0 * np.interp(
        A / 255.0, [0.0, 0.2, 0.45, 0.7, 1.0], [0.0, 0.05, 0.4, 0.62, 1.0]),
}

riil = invariance_deviations(extract, X, peta_riil, quantise=False)
kuant = invariance_deviations(extract, X, peta_riil, quantise=True)

print(f"{'peta nada':22s} {'riil (eksak)':>16s} {'8-bit (mean)':>14s} {'8-bit (max)':>13s}")
print("-" * 68)
for k in peta_riil:
    print(f"{k:22s} {riil[k]['max_abs']:16.3e} {kuant[k]['mean_abs']:14.3e} "
          f"{kuant[k]['max_abs']:13.3e}")

assert all(v["max_abs"] == 0.0 for v in riil.values()), "Teorema 1 gagal!"
print("\nOK: setiap peta naik tegas bernilai riil mengubah fitur sebesar tepat 0.")
"""),
        md("""
## 6. Pembanding yang tidak invarian

Dengan citra dan peta yang sama, hitung perubahan pada piksel mentah dan pada
HOG. Keduanya berubah jauh lebih besar daripada MSOCD.
"""),
        code(r"""
from msocd.registry import make_extractor

pembanding = ["msocd", "rank", "raw", "hist64", "lbp", "hog"]
print(f"{'deskriptor':12s} {'riil (eksak)':>16s} {'8-bit (mean)':>14s}")
print("-" * 46)
for nama_desc in pembanding:
    ex = make_extractor(nama_desc)
    ex(X[:64])                                    # panggil sekali untuk memanaskan
    a = invariance_deviations(lambda A, e=ex: e(A), X[:64], peta_riil, quantise=False)
    b = invariance_deviations(lambda A, e=ex: e(A), X[:64], peta_riil, quantise=True)
    maks = max(v["max_abs"] for v in a.values())
    rerata = np.mean([v["mean_abs"] for v in b.values()])
    print(f"{nama_desc:12s} {maks:16.3e} {rerata:14.3e}")
"""),
        md("""
---
**Selanjutnya:** `02_verifikasi_teori.ipynb` memeriksa Teorema 1, Teorema 2 dan
Catatan 2 secara kuantitatif, termasuk batas variasi totalnya.
"""),
    ])


# --------------------------------------------------------------------------- #
# 02 -- theory verification
# --------------------------------------------------------------------------- #


def nb_theory():
    return new_notebook(cells=[
        md("""
# 02 — Verifikasi teori

Tiga klaim diperiksa di sini, semuanya secara numerik dan bukan secara retoris:

* **Teorema 1** — invariansi eksak di bawah peta naik tegas.
* **Teorema 2** — rantai kestabilan
  $\\|\\hat p - \\tilde p\\|_{\\mathrm{TV}} \\le \\text{laju perubahan} \\le P[A_\\varepsilon] \\le 24M\\varepsilon$.
* **Catatan 2** — perilaku di bawah peta **menurun**, yang bersifat *equivarian*
  dan hanya eksak bila tidak ada nilai kembar (*tie*).
"""),
        code(PREAMBLE),
        md("""
## Bagian A — Teorema 1

Enam peta naik tegas, dievaluasi dua kali: sekali dalam *floating point* (tempat
teorema berlaku persis) dan sekali setelah hasilnya disimpan sebagai citra 8-bit
(tempat teorema tidak lagi berlaku, karena pembulatan bukan fungsi injektif).
"""),
        code(r"""
from msocd.registry import make_extractor

try:
    from msocd.datasets import load_mnist
    X = load_mnist().X[:600]
    nama_ds = "MNIST"
except FileNotFoundError:
    from msocd.datasets import load_digits_small
    X = load_digits_small().X
    nama_ds = "digits"
print("dataset:", nama_ds, X.shape)

peta = {
    "gamma_0.45": lambda A: (A.astype(np.float64) / 255.0) ** 0.45 * 255.0,
    "gamma_2.20": lambda A: (A.astype(np.float64) / 255.0) ** 2.20 * 255.0,
    "log1p": lambda A: 255.0 * np.log1p(A / 255.0) / np.log(2.0),
    "afin": lambda A: 255.0 * (0.55 * A / 255.0 + 0.22),
    "sigmoid": lambda A: 255.0 / (1.0 + np.exp(-8.0 * (A / 255.0 - 0.5))),
    "spline acak": lambda A: 255.0 * np.interp(
        A / 255.0, [0.0, 0.15, 0.4, 0.75, 1.0], [0.0, 0.03, 0.35, 0.7, 1.0]),
}
"""),
        code(r"""
from msocd.theory import invariance_deviations

baris = []
for nama in ("msocd", "rank", "raw", "hist64", "lbp", "hog"):
    ex = make_extractor(nama)
    ex(X[:8])
    riil = invariance_deviations(lambda A, e=ex: e(A), X, peta, quantise=False)
    kuant = invariance_deviations(lambda A, e=ex: e(A), X, peta, quantise=True)
    baris.append({
        "deskriptor": nama,
        "eksak (maks)": max(v["max_abs"] for v in riil.values()),
        "eksak (rerata)": float(np.mean([v["mean_abs"] for v in riil.values()])),
        "8-bit (rerata)": float(np.mean([v["mean_abs"] for v in kuant.values()])),
    })

tabel_a = pd.DataFrame(baris)
print(tabel_a.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

fig, ax = plt.subplots(figsize=(7, 3))
x = np.arange(len(tabel_a))
ax.bar(x - 0.2, np.maximum(tabel_a["eksak (rerata)"], 1e-12), width=0.4,
       label="peta riil (Teorema 1)", color="#0072B2")
ax.bar(x + 0.2, np.maximum(tabel_a["8-bit (rerata)"], 1e-12), width=0.4,
       label="pipeline 8-bit", color="#E69F00")
ax.set_yscale("log"); ax.set_xticks(x)
ax.set_xticklabels(tabel_a["deskriptor"], rotation=20, ha="right")
ax.set_ylabel("rerata |perubahan|")
ax.set_title("Bagian A: perubahan di bawah peta naik tegas")
ax.legend(); plt.tight_layout(); plt.show()
"""),
        md("""
## Bagian B — Teorema 2

Untuk blok $2\\times2$, pola ordinal hanya dapat berubah bila dua dari empat
intensitasnya berjarak $\\le 2\\varepsilon$. Jadi jarak variasi total antara dua
histogram pola dibatasi oleh peluang kejadian itu.

Tiga field dipakai karena asumsi Akibat 1 tidak terpenuhi sama kuatnya:

| field | densitas marginal | apa yang informatif |
|---|---|---|
| `iid_uniform` | terbatas, $M=1$ | seluruh rantai, termasuk $24M\\varepsilon$ |
| `texture` | seperti *arcsine*, tak terbatas | hanya bagian bebas asumsi |
| `mnist` | bilangan bulat, banyak *tie* | rantai berlaku tetapi vakum |
"""),
        code(r"""
from msocd.datasets import synthetic_textures
from msocd.theory import check_inequality_chain, estimate_density_bound, flip_bound_experiment

rng = np.random.default_rng(0)
try:
    from msocd.datasets import load_mnist as _lm
    slate = _lm().X[:200].astype(np.float64) / 255.0
    h, w = slate.shape[1:]
except FileNotFoundError:
    slate = synthetic_textures(n_per_class=30, size=28, seed=1)[0][:180].astype(np.float64) / 255.0
    h, w = slate.shape[1:]

fields = {
    "iid_uniform": rng.random((200, h, w)),
    "texture": synthetic_textures(n_per_class=34, size=h, sigma=0.15, seed=11)[2][:200],
    "mnist": slate,
}
eps_grid = np.array([1e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2, 2.5e-2, 5e-2])

frames, checks = [], {}
for nama, field in fields.items():
    print(f"{nama:12s} M taksiran = {estimate_density_bound(field):.3f}")
    for kind in ("noise", "quantise"):
        m = flip_bound_experiment(field, eps_grid, kind=kind, seed=0)
        d = pd.DataFrame(m); d["kind"] = kind; d["source"] = nama
        frames.append(d)
        checks[f"{nama}/{kind}"] = check_inequality_chain(m)

tabel_b = pd.concat(frames, ignore_index=True)
for k, v in checks.items():
    print(f"  {k:22s} bebas-asumsi: {v['all_assumption_free']} | "
          f"batas densitas: {v['union_bound <= density_bound (needs bounded density)']}")
"""),
        code(r"""
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
judul = {"iid_uniform": "i.i.d. Uniform(0,1)", "texture": "field tekstur"}
for i, src in enumerate(("iid_uniform", "texture")):
    for j, kind in enumerate(("noise", "quantise")):
        ax = axes[i, j]
        s = tabel_b[(tabel_b.source == src) & (tabel_b.kind == kind)].sort_values("eps")
        ax.plot(s.eps, s.density_bound, "--", color="#D55E00", label=r"$24M\varepsilon$")
        ax.plot(s.eps, s.union_bound, ":", color="#E69F00", label="union bound")
        ax.plot(s.eps, s.p_ambiguous, "-", color="#009E73", label=r"$P[A_\varepsilon]$")
        ax.plot(s.eps, s.change_rate, "-.", color="#0072B2", label="laju perubahan pola")
        ax.plot(s.eps, s.tv, "-o", ms=3, color="k", label=r"$\|p-\tilde p\|_{TV}$")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{judul[src]}: {'derau' if kind == 'noise' else 'kuantisasi 8-bit'}",
                     fontsize=9)
        if i == 1: ax.set_xlabel(r"$\varepsilon$")
        if j == 0: ax.set_ylabel("peluang / jarak")
axes[0, 0].legend(fontsize=7, loc="lower right")
fig.suptitle("Bagian B: rantai kestabilan Teorema 2", y=1.0)
plt.tight_layout(); plt.show()
"""),
        md("""
Perhatikan panel kiri-atas: kelima kurva terurut rapi. Pada field tekstur
(baris bawah) batas analitik $24M\\varepsilon$ sedikit di bawah $P[A_\\varepsilon]$
pada $\\varepsilon$ terkecil — bukan karena teoremanya salah, melainkan karena
densitas *arcsine* field itu memang tak terbatas sehingga tidak ada $M$ berhingga.
Pada MNIST semua kurva menjenuh di satu.
"""),
        md("""
## Bagian C — Catatan 2: peta menurun

Untuk peta **turun tegas** ($I \\mapsto 255-I$), urutan terbalik: pola blok
dipetakan ke pembalikannya. Itu eksak hanya bila keempat intensitas blok berbeda.
Bila ada *tie*, pemecahannya berdasarkan posisi diterapkan pada pola nilai yang
berbeda, sehingga pembalikan tidak direproduksi.
"""),
        code(r"""
from msocd.descriptors import MSOCD
from msocd.theory import (block_codes, block_histogram_from_codes,
                          masked_block_histogram, no_tie_batch,
                          reversal_permutation, tie_free_block_mask)

perm = reversal_permutation()

# (a) Citra tanpa tie sama sekali: harus eksak.
Y = no_tie_batch(60, h, w, seed=3)
d2 = MSOCD(n_scales=2, pyramid_levels=(1,))
ZY = d2.fit_transform(Y)
ZY_inv = d2.transform(Y.max() - Y)
per_cell, extra = d2.config.per_cell(), d2.config.per_scale_extra()
errs = []
off = 0
for cells in d2.layout_:
    errs.append(np.abs(ZY_inv[:, off:off + 24][:, perm] - ZY[:, off:off + 24]).max())
    off += len(cells) * per_cell + extra
print("tanpa tie  -> galat pembalikan maksimum:", f"{max(errs):.3e}")

# (b) Citra 8-bit nyata: banyak tie.
Xn = X[:200]
codes = block_codes(Xn)
codes_inv = block_codes(255 - Xn)
free = tie_free_block_mask(Xn)
h_all = block_histogram_from_codes(codes)
h_inv = block_histogram_from_codes(codes_inv)
h_tf = masked_block_histogram(codes, free)
h_tf_inv = masked_block_histogram(codes_inv, free)

tv_all = 0.5 * np.abs(h_inv[:, perm] - h_all).sum(axis=1)
tv_tf = 0.5 * np.abs(h_tf_inv[:, perm] - h_tf).sum(axis=1)
frac = free.mean(axis=1)

print(f"8-bit      -> fraksi blok bebas-tie: {frac.mean():.3f} "
      f"(rentang {frac.min():.3f}-{frac.max():.3f})")
print(f"8-bit      -> TV tanpa pembatasan  : {tv_all.mean():.3f}")
print(f"8-bit      -> TV hanya blok bebas-tie: {tv_tf.max():.3e}")
print(f"korelasi(fraksi bebas-tie, TV)      : {np.corrcoef(frac, tv_all)[0, 1]:+.3f}")
"""),
        code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))

axes[0].scatter(frac, tv_all, s=14, alpha=0.75, color="#D55E00", label="semua blok")
axes[0].scatter(frac, tv_tf, s=14, alpha=0.75, color="#009E73", label="hanya blok bebas-tie")
axes[0].set_xlabel("fraksi blok bebas-tie")
axes[0].set_ylabel("jarak dari pembalikan eksak (TV)")
axes[0].set_title(f"MNIST 8-bit ($\\rho$ = {np.corrcoef(frac, tv_all)[0,1]:+.2f})", fontsize=9)
axes[0].legend(fontsize=8)

skala = list(d2.strides_)
axes[1].bar(range(len(skala)), np.maximum(errs, 1e-18), color="#009E73")
axes[1].set_yscale("log")
axes[1].set_xticks(range(len(skala)))
axes[1].set_xticklabels([f"skala {s}" for s in skala])
axes[1].set_ylabel("galat pembalikan maksimum")
axes[1].set_title("citra tanpa tie: eksak", fontsize=9)

plt.tight_layout(); plt.show()
"""),
        md("""
---
**Selanjutnya:** `03_simulasi.ipynb` memakai dataset sintetik untuk mengukur
akurasi terhadap kebenaran yang diketahui.
"""),
    ])


# --------------------------------------------------------------------------- #
# 03 -- simulation
# --------------------------------------------------------------------------- #


def nb_simulation():
    return new_notebook(cells=[
        md("""
# 03 — Studi simulasi terkontrol

Enam kelas tekstur dengan tanda spektral yang diketahui, 200 replikasi
independen pada naskah. Notebook ini menjalankan versi kecilnya lebih dulu
(ubah `N_REPS` untuk memperbesar).

Karena peta nada adalah **faktor di dalam replikasi**, klaim invariansi diukur,
bukan diasumsikan.
"""),
        code(PREAMBLE),
        code(r"""
import os

from msocd.clustering import EmbeddingConfig, cluster, embed
from msocd.datasets import SYNTHETIC_CLASS_LABELS, synthetic_textures
from msocd.distortions import DISTORTION_LABELS, apply_distortion
from msocd.metrics import evaluate_clustering
from msocd.registry import make_extractor
from msocd.stability import bootstrap_interval

K_TRUE = 6
# Nilai bawaan dapat ditimpa lewat variabel lingkungan, sehingga notebook yang
# sama dapat dijalankan sebagai uji cepat (MSOCD_NB_REPS=3) atau skala naskah.
N_REPS = int(os.environ.get("MSOCD_NB_REPS", "40"))       # naskah memakai 200
N_PER_CLASS = 50
SIGMA = 0.15
TONES = ("identity", "gamma_0.45", "hist_equalisation",
         "per_image_gamma", "per_image_affine_gamma")
DESCRIPTORS = ("msocd", "lbp", "rank", "raw")

# Embedding yang sama dengan faktorial utama: standardisasi + PCA tanpa whitening.
EMBED = EmbeddingConfig(n_components=40, whiten=False)
print("replikasi:", N_REPS, "| peta nada:", len(TONES), "| deskriptor:", DESCRIPTORS)
"""),
        md("""
## Menjalankan replikasi

Setiap replikasi menarik citra baru, menerapkan setiap peta nada, lalu
mengklaster dengan jumlah klaster yang benar. Yang dicatat adalah ACC, NMI dan
ARI terhadap partisi sebenarnya.
"""),
        code(r"""
import time

baris = []
t0 = time.perf_counter()
for rep in range(N_REPS):
    Xr, yr, latent = synthetic_textures(n_per_class=N_PER_CLASS, size=32,
                                        sigma=SIGMA, seed=20260101 + rep)
    for tone in TONES:
        Xd = Xr if tone == "identity" else apply_distortion(Xr, tone, seed=20260101 + rep)
        for nama in DESCRIPTORS:
            Z = make_extractor(nama)(Xd)
            Ze = embed(Z, EMBED, seed=20260101 + rep)
            lab = cluster(Ze, "kmeans", K_TRUE, seed=20260101 + rep)
            s = evaluate_clustering(yr, lab)
            baris.append({"rep": rep, "tone": tone, "descriptor": nama,
                          "acc": s["acc"], "nmi": s["nmi"], "ari": s["ari"]})
    if (rep + 1) % 10 == 0:
        print(f"  {rep + 1}/{N_REPS}  ({time.perf_counter() - t0:.0f}s)")

sim = pd.DataFrame(baris)
print(f"\nselesai: {len(sim)} sel dalam {time.perf_counter() - t0:.0f}s")
print(sim.groupby("descriptor")["acc"].mean().round(3).to_string())
"""),
        md("""
## Hasil

Batang adalah rata-rata ACC antar replikasi, garis galat adalah interval
bootstrap 95%.
"""),
        code(r"""
ringkas = []
for (nama, tone), blok in sim.groupby(["descriptor", "tone"]):
    lo, hi = bootstrap_interval(blok["acc"].to_numpy(), seed=0)
    ringkas.append({"descriptor": nama, "tone": tone,
                    "acc": blok["acc"].mean(), "lo": lo, "hi": hi})
ringkas = pd.DataFrame(ringkas)

fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(TONES))
lebar = 0.8 / len(DESCRIPTORS)
for j, nama in enumerate(DESCRIPTORS):
    s = ringkas[ringkas.descriptor == nama].set_index("tone").reindex(TONES)
    pos = x + (j - (len(DESCRIPTORS) - 1) / 2) * lebar
    ax.bar(pos, s["acc"], width=lebar, label=nama)
    ax.errorbar(pos, s["acc"], yerr=[s["acc"] - s["lo"], s["hi"] - s["acc"]],
                fmt="none", ecolor="0.3", elinewidth=0.8, capsize=2)
ax.set_xticks(x)
ax.set_xticklabels([DISTORTION_LABELS.get(t, t) for t in TONES], rotation=18, ha="right")
ax.set_ylabel("ACC"); ax.set_ylim(0, 1)
ax.set_title(f"Simulasi: {N_REPS} replikasi, sigma = {SIGMA}")
ax.legend(ncol=2); plt.tight_layout(); plt.show()

print(ringkas.pivot_table(index="descriptor", columns="tone", values="acc")
      .round(3).to_string())
"""),
        md("""
## Memperbesar

Untuk mereproduksi Tabel 2 naskah, ubah `N_REPS = 200` dan `DESCRIPTORS` menjadi
`("msocd", "raw", "rank", "hist64", "lbp")`. Untuk menyimpan ke berkas:

```python
sim.to_csv(REPO / "results" / "tables" / "simulation_raw_notebook.csv", index=False)
```

Atau jalankan driver lengkapnya dari terminal, yang juga menjalankan sapuan derau,
ukuran sampel, jumlah skala dan klastering bebas:

```bash
python experiments/run_simulation.py --reps 200 --reps-small 100
```
"""),
    ])


# --------------------------------------------------------------------------- #
# 04 -- benchmarks
# --------------------------------------------------------------------------- #


def nb_benchmark():
    return new_notebook(cells=[
        md("""
# 04 — Faktorial utama pada MNIST dan CIFAR-10

Menjalankan faktorial

> deskriptor × kondisi fotometrik × algoritma klastering

pada subsampel kecil supaya selesai dalam beberapa menit. Tabel lengkap naskah
berada di `results/tables/grid_*_main.csv`, dihasilkan oleh
`experiments/run_grid.py`.
"""),
        code(PREAMBLE),
        md("""
## 1. Pilih dataset dan ukuran subsampel

`N = 2000` cukup untuk melihat urutannya. Naskah memakai 4000, dan notebook 05
memakai seluruh 70.000 / 60.000 citra.
"""),
        code(r"""
import os

from msocd.datasets import load_cifar10, load_digits_small, load_mnist, subsample_dataset
from msocd.distortions import DISTORTION_LABELS

DATASET = os.environ.get("MSOCD_NB_DATASET", "mnist")   # mnist | cifar10 | digits
N = int(os.environ.get("MSOCD_NB_N", "2000"))           # naskah memakai 4000

loader = {"mnist": load_mnist, "cifar10": load_cifar10, "digits": load_digits_small}[DATASET]
ds = loader()
if DATASET != "digits" and N < len(ds):
    ds = subsample_dataset(ds, N, seed=20260101)
print(ds.summary())
"""),
        md("""
## 2. Jalankan faktorial

Gabor sengaja tidak disertakan: filter bank-nya diterapkan per citra dan
memakan sekitar satu detik per seribu citra, sementara HOG dan LBP sudah
mewakili isyarat tekstur dan gradien.
"""),
        code(r"""
from common import run_grid

DESCRIPTORS = ("msocd", "raw", "rank", "hist64", "randproj", "lbp", "hog")
CONDITIONS = ("identity", "gamma_0.45", "gamma_2.20", "log1p",
              "hist_equalisation", "per_image_gamma", "per_image_affine_gamma",
              "inversion", "brightness_clip")
CLUSTERERS = ("kmeans", "ward", "spectral")     # naskah memakai empat

hasil = run_grid(ds.X, ds.y, descriptors=DESCRIPTORS, conditions=CONDITIONS,
                 clusterers=CLUSTERERS, k=ds.n_classes, dataset=ds.name,
                 seed=20260101, log_every=7)
df = hasil.to_dataframe()
print(f"\n{len(df)} baris")
"""),
        md("""
## 3. Akurasi per deskriptor dan kondisi

Delapan kolom pertama adalah peta yang **naik tegas**, tempat Teorema 1 berlaku.
Tiga kolom terakhir adalah kontrol negatif yang memang tidak dicakup teori:
`inversion` turun tegas, `brightness_clip` naik tetapi tidak injektif, dan
`gaussian_noise` tidak monoton.
"""),
        code(r"""
urut_kondisi = [c for c in CONDITIONS if c in set(df.condition)]
urut_desc = [d for d in DESCRIPTORS if d in set(df.descriptor)]
pivot = (df.groupby(["descriptor", "condition"])["acc"].mean()
           .unstack("condition").reindex(index=urut_desc, columns=urut_kondisi))

fig, ax = plt.subplots(figsize=(9, 3.2))
im = ax.imshow(pivot.values, aspect="auto", cmap="viridis", vmin=0,
               vmax=float(np.nanmax(pivot.values)))
ax.set_xticks(range(len(urut_kondisi)))
ax.set_xticklabels([DISTORTION_LABELS.get(c, c) for c in urut_kondisi],
                   rotation=35, ha="right")
ax.set_yticks(range(len(urut_desc))); ax.set_yticklabels(urut_desc)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center",
                fontsize=6.5, color="white" if pivot.values[i, j] < 0.55 * np.nanmax(pivot.values) else "black")
ax.grid(False); fig.colorbar(im, ax=ax, label="ACC", shrink=0.85)
ax.set_title(f"{DATASET.upper()} (n={len(ds)}): ACC rata-rata {len(CLUSTERERS)} back-end")
plt.tight_layout(); plt.show()
"""),
        code(r"""
MONOTON = ["gamma_0.45", "gamma_2.20", "log1p", "hist_equalisation",
           "per_image_gamma", "per_image_affine_gamma"]
bersih = df[df.condition == "identity"].groupby("descriptor")["acc"].mean()
monoton = df[df.condition.isin(MONOTON)].groupby("descriptor")["acc"].mean()
ringkas = pd.DataFrame({"bersih": bersih, "peta monoton": monoton,
                        "perubahan": monoton - bersih}).reindex(urut_desc)

fig, ax = plt.subplots(figsize=(8, 3.2))
x = np.arange(len(ringkas))
ax.bar(x - 0.2, ringkas["bersih"], width=0.4, label="bersih")
ax.bar(x + 0.2, ringkas["peta monoton"], width=0.4, label="peta naik tegas")
for xi, (c, m) in enumerate(zip(ringkas["bersih"], ringkas["peta monoton"])):
    ax.annotate(f"{m - c:+.3f}", (xi, max(c, m) + 0.01), ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(ringkas.index, rotation=20, ha="right")
ax.set_ylabel("ACC"); ax.set_title("Biaya distorsi fotometrik"); ax.legend()
plt.tight_layout(); plt.show()

print(ringkas.round(3).to_string())
"""),
        md("""
## 4. Tabel lengkap

Berkas berikut dihasilkan oleh `experiments/run_grid.py` dan menjadi sumber
setiap angka pada Tabel 3 naskah:

| berkas | isi |
|---|---|
| `results/tables/grid_mnist_main.csv` | MNIST, 7 deskriptor × 11 kondisi × 4 back-end |
| `results/tables/grid_cifar10_main.csv` | CIFAR-10, sama |
| `results/tables/grid_*_ablation.csv` | ablasi blok, piramida dan jumlah skala |
| `results/tables/*.meta.json` | ukuran sampel, seed, versi paket |

Untuk menjalankannya persis seperti naskah:

```bash
python experiments/run_grid.py --dataset mnist   --n 4000 --table main
python experiments/run_grid.py --dataset cifar10 --n 4000 --table main
```
"""),
    ])


# --------------------------------------------------------------------------- #
# 05 -- full scale and stability
# --------------------------------------------------------------------------- #


def nb_fullscale():
    return new_notebook(cells=[
        md("""
# 05 — Skala penuh dan stabilitas klaster

Dua pertanyaan yang tidak terjawab oleh tabel akurasi:

1. **Apakah hasilnya bertahan pada seluruh dataset?** Di sini seluruh 70.000
   citra MNIST (atau 60.000 CIFAR-10) diproses, dengan *mini-batch* k-means.
2. **Apakah klasternya reprodusibel?** Diukur dengan stabilitas subsampling
   Ben-Hur dkk.: dua subsampel 80% yang bertumpang-tindih diklasterkan terpisah,
   lalu ARI dihitung pada titik yang dibagi.
"""),
        code(PREAMBLE),
        md("""
## 1. Jalankan pada skala penuh

Ekstraksi fitur MSOCD bersifat linear dan tanpa pelatihan, jadi 70.000 citra
hanya butuh beberapa detik. Yang mahal adalah PCA pada matriks fitur yang lebar:
MSOCD menghasilkan 1578 koordinat per citra skala kelabu dan 4734 per citra
warna. Karena itu embedding-nya **di-streaming**: PCA dilatih pada sebagian baris
lalu diterapkan per potongan.
"""),
        code(r"""
import os

from msocd.clustering import EmbeddingConfig, cluster, embed_streaming
from msocd.distortions import DISTORTION_LABELS, apply_distortion
from msocd.metrics import evaluate_clustering
from msocd.registry import make_extractor
from msocd.utils import Timer

DATASET = os.environ.get("MSOCD_NB_DATASET", "mnist")     # mnist | cifar10
# None = seluruh dataset. Atur MSOCD_NB_SUBSET=2000 untuk mencoba dengan cepat.
SUBSET = int(os.environ.get("MSOCD_NB_SUBSET", "0")) or None
DESCRIPTORS = ("msocd", "raw", "rank", "lbp")
CONDITIONS = ("identity", "per_image_gamma", "gamma_0.45", "hist_equalisation")
EMBED = EmbeddingConfig(n_components=50, whiten=False)

from msocd.datasets import load_cifar10, load_mnist, subsample_dataset
ds = load_mnist() if DATASET == "mnist" else load_cifar10()
if SUBSET and SUBSET < len(ds):
    ds = subsample_dataset(ds, SUBSET, seed=20260101)
print(ds.summary())
"""),
        code(r"""
baris = []
for nama in DESCRIPTORS:
    extract = make_extractor(nama)
    for cond in CONDITIONS:
        Xd = ds.X if cond == "identity" else apply_distortion(ds.X, cond, seed=0)
        with Timer(f"  {nama}/{cond}"):
            Ze = embed_streaming(lambda sl, Xd=Xd: extract(Xd[sl]), len(Xd),
                                 EMBED, seed=20260101, chunk=2000)
            lab = cluster(Ze, "minibatch", ds.n_classes, seed=20260101)
        s = evaluate_clustering(ds.y, lab)
        baris.append({"descriptor": nama, "condition": cond, "n": len(ds),
                      "acc": s["acc"], "nmi": s["nmi"], "ari": s["ari"]})
        print(f"    ACC={s['acc']:.3f}  NMI={s['nmi']:.3f}  ARI={s['ari']:.3f}", flush=True)

penuh = pd.DataFrame(baris)
print()
print(penuh.pivot_table(index="descriptor", columns="condition", values="acc")
      .round(3).to_string())
"""),
        code(r"""
fig, ax = plt.subplots(figsize=(8, 3.2))
x = np.arange(len(CONDITIONS))
lebar = 0.8 / len(DESCRIPTORS)
for j, nama in enumerate(DESCRIPTORS):
    s = penuh[penuh.descriptor == nama].set_index("condition").reindex(CONDITIONS)
    ax.bar(x + (j - (len(DESCRIPTORS) - 1) / 2) * lebar, s["acc"], width=lebar, label=nama)
ax.set_xticks(x)
ax.set_xticklabels([DISTORTION_LABELS.get(c, c) for c in CONDITIONS], rotation=18, ha="right")
ax.set_ylabel("ACC"); ax.set_title(f"{DATASET.upper()} skala penuh (n = {len(ds):,})")
ax.legend(); plt.tight_layout(); plt.show()
"""),
        md("""
## 2. Stabilitas klaster

Stabilitas saja tidak cukup: LBP mencapai stabilitas tertinggi pada MNIST
sambil memiliki akurasi terburuk, karena partisi yang stabil belum tentu
partisi yang benar. Stabilitas harus dibaca bersama indeks eksternal.
"""),
        code(r"""
import os

from msocd.stability import subsample_stability

DESC_STAB = ("msocd", "rank", "raw", "lbp", "hog")
N_STAB = int(os.environ.get("MSOCD_NB_NSTAB", "4000"))    # naskah memakai 4000
N_PAIRS = int(os.environ.get("MSOCD_NB_NPAIRS", "10"))    # naskah memakai 20
ds_stab = subsample_dataset(ds, N_STAB, seed=20260101) if N_STAB < len(ds) else ds

baris_stab = []
for nama in DESC_STAB:
    for cond in ("identity", "per_image_gamma"):
        Xd = ds_stab.X if cond == "identity" else apply_distortion(ds_stab.X, cond, seed=0)
        Ze = embed_streaming(lambda sl, Xd=Xd, e=make_extractor(nama): e(Xd[sl]),
                             len(Xd), EMBED, seed=20260101, chunk=2000)
        st = subsample_stability(Ze, "kmeans", ds_stab.n_classes,
                                 n_pairs=N_PAIRS, frac=0.8, seed=20260101)
        acc = evaluate_clustering(ds_stab.y,
                                  cluster(Ze, "kmeans", ds_stab.n_classes, seed=20260101))["acc"]
        baris_stab.append({"descriptor": nama, "condition": cond,
                           "stabilitas": st.mean_ari, "sd": st.sd_ari, "acc": acc})
        print(f"  {nama:8s} {cond:18s} stabilitas={st.mean_ari:.3f}  ACC={acc:.3f}",
              flush=True)

stab = pd.DataFrame(baris_stab)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
p = stab.pivot(index="descriptor", columns="condition", values="stabilitas").reindex(DESC_STAB)
x = np.arange(len(p))
for j, cond in enumerate(p.columns):
    axes[0].bar(x + (j - 0.5) * 0.4, p[cond], width=0.4,
                label=DISTORTION_LABELS.get(cond, cond))
axes[0].set_xticks(x); axes[0].set_xticklabels(p.index, rotation=20, ha="right")
axes[0].set_ylabel("ARI rata-rata antar subsampel"); axes[0].legend(fontsize=8)
axes[0].set_title("Stabilitas klaster", fontsize=9)

for j, cond in enumerate(sorted(set(stab.condition))):
    s = stab[stab.condition == cond]
    axes[1].scatter(s["stabilitas"], s["acc"], s=40, label=cond)
    for _, r in s.iterrows():
        axes[1].annotate(r["descriptor"], (r["stabilitas"], r["acc"]),
                         fontsize=7, xytext=(3, 3), textcoords="offset points")
axes[1].set_xlabel("stabilitas (ARI)"); axes[1].set_ylabel("ACC")
axes[1].set_title("Stabilitas vs akurasi", fontsize=9); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
        md("""
## 3. Memilih jumlah klaster dari data

Silhouette rata-rata dicari pada $k = 2 \\dots 20$ tanpa memakai label. Ini
**gagal** pada kedua tolok ukur: nilai yang terpilih hampir selalu 2 atau 3,
bukan 10. Itu bias silhouette yang sudah diketahui ke arah partisi kasar, dan
kami melaporkannya sebagai hasil negatif — tidak ada deskriptor yang lolos.
"""),
        code(r"""
from msocd.clustering import select_k

Ze = embed_streaming(lambda sl: make_extractor("msocd")(ds_stab.X[sl]),
                     len(ds_stab.X), EMBED, seed=20260101, chunk=2000)
pilihan = select_k(Ze, method="kmeans", k_grid=tuple(range(2, 21)),
                   criterion="silhouette", seed=20260101)

fig, ax = plt.subplots(figsize=(7, 3))
ks = sorted(pilihan.scores)
ax.plot(ks, [pilihan.scores[k] for k in ks], "-o", ms=4)
ax.axvline(ds_stab.n_classes, color="#D55E00", ls="--",
           label=f"k sebenarnya = {ds_stab.n_classes}")
ax.axvline(pilihan.k, color="#009E73", ls=":",
           label=f"k terpilih = {pilihan.k}")
ax.set_xlabel("k"); ax.set_ylabel("silhouette rata-rata")
ax.set_title("Pemilihan k dari data (tidak memakai label)"); ax.legend()
plt.tight_layout(); plt.show()

print("silhouette terbaik ada pada k =", pilihan.k)
print("k sebenarnya                     =", ds_stab.n_classes)
"""),
        md("""
## 4. Mengubah cakupan

| pengaturan | arti |
|---|---|
| `SUBSET = None` | seluruh dataset (70.000 / 60.000) — bawaan |
| `SUBSET = 10000` | cepat, untuk mencoba |
| `N_STAB = 4000` | ukuran subsampel untuk stabilitas; `ward`/`spectral` bersifat $O(n^2)$ |
| `n_pairs = 10` | pasangan subsampel; naskah memakai 20 |

Untuk menjalankan seperti naskah dari terminal:

```bash
python experiments/run_fullscale.py --dataset mnist
python experiments/run_stability.py --dataset mnist --n 4000 --n-pairs 20
```
"""),
    ])


# --------------------------------------------------------------------------- #
# 06 -- reproduce the paper
# --------------------------------------------------------------------------- #


def nb_paper():
    return new_notebook(cells=[
        md("""
# 06 — Reproduksi angka dan gambar naskah

Setiap angka di `paper/main.tex` adalah sebuah makro LaTeX yang didefinisikan di
`paper/numbers.tex`. Berkas itu dihasilkan langsung dari
`results/tables/*.csv`, sehingga teks, tabel dan kode tidak dapat saling
menyimpang.

Notebook ini membangun ulang gambar dan makro dari tabel yang sudah ada, lalu
menjalankan dua pemeriksa konsistensi.
"""),
        code(PREAMBLE),
        md("""
## 1. Tabel yang tersedia
"""),
        code(r"""
tabel = sorted((REPO / "results" / "tables").glob("*.csv"))
print(f"{len(tabel)} berkas tabel\n")
for p in tabel:
    df = pd.read_csv(p, nrows=0)
    n = sum(1 for _ in open(p, encoding="utf-8")) - 1
    print(f"  {p.name:38s} {n:6d} baris  ({len(df.columns)} kolom)")
"""),
        md("""
## 2. Bangun ulang gambar

`scripts/make_figures.py` dijalankan sebagai proses terpisah karena ia menyetel
backend matplotlib ke `Agg`; menjalankannya di dalam kernel akan mematikan
tampilan inline. Bila lingkungan Anda menolak subprocess ber-pipa, sel ini jatuh
ke mode cadangan dan membangun gambar di dalam kernel — aman di sini karena
gambar ditampilkan sebagai berkas PNG, bukan lewat backend inline.
"""),
        code(r"""
import subprocess

perintah = [sys.executable, str(REPO / "scripts" / "make_figures.py")]
try:
    hasil = subprocess.run(perintah, cwd=REPO, capture_output=True, text=True)
    print(hasil.stdout[-2500:])
    if hasil.returncode != 0:
        print("STDERR:", hasil.stderr[-2000:])
except OSError as exc:
    print(f"subprocess tidak tersedia ({exc}); membangun gambar di dalam kernel")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "make_figures", REPO / "scripts" / "make_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    mf.main([])
    print("selesai: gambar dibangun di dalam kernel")
"""),
        md("""
## 3. Tampilkan gambar naskah
"""),
        code(r"""
from IPython.display import Image, display

gambar = ["fig_invariance.png", "fig_flip_bound.png", "fig_reversal.png",
          "fig_simulation_main.png", "fig_acc_heatmap_mnist.png",
          "fig_invariance_gap_mnist.png", "fig_ablation_mnist.png",
          "fig_stability_mnist.png", "fig_fullscale_mnist.png"]
for nama in gambar:
    p = REPO / "paper" / "figures" / nama
    if p.exists():
        print(nama)
        display(Image(filename=str(p), width=760))
    else:
        print(f"[belum ada] {nama}")
"""),
        md("""
## 4. Bangun ulang makro dan periksa konsistensi

* `make_macros.py` menulis `paper/numbers.tex` dari tabel CSV.
* `check_macros.py` memastikan setiap `\\namaMakro` yang dipakai di `main.tex`
  terdefinisi — makro yang hilang akan muncul sebagai `??` di PDF.
* `verify_results.py` menurunkan ulang setiap klaim substantif naskah langsung
  dari CSV dan membandingkannya dengan yang dikutip.
"""),
        code(r"""
import importlib
import inspect

def jalankan(nama_modul):
    spec = importlib.util.spec_from_file_location(
        nama_modul, REPO / "scripts" / f"{nama_modul}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"===== {nama_modul} =====")
    # Teruskan daftar argumen kosong bila main() menerimanya. Tanpa ini, argparse
    # di dalam modul membaca sys.argv milik proses pemanggil -- di kernel Jupyter
    # itu berisi '-f /path/kernel.json', sehingga pemanggilan gagal.
    if inspect.signature(mod.main).parameters:
        return mod.main([])
    return mod.main()

rc1 = jalankan("make_macros")
print()
rc2 = jalankan("check_macros")
print()
rc3 = jalankan("verify_results")
print(f"\nkode keluar: make_macros={rc1}  check_macros={rc2}  verify_results={rc3}")
"""),
        md("""
## 5. Membaca `numbers.tex`

Setiap baris berbentuk `\\newcommand{\\nama}{nilai}`. Untuk menelusuri asal
sebuah angka di naskah, cari namanya di sini lalu cari namanya di
`scripts/make_macros.py`.
"""),
        code(r"""
teks = (REPO / "paper" / "numbers.tex").read_text(encoding="utf-8")
makro = dict(l.strip().split("}", 1) for l in teks.splitlines()
             if l.startswith("\\newcommand"))
print(f"{len(makro)} makro terdefinisi\n")
for k in sorted(makro)[:15]:
    print(" ", k, "=", makro[k].lstrip("{"))
print("  ...")
contoh = [k for k in makro if "MsocdMnist" in k][:8]
for k in sorted(contoh):
    print(" ", k, "=", makro[k].lstrip("{"))
"""),
        md("""
---
## Alur lengkap dari nol

```bash
python scripts/download_data.py                     # unduh + verifikasi dataset
python experiments/run_all.py                       # semua eksperimen (berurutan!)
python scripts/make_figures.py                      # gambar untuk naskah
python scripts/make_macros.py                       # numbers.tex dari CSV
python scripts/check_macros.py                      # tidak ada makro hilang
python scripts/verify_results.py                    # klaim naskah vs tabel
python -m pytest tests -q                           # 114 unit test
```

> **Jangan menjalankan driver eksperimen secara paralel.** Back-end `ward`,
> `average` dan `spectral` mengalokasikan matriks berukuran $O(n^2)$; empat
> driver sekaligus memperlambat setiap tahap dari 6 detik menjadi 214 detik per
> sel pada $n = 8000$.

Kompilasi PDF memerlukan `interact.cls` yang tidak disertakan repositori —
lihat `paper/README_OVERLEAF.md`.
"""),
    ])


# --------------------------------------------------------------------------- #
# 07 -- produce every CSV
# --------------------------------------------------------------------------- #


def nb_produce():
    return new_notebook(cells=[
        md("""
# 07 — Memproduksi semua CSV eksperimen

**Notebook inilah satu-satunya yang menulis `results/tables/*.csv`.** Enam
notebook lain hanya membacanya, menganalisisnya, atau membangun gambar darinya.

CSV naskah dihasilkan oleh driver di `experiments/`, bukan oleh notebook, karena
setiap tahap butuh keadaan proses yang bersih: back-end klastering `ward` dan
`spectral` mengalokasikan matriks $O(n^2)$, dan menjalankan beberapa tahap
sekaligus memperlambat setiap tahap dari 6 detik menjadi 214 detik per sel.
Notebook ini memanggil driver satu per satu, berurutan, dan mencatat waktunya.

> **Peringatan.** Mode `"naskah"` memakan waktu sekitar 90 menit pada CPU
> tunggal dan menimpa tabel yang sudah ada. CSV-nya sudah tersimpan di repo,
> jadi Anda hanya perlu menjalankan ini bila ingin mereproduksi dari nol atau
> setelah mengubah kode.
"""),
        code(PREAMBLE),
        md("""
## 1. Pilih mode

| Mode | Isi | Waktu |
|---|---|---|
| `"cepat"` | ukuran sampel kecil, tanpa skala penuh — untuk memastikan jalurnya benar | ~5 menit |
| `"naskah"` | setelan yang menghasilkan tabel di naskah | ~90 menit |

Setelan `"naskah"` di bawah **persis** argumen yang dipakai untuk tabel yang
di-commit, jadi menjalankannya mengembalikan angka yang sama.
"""),
        code(r"""
import importlib
import time

MODE = "cepat"          # <-- ubah menjadi "naskah" untuk mereproduksi tabel naskah

if MODE == "naskah":
    THEORY_N, REPS, REPS_SMALL, NPAIRS, N_MAIN = 3000, 200, 60, 20, 4000
    IKUT_FULLSCALE = True
else:
    THEORY_N, REPS, REPS_SMALL, NPAIRS, N_MAIN = 400, 5, 3, 3, 1500
    IKUT_FULLSCALE = False

print(f"mode       : {MODE}")
print(f"teori      : --n {THEORY_N} --n-latent 300")
print(f"simulasi   : --reps {REPS} --reps-small {REPS_SMALL}")
print(f"grid       : --n {N_MAIN} --n-pairs {NPAIRS}")
print(f"skala penuh: {'ya' if IKUT_FULLSCALE else 'tidak'}")
"""),
        code(r"""
import shutil

# Mode "cepat" tetap menulis ke results/tables/ seperti driver aslinya, jadi
# tabel naskah dicadangkan dulu dan dipulihkan pada sel terakhir. Bila notebook
# gagal di tengah, pulihkan manual: git checkout -- results/tables
CADANGAN = REPO / "results" / "tables_naskah"
if MODE != "naskah":
    if CADANGAN.exists():
        shutil.rmtree(CADANGAN)
    shutil.copytree(REPO / "results" / "tables", CADANGAN)
    print(f"tabel naskah dicadangkan ke {CADANGAN.name}/ "
          f"({len(list(CADANGAN.glob('*.csv')))} CSV)")
    print("sel terakhir notebook ini memulihkannya.")
else:
    print("mode naskah: results/tables akan ditimpa dan TIDAK dicadangkan")
"""),
        md("""
## 3. Pemanggil driver

Driver diimpor langsung lalu `main(argv)` dipanggil, bukan lewat `subprocess`,
supaya notebook ini juga jalan di lingkungan yang menolak subprocess ber-pipa.
Setiap driver mengembalikan 0 bila berhasil.
"""),
        code(r"""
def jalankan(skrip, argv):
    # Panggil main(argv) milik satu driver; kembalikan (kode keluar, detik).
    t0 = time.perf_counter()
    spec = importlib.util.spec_from_file_location(skrip[:-3], REPO / "experiments" / skrip)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keluar = mod.main([str(a) for a in argv])
    return keluar, time.perf_counter() - t0

RIWAYAT = []

def tahap(label, skrip, argv):
    print(f"\n{'=' * 78}\n{label}\n{'=' * 78}", flush=True)
    keluar, detik = jalankan(skrip, argv)
    status = "ok" if keluar == 0 else f"GAGAL({keluar})"
    RIWAYAT.append({"tahap": label, "skrip": skrip, "status": status,
                    "detik": round(detik, 1)})
    print(f"\n--> {label}: {status} dalam {detik:.0f} s", flush=True)
"""),
        md("""
## 3. Teori — `theory_*.csv`

Teorema 1, rantai kestabilan Teorema 2, dan studi pembalikan (Catatan 2).
"""),
        code(r"""
tahap("teori", "run_theory.py", ["--n", THEORY_N, "--n-latent", 300])
"""),
        md("""
## 4. Simulasi terkontrol — `simulation_*.csv`

Lima eksperimen: `sim_main`, `sim_noise`, `sim_size`, `sim_scales`, `sim_free`.
"""),
        code(r"""
tahap("simulasi", "run_simulation.py", ["--reps", REPS, "--reps-small", REPS_SMALL])
"""),
        md("""
## 5. Faktorial utama dan ablasi — `grid_*.csv`

Tiga dataset × dua tabel. Pada `digits` argumen `--n` diabaikan karena
datasetnya memang hanya 1797 citra.
"""),
        code(r"""
for ds in ("digits", "mnist", "cifar10"):
    extra = [] if ds == "digits" else ["--n", N_MAIN]
    tahap(f"grid {ds} utama", "run_grid.py",
          ["--dataset", ds] + extra + ["--table", "main", "--log-every", 7])
    tahap(f"grid {ds} ablasi", "run_grid.py",
          ["--dataset", ds] + extra + ["--table", "ablation", "--log-every", 5])
"""),
        md("""
## 6. Stabilitas klaster — `stability_*.csv`

Stabilitas subsampling Ben-Hur dkk. dan pemilihan $k$ dari data. Himpunan
deskriptornya sama dengan Tabel 5 naskah.
"""),
        code(r"""
for ds in ("mnist", "cifar10"):
    tahap(f"stabilitas {ds}", "run_stability.py",
          ["--dataset", ds, "--n", N_MAIN, "--n-pairs", NPAIRS,
           "--descriptors", "msocd", "raw", "rank", "hist64", "lbp", "hog"])
"""),
        md("""
## 7. Skala penuh — `fullscale_*.csv`

Seluruh 70.000 citra MNIST dan 60.000 citra CIFAR-10. Hanya pada mode `"naskah"`.
"""),
        code(r"""
if IKUT_FULLSCALE:
    tahap("skala penuh MNIST", "run_fullscale.py",
          ["--dataset", "mnist", "--descriptors", "msocd", "raw", "rank", "lbp",
           "--conditions", "identity", "gamma_0.45", "per_image_gamma",
           "hist_equalisation"])
    tahap("skala penuh CIFAR-10", "run_fullscale.py",
          ["--dataset", "cifar10", "--descriptors", "msocd", "raw", "rank", "lbp",
           "--conditions", "identity", "gamma_0.45", "per_image_gamma",
           "hist_equalisation", "--no-confirm"])
else:
    print("dilewati: mode 'cepat' tidak menjalankan skala penuh")
"""),
        md("""
## 8. Ringkasan waktu
"""),
        code(r"""
ringkas = pd.DataFrame(RIWAYAT)
if not ringkas.empty:
    print(ringkas.to_string(index=False))
    print(f"\ntotal: {ringkas['detik'].sum() / 60:.1f} menit")
    gagal = ringkas[ringkas["status"] != "ok"]
    print(f"tahap gagal: {len(gagal)}")
"""),
        md("""
## 9. Verifikasi: apakah semua CSV yang diharapkan ada?

Daftar di bawah adalah tabel yang dikutip naskah. Setiap yang hilang akan
dilaporkan, sehingga tidak ada tahap yang terlupa.
"""),
        code(r"""
HARAP = [
    "theory_invariance", "theory_flip_bound", "theory_equivariance",
    "theory_equivariance_per_image",
    "simulation_raw", "simulation_summary", "simulation_theory_gap",
    "grid_digits_main", "grid_digits_ablation",
    "grid_mnist_main", "grid_mnist_ablation",
    "grid_cifar10_main", "grid_cifar10_ablation",
    "stability_mnist", "stability_cifar10",
]
if IKUT_FULLSCALE:
    HARAP += ["fullscale_mnist", "fullscale_mnist_confirm", "fullscale_cifar10"]

tables = REPO / "results" / "tables"
hilang, ada = [], []
for stem in HARAP:
    p = tables / f"{stem}.csv"
    (ada if p.exists() else hilang).append(stem)

print(f"{len(ada)}/{len(HARAP)} tabel tersedia")
for stem in hilang:
    print(f"  HILANG: {stem}.csv")

print()
for p in sorted(tables.glob("*.csv")):
    n = sum(1 for _ in p.open(encoding="utf-8")) - 1
    print(f"  {p.name:38s} {n:6d} baris  {p.stat().st_size / 1024:7.0f} KiB")

assert not hilang, f"tahap yang belum dijalankan: {hilang}"
print("\nOK: semua tabel yang dikutip naskah sudah ada.")
"""),
        md("""
## 10. Setelah CSV ada

Gambar, makro angka, dan pemeriksaan dijalankan terpisah:

```bash
python scripts/make_figures.py     # results/figures + paper/figures
python scripts/make_macros.py      # paper/numbers.tex dari CSV
python scripts/bundle_paper.py     # bundel Overleaf
python scripts/check_macros.py     # makro legal & lengkap
python scripts/smoke_compile.py    # benar-benar mengompilasi naskah
python scripts/verify_results.py   # klaim naskah vs tabel
```

Seluruh urutan itu juga ada di `06_reproduksi_paper.ipynb`, dan di terminal:

```bash
python experiments/run_all.py       # semua tahap, berurutan
```
"""),
        md("""
## 11. Pulihkan tabel naskah (hanya mode "cepat")

Sel ini wajib dijalankan bila `MODE = "cepat"`, karena mode itu menulis tabel
sampel kecil ke `results/tables/` dan menggantikan tabel yang dikutip naskah.
Bila notebook gagal sebelum sel ini, pulihkan dengan
`git checkout -- results/tables`.
"""),
        code(r"""
if MODE != "naskah":
    if CADANGAN.exists():
        dipulihkan = 0
        for p in CADANGAN.glob("*"):
            shutil.copy2(p, REPO / "results" / "tables" / p.name)
            dipulihkan += 1
        print(f"{dipulihkan} berkas tabel naskah dipulihkan dari {CADANGAN.name}/")
        print("silakan hapus folder cadangan itu bila sudah yakin.")
    else:
        print("tidak ada cadangan; tidak ada yang dipulihkan")
else:
    print("mode naskah: tabel yang dihasilkan memang tabel naskah, "
          "tidak ada yang perlu dipulihkan")

import pandas as pd
_df = pd.read_csv(REPO / "results" / "tables" / "grid_mnist_main.csv")
print(f"\ncek cepat: grid_mnist_main n = {_df.n.iloc[0]}, "
      f"msocd clean = {_df[_df.condition == 'identity'].groupby('descriptor')['acc'].mean()['msocd']:.3f}")
"""),
    ])


# --------------------------------------------------------------------------- #
# registry and writer
# --------------------------------------------------------------------------- #

BUILDERS = {
    "00_setup_dan_data": nb_setup,
    "01_tour_deskriptor": nb_descriptor,
    "02_verifikasi_teori": nb_theory,
    "03_simulasi": nb_simulation,
    "04_tolok_ukur": nb_benchmark,
    "05_skala_penuh_stabilitas": nb_fullscale,
    "06_reproduksi_paper": nb_paper,
    "07_produksi_csv": nb_produce,
}

KERNEL = {"display_name": "Python 3 (msocd)", "language": "python", "name": "python3"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="report differences without writing")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)

    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    names = args.only or list(BUILDERS)
    changed = 0
    for name in names:
        nb = BUILDERS[name]()
        nb.metadata["kernelspec"] = KERNEL
        nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
        # nbformat assigns a random cell id when one is missing, which would make
        # every rebuild differ from the file on disk.  Use a stable id instead so
        # that --check is meaningful and a rebuild produces an empty diff.
        for i, cell in enumerate(nb.cells):
            cell["id"] = f"cell-{i:03d}"
        path = NOTEBOOKS / f"{name}.ipynb"
        baru = nbformat.writes(nb, version=4) + "\n"
        # Read and write with explicit LF: Path.write_text would translate to
        # os.linesep on Windows, so the file on disk would never compare equal to
        # the string just generated and --check would report spurious changes.
        lama = (path.read_text(encoding="utf-8").replace("\r\n", "\n")
                if path.exists() else None)
        if lama == baru:
            print(f"  unchanged  {path.name}")
            continue
        changed += 1
        if args.check:
            print(f"  WOULD WRITE {path.name}")
        else:
            with path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(baru)
            print(f"  wrote      {path.name} ({len(nb.cells)} sel)")

    if args.check:
        print(f"\n{changed} notebook(s) would change")
    else:
        print(f"\n{len(names)} notebook(s) in {NOTEBOOKS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
