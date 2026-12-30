# MSOCD — Multi-Scale Ordinal–Correlation Descriptor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23614827.svg)](https://doi.org/10.5281/zenodo.23614827)

Descriptor fitur citra **tanpa pelatihan** yang **invarian eksak** terhadap setiap peta
kecerahan yang naik tegas (*strictly increasing tone map*), untuk klastering citra yang
tahan terhadap variasi fotometrik.

Versi terbaru yang diarsipkan: **v1.1.0**, DOI konsep [10.5281/zenodo.23614827](https://doi.org/10.5281/zenodo.23614827).

Repositori ini adalah artefak lengkap untuk naskah

> **Invariance Is Not Free: A Multi-Scale Ordinal–Correlation Descriptor for Photometrically
> Robust Clustering**
> H. S. Husain, U. Wijayanti, F. Agustina — *Journal of Visual Communication and Image Representation* (naskah disiapkan untuk dikirim).

Setiap angka di dalam naskah dihasilkan otomatis dari tabel CSV di `results/tables/`,
sehingga teks tidak mungkin menyimpang dari hasil eksperimen.

---

## 1. Ide pokok

Normalisasi fotometrik (gamma, histogram equalisation, peregangan kontras per-citra)
rutin diterapkan sebelum citra dideskripsikan — padahal deskriptor yang dipakai
(piksel mentah, histogram intensitas, HOG, energi Gabor) **tidak invarian** terhadap
normalisasi itu. Dua langkah tersebut saling merugikan.

MSOCD dibangun **hanya** dari statistik peringkat (*rank*) intensitas lokal:

| Blok | Isi | Dimensi per sel |
|---|---|---|
| `bop` | histogram 24 pola ordinal blok 2×2 | 24 |
| `exc` | histogram jumlah tetangga yang melebihi pusat, 0…8 | 9 |
| `rac` | korelasi peringkat dengan 8 pergeseran satuan (*rank correlogram*) | 8 per skala |
| `ent` | entropi permutasi dari histogram `bop` | 1 per skala |

Ketiga blok dievaluasi pada **keluarga skala diadik** `s ∈ {1, 2, 4}` dan **piramida
spasial** `L ∈ {1, 2, 4}`. Piramida spasial adalah keputusan desain paling berpengaruh:
tanpanya, ACC pada MNIST turun dari 0,562 ke 0,364.

Karena setiap koordinat hanya bergantung pada **urutan** intensitas, MSOCD invarian
eksak terhadap `g` naik tegas apa pun — gamma, log, sigmoid, afin, histogram
equalisation, spline monoton acak per-citra.

---

## 2. Teori

**Teorema 1 (invarian eksak).** Untuk setiap `g: ℝ → ℝ` naik tegas dan setiap citra `I`,
`MSOCD(g(I)) = MSOCD(I)` koordinat demi koordinat. (Terbukti; diverifikasi numerik
dengan galat `0.0`.)

**Teorema 2 (kestabilan).** Jika `‖I − Ĩ‖∞ ≤ ε` maka

```
‖p̂ − p̃‖_TV  ≤  laju perubahan pola  ≤  P[A_ε]
```

dengan `A_ε` = kejadian sebuah blok memuat pasangan intensitas berjarak `≤ 2ε`.

**Akibat 1.** Jika keempat intensitas blok i.i.d. dengan densitas dibatasi `M`, maka
`‖p̂ − p̃‖_TV ≤ min(1, 24 M ε)`.

**Catatan 2 (peta menurun).** Untuk `g` turun tegas, deskriptor bersifat *equivarian*,
bukan invarian: pola blok dipetakan ke pembalikannya. Kesetaraan eksak hanya berlaku
pada blok tanpa nilai kembar (*tie*); sisanya dikendalikan oleh fraksi blok bebas-tie,
yang korelasinya `−0.862` dengan simpangan terukur pada MNIST.

Semua klaim ini diperiksa numerik oleh `experiments/run_theory.py`, dan rantai
pertidaksamaan Teorema 2 diverifikasi titik demi titik.

---

## 3. Hasil utama

Simulasi terkontrol (6 kelas tekstur, 200 replikasi) adalah uji yang paling tegas karena
tidak ada deskriptor pesaing yang dinormalisasi:

| ACC rata-rata | bersih | γ=0,45 | hist. eq. | γ per-citra | a·u^γ+b per-citra |
|---|---|---|---|---|---|
| **MSOCD** | **0,878** | **0,875** | **0,880** | **0,878** | **0,878** |
| LBP multi-radius | 0,619 | 0,619 | 0,621 | 0,611 | 0,614 |
| Piksel peringkat | 0,348 | 0,350 | 0,348 | 0,350 | 0,350 |
| Piksel mentah | 0,323 | 0,324 | 0,349 | 0,247 | 0,258 |

Pada tolok ukur nyata (subsampel 4000 citra, rata-rata 4 algoritma klastering):

| ACC rata-rata | MNIST bersih | MNIST peta monoton | CIFAR-10 bersih | CIFAR-10 peta monoton |
|---|---|---|---|---|
| MSOCD | 0,493 | 0,507 | 0,219 | 0,215 |
| HOG | 0,546 | 0,534 | 0,218 | 0,219 |
| Piksel mentah | 0,407 | 0,383 | 0,177 | 0,175 |

**Intinya:** yang menentukan peringkat di bawah fotometri tak diketahui bukan akurasi pada
citra bersih, melainkan **seberapa besar invariansi yang terpasang di dalam deskriptor**:
MSOCD dan piksel-peringkat invarian eksak, HOG invarian aproksimatif lewat normalisasi blok
L2-Hys, sedangkan piksel mentah / histogram intensitas / LBP tidak punya mekanisme apa pun
dan merekalah yang paling banyak kehilangan. Kontrol negatif (inversi, gain saturasi, derau)
menunjukkan MSOCD juga gagal di sana — sesuai prediksi teori, bukan tanda kelemahan.

Ablasi menemukan arah perbaikan yang jelas: membatasi piramida ke level 1+2 menaikkan ACC
MNIST dari 0,568 ke **0,841**, karena sel level-4 pada citra 28×28 hanya berisi 36 blok dan
histogram 24-bin dari 36 sampel hampir seluruhnya derau. Kami melaporkan potensi ini alih-alih
memakainya, agar tidak melakukan penyetelan pada tolok ukur.

Lihat `paper/main.tex` untuk tabel, gambar, dan pembahasan lengkap.

---

## 4. Instalasi

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # opsional, memasang paket msocd
```

Diperlukan Python ≥ 3.10. Tidak ada GPU dan tidak ada dependensi pembelajaran mesin.

---

## 5. Reproduksi lengkap

```bash
# 1. unduh dan verifikasi MNIST + CIFAR-10 (checksum MD5 diperiksa)
python scripts/download_data.py

# 2. jalankan semua eksperimen (bagian 6 naskah)
python experiments/run_all.py

# 3. bangun gambar dan makro angka untuk naskah
python scripts/make_figures.py
python scripts/make_macros.py

# 4. uji
python -m pytest tests -q

# 5. periksa konsistensi naskah terhadap hasil
python scripts/check_macros.py      # makro terdefinisi + namanya legal untuk TeX + rujukan resolve
python scripts/verify_results.py    # setiap klaim substantive diturunkan ulang dari CSV
python scripts/smoke_compile.py     # benar-benar mengompilasi naskah (kelas stub)
```

> **Nama makro LaTeX tidak boleh mengandung angka.** TeX mengakhiri kontrol-sekuens
> pada karakter non-huruf pertama, jadi `\ablK1MnistClean` dibaca sebagai `\ablK`
> diikuti teks `1MnistClean`. Kesalahan ini pernah lolos ke submisi sungguhan dan
> menghasilkan `Missing \begin{document}` plus seratus error turunan;
> `check_macros.py` sekarang menolaknya, dan `smoke_compile.py` menangkapnya juga.

### Mengirim naskah ke Overleaf

`main.tex` mengambil angkanya dari `numbers.tex` lewat `\input{numbers}`. Bila
berkas itu tidak ikut ter-upload, kompilasi berhenti dengan
`LaTeX Error: File 'numbers.tex' not found`. Untuk menghindarinya:

```bash
python scripts/bundle_paper.py      # -> paper/overleaf/ dan paper/overleaf.zip
```

Bundel itu menyalin-tempel isi `numbers.tex` ke dalam `main.tex`, menyalin hanya
gambar yang benar-benar dirujuk, dan menyertakan panduan unggah. Unggah
`paper/overleaf.zip` lewat *New Project → Upload Project* lalu compile dengan
pdfLaTeX. Naskah memakai kelas `article` standar (format bebas Wiley), jadi tidak
diperlukan berkas kelas jurnal tambahan.

**Penting — jalankan tahap secara berurutan, jangan paralel.** Back-end klastering
`ward`, `average` dan `spectral` mengalokasikan matriks $O(n^2)$; menjalankan empat
driver sekaligus memperlambat setiap tahap lebih dari satu orde besaran (terukur:
6 detik menjadi 214 detik per sel pada $n=8000$).

Di Windows, `scripts/run_pipeline.ps1` menjalankan seluruh urutan dengan benar.
Jika execution policy memblokirnya:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -NMain 4000
```

`run_all.py` menerima `--only` untuk menjalankan satu tahap dan `--quick` untuk
verifikasi pipeline yang cepat.

### Jalur notebook (disarankan untuk eksplorasi)

Bila Anda lebih suka bekerja di Visual Studio Code daripada terminal, folder
`notebooks/` berisi tujuh notebook yang menuntun dari pemeriksaan lingkungan
sampai reproduksi angka naskah:

```bash
pip install -r requirements-dev.txt      # ipykernel + nbformat/nbconvert/nbclient
python scripts/build_notebooks.py        # menghasilkan notebooks/*.ipynb
```

Lalu buka folder repo di VS Code dan pilih kernel `.venv\Scripts\python.exe`.
Rinciannya di `notebooks/README.md`. Notebook yang sama dapat dijalankan
headless untuk memastikan tidak ada sel yang error:

```bash
python scripts/run_notebooks.py --quick          # lewat kernel
python scripts/run_notebooks.py --quick --in-process   # cadangan tanpa kernel
```

### Peta skrip

| Perintah | Menghasilkan |
|---|---|
| `experiments/run_theory.py` | `theory_invariance.csv`, `theory_flip_bound.csv`, `theory_equivariance*.csv` |
| `experiments/run_simulation.py` | `simulation_raw.csv`, `simulation_summary.csv` |
| `experiments/run_grid.py --dataset {digits,mnist,cifar10}` | `grid_<dataset>_{main,ablation}.csv` |
| `experiments/run_fullscale.py --dataset {mnist,cifar10}` | `fullscale_<dataset>*.csv` |
| `experiments/run_stability.py --dataset {digits,mnist,cifar10}` | `stability_<dataset>.csv` |
| `experiments/run_replication.py --dataset {mnist,cifar10}` | `replication_<dataset>.csv` |
| `experiments/run_practical.py --dataset {mnist,cifar10}` | `practical_<dataset>.csv` (per-image tone curves) |
| `experiments/run_invariance_control.py` | `invariance_control_{raw,summary}.csv` (kuantisasi tetap vs MSOCD) |
| `experiments/run_learned_baseline.py --dataset {mnist,cifar10}` | `learned_baseline_<dataset>.csv` (autoencoder MLP) |
| `scripts/analyse_replication.py` | `replication_*_summary.csv` (mean, CI bootstrap, uji Wilcoxon) |
| `scripts/analyse_pairwise.py` | `replication_pairwise_summary.csv` (uji berpasangan MSOCD vs pesaing, koreksi Holm) |
| `scripts/build_notebooks.py` | `notebooks/*.ipynb` |
| `scripts/run_notebooks.py` | menjalankan semua notebook dan melaporkan kegagalan sel |

> **Mengapa ada dua keluarga tabel.** `grid_*` berisi satu angka per sel, tanpa
> ketidakpastian. `replication_*` mengulang desain yang lebih sempit atas 20
> subsampel independen dengan kontras **berpasangan** di dalam tiap replikasi,
> sehingga ragam subsampel saling menghapus; hanya tabel inilah yang memuat
> interval kepercayaan, dan hanya tabel inilah yang dipakai untuk menyatakan
> sebuah efek "signifikan" (lihat `results/README.md`).

---

## 6. Struktur repositori

```
src/msocd/
  descriptors.py   MSOCD: blok ordinal, piramida spasial, keluarga skala
  baselines.py     pesaing: piksel mentah, peringkat, histogram, LBP, HOG, Gabor, proyeksi acak
  clustering.py    Embedder (standardisasi + PCA) dan empat back-end klastering
  metrics.py       ACC (Hungarian), NMI, ARI, jarak variasi total, P[A_ε]
  theory.py        verifikasi Teorema 1 & 2 serta Catatan 2
  stability.py     stabilitas subsampling (Ben-Hur dkk.) dan interval bootstrap
  distortions.py   baterai perturbasi fotometrik
  datasets.py      tekstur sintetik, digits, MNIST, CIFAR-10
  registry.py      nama deskriptor yang stabil untuk tabel dan gambar
notebooks/         tujuh notebook Jupyter (dibangun oleh scripts/build_notebooks.py)
experiments/       driver tiap tabel
scripts/           unduh data, gambar, makro, notebook, shim pip
tests/             120 unit test
paper/             main.tex, references.bib, numbers.tex, figures/
results/           tables/ (CSV + meta), figures/ (PNG), logs/
```

---

## 7. API singkat

```python
import numpy as np
from msocd import MSOCD

X = np.random.default_rng(0).integers(0, 256, size=(8, 28, 28)).astype(np.uint8)
desc = MSOCD(n_scales=3, pyramid_levels=(1, 2, 4))
Z = desc.fit_transform(X)          # (8, 1578)
print(desc.describe())

# Invarian eksak: peta naik tegas tidak mengubah fitur sama sekali.
Xg = (X / 255.0) ** 0.45
assert np.array_equal(desc.transform(Xg), Z)
```

---

## 8. Lisensi dan sitasi

Kode dirilis di bawah lisensi MIT (lihat `LICENSE`). Data MNIST dan CIFAR-10 tidak
diredistribusikan; keduanya diunduh dari sumber aslinya dan diverifikasi checksum-nya.
Format sitasi tersedia di `CITATION.cff`.
