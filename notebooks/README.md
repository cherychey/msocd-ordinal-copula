# Notebook Jupyter

Delapan notebook: satu **memproduksi** tabel hasil, tujuh lainnya membacanya.
Notebook 00–06 memakai ukuran sampel kecil secara bawaan agar selesai dalam
hitungan menit; notebook 07 punya dua mode, cepat dan naskah.

| Notebook | Isi | Perkiraan waktu |
|---|---|---|
| `00_setup_dan_data.ipynb` | cek lingkungan, unduh + verifikasi MNIST/CIFAR-10, inspeksi dataset | < 1 menit |
| `01_tour_deskriptor.ipynb` | bedah MSOCD: tiga blok ordinal, piramida spasial, Teorema 1 | < 1 menit |
| `02_verifikasi_teori.ipynb` | Teorema 1, rantai kestabilan Teorema 2, Catatan 2 (tie) | ~1 menit |
| `03_simulasi.ipynb` | studi simulasi terkontrol, akurasi vs kebenaran diketahui | ~1 menit |
| `04_tolok_ukur.ipynb` | faktorial deskriptor × kondisi × algoritma pada MNIST/CIFAR-10 | 2–20 menit |
| `05_skala_penuh_stabilitas.ipynb` | 70.000 / 60.000 citra, stabilitas klaster, pemilihan *k* | 5–40 menit |
| `06_reproduksi_paper.ipynb` | bangun ulang gambar dan makro naskah, jalankan pemeriksa | < 1 menit |
| **`07_produksi_csv.ipynb`** | **satu-satunya yang menulis `results/tables/*.csv`** | 11 menit / ~90 menit |

> **Hanya notebook 07 yang menulis CSV.** Notebook lain membaca tabel yang sudah
> ada. CSV naskah dihasilkan oleh driver di `experiments/`, dan notebook 07
> memanggil driver itu satu per satu lalu memeriksa bahwa 15 tabel yang dikutip
> naskah benar-benar ada. Mode `"cepat"` (bawaan) memakai sampel kecil, jadi ia
> mencadangkan tabel naskah lebih dulu dan sel terakhirnya memulihkannya.

## Menjalankan di Visual Studio Code

1. Buka **folder** `MSOCD-Ordinal-Copula-Descriptor` di VS Code
   (`File > Open Folder...`), bukan berkas `.ipynb`-nya saja. Notebook mencari
   root repositori dengan menelusuri folder induk, jadi keduanya bekerja, tetapi
   membuka folder lebih praktis.
2. Pasang ekstensi **Jupyter** (Microsoft).
3. Klik pemilih kernel di kanan atas, pilih
   **`.venv\Scripts\python.exe`**. VS Code menemukannya otomatis karena
   `ipykernel` sudah terpasang di venv. Bila tidak muncul, jalankan
   `Python: Select Interpreter` dari command palette.
4. `Shift+Enter` per sel, atau **Run All**.

Bila venv belum ada:

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
```

## Menjalankan dari terminal

```bash
# menjalankan seluruh notebook lewat kernel, berurutan
python scripts/run_notebooks.py

# uji cepat dengan sampel kecil
python scripts/run_notebooks.py --quick

# satu notebook saja
python scripts/run_notebooks.py --only 01_tour_deskriptor
```

`scripts/run_notebooks.py` mengarahkan direktori konfigurasi Jupyter ke
`<repo>/.jupyter` supaya tidak mengubah setelan Jupyter global Anda.

Bila lingkungan Anda menolak membuat proses kernel (beberapa sandbox melakukannya,
dengan `OSError` sebelum sel pertama dijalankan), pakai mode cadangan yang
menjalankan seluruh sel kode di dalam satu interpreter — persis seperti *Run All*:

```bash
python scripts/run_notebooks.py --quick --in-process
```

## Mengubah sampel tanpa menyunting notebook

Ukuran sampel dapat ditimpa lewat variabel lingkungan, berguna untuk otomatisasi:

| Variabel | Bawaan | Dipakai di |
|---|---|---|
| `MSOCD_NB_REPS` | 40 | 03 (naskah: 200) |
| `MSOCD_NB_DATASET` | mnist | 04, 05 |
| `MSOCD_NB_N` | 2000 | 04 (naskah: 4000) |
| `MSOCD_NB_SUBSET` | 0 = seluruh dataset | 05 |
| `MSOCD_NB_NSTAB` | 4000 | 05 |
| `MSOCD_NB_NPAIRS` | 10 | 05 (naskah: 20) |

## Notebook dibangun, bukan disunting tangan

Berkas `.ipynb` dihasilkan oleh `scripts/build_notebooks.py`, sehingga prosa,
impor dan pemanggilan API tidak dapat saling menyimpang. Setelah mengubah
generator:

```bash
python scripts/build_notebooks.py            # tulis ulang notebooks/
python scripts/build_notebooks.py --check    # laporkan perubahan tanpa menulis
python scripts/run_notebooks.py --quick      # pastikan semuanya masih jalan
```

Bila Anda lebih suka menyunting `.ipynb` langsung di VS Code, jalankan
`--check` sebelum commit untuk melihat apakah perubahan Anda akan tertimpa pada
pembangunan berikutnya.
