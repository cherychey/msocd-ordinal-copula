## 2026-12-30 - rilis v1.1.0: revisi JVCI dan penguatan bukti

Rilis ini menyiapkan artefak untuk submisi ke *Journal of Visual Communication and
Image Representation* (Elsevier). Naskah kini memakai kelas `elsarticle`, dengan
highlights, cover letter, dan deklarasi AI/funding yang diperbarui; pernyataan
funding kontrak dihapus karena penelitian tidak menerima dana eksternal.

Analisis baru: 48 uji berpasangan MSOCD terhadap pesaing (koreksi Holm), simulasi
kontrol MSOCD-Q8 yang memisahkan invariansi dari struktur lokal, baseline
autoencoder MLP pada MNIST/CIFAR-10, batas stabilitas histogram exceedance, dan
catatan CLT multivariat. Prosa naskah dan suplemen juga disunting ulang agar lebih
alami dan tidak kaku. Semua klaim angka tetap dihasilkan dari CSV melalui
`scripts/make_macros.py`.

---

## 2026-12-29 - uji tekanan kurva nada per gambar, dan penamaan ulang blok korelasi

Menanggapi penolakan CSSC (manuscript 264328188), naskah tidak lagi memakai nama
"Ordinal--Copula": blok ketiga adalah korelasi peringkat dengan delapan
pergeseran, dan naskah kini menyatakan secara eksplisit bahwa tidak ada model
kopula parametrik yang diestimasi. Nama metode menjadi Multi-Scale
Ordinal--Correlation Descriptor (akronim MSOCD tetap).

Dua distorsi monoton baru ditambahkan ke `src/msocd/distortions.py`:
`per_image_logistic` (kurva logistik acak per gambar) dan `per_image_spline`
(spline monoton acak per gambar). `experiments/run_practical.py` menjalankan
7 deskriptor x 3 kondisi x 4 back-end klastering pada 4000 citra MNIST dan
CIFAR-10, menghasilkan `results/tables/practical_{mnist,cifar10}.csv` beserta
meta-nya. Hasilnya campuran dan dilaporkan apa adanya: di MNIST kurva logistik
per gambar membuat MSOCD paling stabil (degradasi 0.002), tetapi di CIFAR-10
keunggulan itu tidak berulang (degradasi 0.032).

---

## 2026-10-17 (lanjutan) — `fullscale_mnist` dijalankan ulang dengan `n_init=50`

`fullscale_mnist.csv` dan `fullscale_mnist_confirm.csv` terakhir dibuat 10
Oktober, yaitu **sebelum** `n_init` diubah dari 10 ke 50. Baris `kmeans` di
tabel konfirmasi karena itu memakai setelan lama, bertentangan dengan klaim
Bagian 5.5 bahwa seluruh naskah memakai `n_init=50`.

Kedua tabel dijalankan ulang (7,2 menit). Angka yang berubah hanya dua, keduanya
di tabel konfirmasi:

| | lama (n_init=10) | baru (n_init=50) |
|---|---:|---:|
| rank, kmeans | 0.459 | 0.472 |
| lbp, kmeans | 0.310 | 0.294 |

MSOCD (0.558 kmeans), raw (0.488), dan seluruh baris GMM tidak berubah: dengan
50 restart, k-means menemukan partisi yang sama. Tabel mini-batch tidak terpengaruh
karena `MiniBatchKMeans` memakai `n_init` sendiri, yang tidak diubah.

`fullscale_cifar10.csv` tidak dijalankan ulang: ia hanya berisi baris
mini-batch, yang tidak memakai `_kmeans`.

---
# Catatan perubahan pada hasil

Berkas ini mencatat setiap perubahan yang **mengubah isi `results/tables/*.csv`**,
karena angka di naskah diturunkan langsung dari berkas itu dan pergeseran yang
tidak tercatat membuat dua versi tabel tidak dapat dibandingkan.

---

## 2026-10-17 â€” studi replikasi, `n_init=50`, dan dua klaim yang ditarik

Tiga hal berubah bersamaan, dan yang ketiga mengubah isi naskah.

### 1. `n_init` k-means 10 â†’ 50

Dengan `n_init=10` (bawaan scikit-learn), sebaran ACC antar-restart pada
subsampel 4000 citra mencapai 0.03 pada MNIST â€” sebesar efek tone map yang ingin
diukur naskah. Naik ke 50. Seluruh tabel grid, ablasi dan stabilitas dijalankan
ulang; waktu jalan k-means naik sekitar dua kali.

### 2. Studi replikasi (`replication_*.csv`)

Tabel baru, dan satu-satunya di repositori ini yang memuat ketidakpastian:

| Berkas | Isi |
|---|---|
| `replication_mnist.csv` | 20 subsampel independen Ã— 7 deskriptor Ã— 3 kondisi Ã— 2 back-end |
| `replication_mnist_summary.csv` | mean, interval bootstrap 95%, uji Wilcoxon per sel |
| `replication_cifar10.csv` / `_summary.csv` | idem untuk CIFAR-10 |
| `replication_ablation_mnist.csv` / `_summary.csv` | 20 subsampel Ã— 10 varian ablasi |

Kontrasnya **berpasangan di dalam tiap replikasi**
(`deg_r = ACC_r(clean) âˆ’ mean_tone ACC_r(tone)`), sehingga ragam subsampel
saling menghapus.

### 3. Yang ditarik dari naskah

Tabel ablasi versi satu-run (n=4000, satu undian klastering) menyatakan bahwa
varian *block-patterns-only* mengalahkan descriptor penuh, 0.572 lawan 0.489 â€”
selisih 0.083 yang sudah ditulis sebagai bukti bahwa korelasi peringkat kurang
berjasa. Dengan 20 replikasi selisihnya **0.026 dan intervalnya tumpang-tindih**
(`bop` lo 0.543 â‰¤ penuh hi 0.546). Klaim itu ditarik, begitu pula rekomendasi
memakai satu atau dua skala: keempat jumlah skala tidak dapat dibedakan.

Yang tetap: piramida spasial (0.532 lawan 0.370 tanpa piramida, interval tidak
berdekatan), keharusan ketiga blok dipakai bersama (`exc` 0.419, `rac` 0.308),
dan â€” berlawanan dengan run tunggal â€” piramida 1+2 **lebih buruk** (0.499),
sehingga level-4 justru berjasa di MNIST.

Pada data riil, efek tone map yang dapat dibedakan dari nol hanyalah milik
deskriptor tanpa mekanisme invariansi, dan besarnya paling banyak 0.012:

| | MNIST (kmeans) | CIFAR-10 (kmeans) |
|---|---|---|
| MSOCD | âˆ’0.000, p=0.90 | +0.003, p=0.20 |
| HOG | +0.012, p=0.12 | +0.003, p=0.47 |
| raw | +0.003, p=0.63 | **+0.012, p=0.0001** |
| randproj | +0.009, p=0.09 | **+0.011, p=0.001** |

### Tabel yang berubah pada run ini

`grid_{digits,mnist,cifar10}_{main,ablation}`, `stability_{mnist,cifar10}`,
ditambah enam berkas `replication_*` yang baru. `theory_*`, `simulation_*` dan
`fullscale_*` tidak disentuh (tidak memakai k-means dengan `n_init`, atau tidak
memakai k-means sama sekali).

---

## 2026-10-11 â€” protokol dijadikan konsisten (`whiten=false`)

`experiments/run_grid.py` dan `experiments/run_stability.py` masih meneruskan
`whiten=True` ke `EmbeddingConfig`, sedangkan `run_simulation.py`,
`run_fullscale.py` dan seluruh notebook memakai `whiten=False` â€” dan naskah
Bagian 5.4 menyatakan whitening **mati**. Enam tabel dihasilkan dengan protokol
yang berbeda dari yang diklaim naskah; keduanya diperbaiki dan dijalankan ulang.

Dua run ini **bukan dua run setara dari protokol yang sama**; yang berubah adalah
sebuah langkah tetap, sehingga pergeseran hampir selalu bertanda sama:

| | MNIST | CIFAR-10 |
|---|---:|---:|
| rata-rata \|Î”ACC\| per sel (308 sel) | 0.080 | 0.031 |
| maksimum | 0.345 | 0.106 |
| rata-rata bertanda | +0.064 | +0.029 |
| rata-rata bertanda, Ward | +0.113 | +0.042 |
| rata-rata bertanda, GMM | +0.013 | +0.006 |

Pergeseran positif di semua back-end konsisten dengan mekanisme yang diketahui:
whitening memperbesar bin histogram yang hampir kosong. Karena itu perbedaan ini
**tidak boleh** dipakai sebagai perkiraan variasi antar-run; untuk itu lihat
`replication_*.csv`.

Perbaikan lain pada run yang sama:

- `acc_at_selected_k` di `run_stability.py` kini selalu diisi. Sebelumnya `NaN`
  kecuali `k_selected` sama dengan jumlah kelas, dan karena tidak ada deskriptor
  yang memilih `k = 10`, kolom itu kosong di seluruh baris.
- Caption Tabel 6: kolom "tone maps" diklaim rata-rata delapan kondisi padahal
  isinya satu kondisi. Kini benar-benar rata-rata atas tiga kondisi yang
  dijalankan pada skala penuh.

### Membandingkan dua run

```bash
git show <commit>:results/tables/grid_mnist_main.csv > /tmp/lama.csv
python scripts/compare_runs.py --old /tmp/lama.csv \
                               --new results/tables/grid_mnist_main.csv
```

`compare_runs.py` mencetak rata-rata bertanda dan sebarannya; tanda yang konsisten
pada hampir semua sel berarti perubahan protokol, bukan derau.
