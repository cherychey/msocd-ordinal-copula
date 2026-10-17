# Data hasil eksperimen

Semua angka di naskah berasal dari berkas di sini. Setiap gambar di `results/figures/`
dan `paper/figures/` juga dibangun dari berkas di sini oleh `scripts/make_figures.py`.

```
results/
├── tables/     18 CSV + 6 JSON meta  <- sumber semua angka dan gambar
├── figures/    21 PNG               <- hasil scripts/make_figures.py
└── logs/       log mentah tiap tahap (tidak di-commit)
```

Berkas di `tables/` **di-commit** ke git (total ~1,4 MB), jadi Anda bisa langsung
membukanya tanpa menjalankan eksperimen apa pun. Folder `logs/` tidak di-commit.

---

## 1. Inventaris

| Berkas | Baris | Dihasilkan oleh | Menjadi sumber |
|---|---:|---|---|
| `theory_invariance.csv` | 42 | `experiments/run_theory.py` | Tabel 1, Gambar `fig_invariance` |
| `theory_flip_bound.csv` | 48 | `experiments/run_theory.py` | Gambar `fig_flip_bound` |
| `theory_equivariance.csv` | 6 | `experiments/run_theory.py` | Gambar `fig_reversal` (kanan) |
| `theory_equivariance_per_image.csv` | 200 | `experiments/run_theory.py` | Gambar `fig_reversal` (kiri) |
| `simulation_raw.csv` | 10 520 | `experiments/run_simulation.py` | data per replikasi (diolah jadi ringkasan) |
| `simulation_summary.csv` | 133 | `experiments/run_simulation.py` | Tabel 2, Gambar `fig_simulation_*` |
| `simulation_theory_gap.csv` | 5 | `experiments/run_simulation.py` | jarak TV peta nada eksak vs 8-bit |
| `grid_digits_main.csv` | 352 | `experiments/run_grid.py --dataset digits` | Bagian 6.3 |
| `grid_mnist_main.csv` | 308 | `experiments/run_grid.py --dataset mnist` | Tabel 3, `fig_acc_heatmap_mnist`, `fig_invariance_gap_mnist` |
| `grid_cifar10_main.csv` | 308 | `experiments/run_grid.py --dataset cifar10` | Tabel 3, `fig_acc_heatmap_cifar10`, `fig_invariance_gap_cifar10` |
| `grid_mnist_ablation.csv` | 30 | `... --table ablation` | Tabel 4, `fig_ablation_mnist` |
| `grid_cifar10_ablation.csv` | 30 | `... --table ablation` | `fig_ablation_cifar10` |
| `grid_digits_ablation.csv` | 30 | `... --table ablation` | `fig_ablation_digits` |
| `stability_mnist.csv` | 12 | `experiments/run_stability.py --dataset mnist` | Tabel 5, `fig_stability_mnist` |
| `stability_cifar10.csv` | 12 | `experiments/run_stability.py --dataset cifar10` | Tabel 5, `fig_stability_cifar10` |
| `fullscale_mnist.csv` | 16 | `experiments/run_fullscale.py --dataset mnist` | Tabel 6, `fig_fullscale_mnist` |
| `fullscale_mnist_confirm.csv` | 8 | idem (k-means tepat + GMM) | Tabel 6 |
| `fullscale_cifar10.csv` | 16 | `experiments/run_fullscale.py --dataset cifar10` | Tabel 6, `fig_fullscale_cifar10` |
| `replication_mnist.csv` | 840 | `experiments/run_replication.py --dataset mnist` | Tabel 7 |
| `replication_mnist_summary.csv` | 14 | `scripts/analyse_replication.py` | Tabel 7, `fig_replication_ci` |
| `replication_cifar10.csv` | 840 | `experiments/run_replication.py --dataset cifar10` | Tabel 7 |
| `replication_cifar10_summary.csv` | 14 | `scripts/analyse_replication.py` | Tabel 7, `fig_replication_ci` |
| `replication_ablation_mnist.csv` | 600 | `... --descriptors msocd msocd_global ...` | Tabel 4 |
| `replication_ablation_mnist_summary.csv` | 10 | `scripts/analyse_replication.py` | Tabel 4, Bagian 6.5 |

Setiap CSV dari keluarga `grid_*`, `fullscale_*`, `stability_*` dan `replication_*` punya
pendamping `<nama>.meta.json` berisi protokolnya: ukuran sampel, bentuk citra, jumlah
klaster, daftar deskriptor/kondisi/back-end, konfigurasi embedding, seed, waktu jalan, dan
versi paket yang dipakai. Empat berkas `theory_*` berbagi satu `theory.meta.json`,
dan tiga berkas simulasi berbagi `simulation.meta.json`.

> **Periksa `embedding` di meta.json.** Berkas itu mencatat apakah PCA di-whitening.
> Naskah Bagian 5.4 memakai `whiten: false`; tabel yang mencatat `true` dihasilkan
> dengan protokol yang berbeda dan tidak boleh dicampur. `scripts/verify_results.py`
> memeriksa ini untuk setiap tabel yang dikutip naskah.

### Keluarga `replication_*`: satu-satunya tabel dengan ketidakpastian

`grid_*` berisi satu angka per sel, tanpa interval. `replication_*` mengulang desain yang
lebih sempit atas **20 subsampel independen** dan menyusun kontrasnya **berpasangan** di
dalam tiap replikasi, sehingga ragam subsampel saling menghapus:

```
deg_r = ACC_r(identity) - mean_tone ACC_r(tone)
```

`replication_*_summary.csv` memuat, per (deskriptor, back-end):
`acc_clean_mean` beserta `acc_clean_lo/hi` (bootstrap persentil 95%), `deg_mean`,
`deg_lo`, `deg_hi`, `deg_p_wilcoxon` (uji peringkat bertanda dua sisi), dan
`deg_significant` (`p < 0.05`).

Aturan baca: **interval yang memuat nol berarti efek itu tidak dapat dibedakan dari
derau** oleh desain ini, sebesar apa pun angkanya terlihat di `grid_*`.

---

## 2. Kamus kolom

### Keluarga `grid_*` dan `fullscale_*` (15 kolom, satu baris = satu sel percobaan)

| Kolom | Arti |
|---|---|
| `dataset` | nama dataset, mis. `mnist[n=3995]` |
| `descriptor` | nama pendek deskriptor, mis. `msocd`, `hog`, `rank` |
| `descriptor_label` | label untuk tabel/gambar |
| `condition` | kondisi fotometrik, mis. `identity`, `gamma_0.45`, `per_image_gamma` |
| `clusterer` | back-end klastering: `kmeans`, `gmm`, `ward`, `spectral`, `minibatch` |
| `n` | jumlah citra pada sel itu |
| `k` | jumlah klaster yang diminta (jumlah kelas sebenarnya) |
| `dim_raw` | dimensi fitur mentah deskriptor |
| `dim_emb` | dimensi setelah standardisasi + PCA |
| **`acc`** | akurasi terbaik setelah pencocokan Hungarian — **indeks utama** |
| `nmi` | normalised mutual information |
| `ari` | adjusted Rand index |
| `n_clusters_found` | jumlah klaster yang benar-benar terbentuk |
| `time_features_s` | detik untuk ekstraksi fitur + embedding |
| `time_cluster_s` | detik untuk klastering |

Contoh memuat dan memakai:

```python
import pandas as pd

df = pd.read_csv("results/tables/grid_mnist_main.csv")

# ACC rata-rata tiap deskriptor pada kondisi bersih
print(df[df.condition == "identity"].groupby("descriptor")["acc"].mean().round(3))

# tabel deskriptor x kondisi (seperti Tabel 3)
print(df.pivot_table(index="descriptor", columns="condition", values="acc").round(3))
```

### `simulation_raw.csv` (13 kolom, satu baris = satu replikasi x peta nada x deskriptor)

`experiment`, `replication`, `tone`, `sigma`, `n_per_class`, `descriptor`, `clusterer`,
`acc`, `nmi`, `ari`, `theory_tv_gap`, `k_selected`, `k_true`.

`theory_tv_gap` adalah jarak variasi total antara histogram pola blok dari citra
yang dipetakan secara riil dan versi 8-bit-nya — penghubung langsung ke Teorema 2.

### `simulation_summary.csv` (21 kolom, satu baris = satu sel agregat)

`experiment` (`sim_main`, `sim_noise`, `sim_size`, `sim_scales`, `sim_free`), `tone`,
`sigma`, `n_per_class`, `descriptor`, `clusterer`, lalu untuk tiap indeks:
`acc_mean`, `acc_sd`, `acc_lo`, `acc_hi`, `acc_n` (idem untuk `nmi` dan `ari`).
`*_lo`/`*_hi` adalah interval bootstrap persentil 95% antar replikasi.

```python
sim = pd.read_csv("results/tables/simulation_summary.csv")
main = sim[sim.experiment == "sim_main"]
print(main.pivot_table(index="descriptor", columns="tone", values="acc_mean").round(3))
```

### `theory_*.csv`

| Berkas | Kolom |
|---|---|
| `theory_invariance.csv` | `descriptor`, `map`, `exact_max_abs`, `exact_mean_abs`, `quant_max_abs`, `quant_mean_abs`, `quant_mean_rel` — `exact_*` adalah peta bernilai riil (Teorema 1, harus 0 untuk ordinal), `quant_*` adalah versi 8-bit |
| `theory_flip_bound.csv` | `eps`, `tv`, `change_rate`, `p_ambiguous`, `union_bound`, `density_bound`, `kind` (`noise`/`quantise`), `source` (`iid_uniform`/`texture`/`mnist`) |
| `theory_equivariance.csv` | `case` (`mnist_8bit`/`tie_free_synthetic`), `scale`, `bop_reversal_err`, `exc_reversal_err`, `rac_invariance_err`, `ent_invariance_err` |
| `theory_equivariance_per_image.csv` | `tie_free_fraction`, `tv_unrestricted`, `tv_tie_free_only` (200 citra MNIST) |

### `stability_*.csv` (13 kolom)

`dataset`, `descriptor`, `condition`, `n`, `stability_mean_ari`, `stability_sd_ari`,
`stability_pairs`, `k_selected`, `k_true`, `k_correct`, `silhouette_at_selected`,
`acc_at_selected_k`, `n_features_raw`.

---

## 3. Membangun ulang gambar dari CSV

```bash
python scripts/make_figures.py                    # semua gambar
python scripts/make_figures.py --only invariance simulation   # sebagian saja
```

Skrip menulis ke `results/figures/` **dan** menyalin ke `paper/figures/`, karena
`main.tex` merujuk `figures/...` relatif terhadap folder `paper/`.

`fig_examples.png` adalah pengecualian: ia menggambar contoh citra MNIST langsung
dan tidak memerlukan CSV, hanya `data/raw/mnist.npz`.

## 4. Membangun ulang CSV dari nol

```bash
python scripts/download_data.py        # MNIST + CIFAR-10, checksum diverifikasi
python experiments/run_all.py          # semua tahap, BERURUTAN (jangan paralel)
```

Atau satu tahap saja, misalnya:

```bash
python experiments/run_grid.py --dataset mnist --n 4000 --table main
python experiments/run_simulation.py --reps 200 --reps-small 100
```

Jangan menjalankan beberapa driver sekaligus: back-end `ward` dan `spectral`
mengalokasikan matriks $O(n^2)$, dan empat driver bersamaan memperlambat setiap
tahap dari 6 detik menjadi 214 detik per sel pada $n = 8000$.
