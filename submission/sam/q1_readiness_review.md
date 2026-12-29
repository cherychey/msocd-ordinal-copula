# Audit kesiapan Q1 — *Statistical Analysis and Data Mining: The ASA Data Science Journal*

Tanggal audit: 30 Desember 2026
Naskah: *Invariance Is Not Free: A Multi-Scale Ordinal–Correlation Descriptor for Photometrically Robust Clustering*
Penulis: Husty Serviana Husain, Utari Wijayanti, Fitriani Agustina

## 1. Status kuartil jurnal

Tidak ada satu label "Q1" yang berlaku untuk semua basis data. Untuk jurnal ini sumber-sumber yang tersedia berbeda:

| Metrik | Nilai |
|---|---|
| Journal Impact Factor (JCR 2025, Wiley) | 1.1 |
| JIF Quartile — Statistics & Probability | Q3 (100/170) |
| JIF Quartile — Computer Science, Artificial Intelligence | Q4 (180/210) |
| JIF Quartile — Computer Science, Interdisciplinary Applications | Q4 (165/185) |
| CiteScore (Scopus, Wiley) | 4.7 |
| CiteScore Quartile — Statistics and Probability | Q1 (44/303) |
| SJR 2025 (Scimago) | 0.511, Q2 |
| Acceptance rate (Wiley) | 6% |
| Median submission-to-first-decision (Wiley) | 4 hari |

Kesimpulan: jika "Q1" yang dimaksud adalah JCR Clarivate, jurnal ini bukan Q1 (Q3 di Statistics & Probability). Jurnal ini Q1 hanya pada peringkat CiteScore Scopus. Status SJR-nya Q2.

Sumber:
- Wiley journal page: <https://onlinelibrary.wiley.com/journal/19321872a?af=R>
- Author guidelines: <https://onlinelibrary.wiley.com/page/journal/19321872/homepage/forauthors.html>
- LetPub journal detail (JCR 2025/2026): <https://www.letpub.jp/index.php?journalid=10150&page=journalapp&view=detail>
- SCImago: <https://www.scimagojr.com/journalsearch.php?q=16900154710&tip=sid>

## 2. Kesesuaian dengan ruang lingkup jurnal

Ruang lingkup resmi jurnal menekankan bahwa jurnal ini "primarily a statistical journal focusing on novelty, intellectual importance, and relevance in current topics of contemporary research in statistics, statistical machine learning, and statistical data mining", dan bahwa metodologi "are expected to have been developed to the point that their key general properties can be established and their applicability can be assessed". Publikasi terbaru 2026 yang terlihat di OpenAlex kebanyakan berupa metode statistika (misalnya penalized SVM, Bayesian forecast combination, covariance-supervised PCA, tensor quantile regression), bukan studi deskriptor citra.

Naskah kita adalah studi representasi citra + benchmark yang jujur, dengan satu proposisi CLT yang bersifat standar. Ini lebih dekat ke *image representation / reproducible empirical evaluation* daripada *new statistical methodology*. Jadi kesesuaian dengan SAM lemah, terutama pada kriteria novelty dan intellectual importance.

## 3. Penilaian terhadap standar Q1/SAM

| Kriteria | Skor | Alasan |
|---|---:|---|
| Kebaruan dan signifikansi metodologis | 2/5 | MSOCD menggabungkan statistik ordinal yang sudah dikenal (pola blok, LBP/eksedansi, korelasi peringkat) dengan skema multi-skala. Proposisi estimator memakai CLT standar; bukan metode inferensi baru yang dikembangkan dan divalidasi di sini. Reviewer CSSC sudah menunjuk kelemahan yang sama. |
| Ketelitian teoretis | 3/5 | Teorema invariansi eksak dan batas stabilitas cukup meyakinkan. Proposition 1 hanya proof sketch; asumsi stasioneritas dan alpha-mixing tidak diperiksa pada citra; konsistensi block bootstrap disebut dengan syarat tambahan tanpa bukti atau studi cakupan. |
| Kekuatan bukti data nyata | 2/5 | Hanya MNIST dan CIFAR-10 sebagai tolok ukur utama, ditambah benchmark kecil dan simulasi. Pembanding yang dipakai klasik; naskah sendiri mengakui representasi terpelajar modern kemungkinan besar mengalahkan angka-angka ini. Hasil nyata campuran; keunggulan praktis tidak terdeteksi pada ukuran sampel ini. |
| Pelaporan statistik dan replikasi | 4/5 | Desain berpasangan, 20 subsampel independen, interval bootstrap, koreksi Holm, ablasi, dan uji per-image tone curve. Ini kekuatan utama naskah. Namun tetap terbatas pada dua dataset nyata. |
| Reproduksibilitas | 5/5 | Kode publik, arsip Zenodo ber-DOI, semua angka dihasilkan dari CSV melalui makro, 120 tes, notebook, README langkah tunggal. |
| Presentasi | 3/5 | Setelah dibersihkan dari komentar riwayat draf dan penanda Markdown, naskah lebih layak jurnal. Tetapi 28 halaman padat, banyak tabel/ablasi, dan pesan utama (keunggulan praktis tidak terbukti di data nyata) melemahkan "importance". |
| Kesesuaian dengan SAM | 2/5 | SAM adalah jurnal metodologi statistika dengan acceptance rate 6%. Naskah ini bukan paper metodologi baru dan bukan aplikasi baru yang kuat. Kemungkinan besar ditolak di tahap editor. |

**Putusan:** naskah **belum memenuhi standar Q1** untuk SAM, terutama pada kebaruan metodologis dan bukti praktis. Mengirim naskah sekarang kemungkinan besar berujung penolakan cepat (desk reject). Ini bukan penilaian tentang kualitas pekerjaan: kekuatan naskah ada pada kejujuran, replikasi, dan reproduksibilitas, tetapi kriteria SAM bukan itu saja.

## 4. Perubahan yang sudah dilakukan pada naskah untuk SAM

- Preamble diganti dari `interact.cls` ke `article` LaTeX standar, 12 pt, satu kolom, bernomor baris, dengan abstrak 188 kata, enam kata kunci, running title 36 karakter, dan judul 103 karakter tanpa singkatan/nama dataset.
- Judul dipersingkat menjadi *Invariance Is Not Free: A Multi-Scale Ordinal–Correlation Descriptor for Photometrically Robust Clustering* agar memenuhi anjuran judul jurnal (tanpa simbol, formula, atau singkatan; MNIST/CIFAR-10 dihapus).
- Semua penanda Markdown (`*...*`, `**...**`) yang bocor ke LaTeX dihapus.
- Narasi riwayat draf sebelumnya (`earlier draft`, `we withdraw`, `what we would build differently`) dihapus dan diganti dengan pelaporan ilmiah biasa tanpa mengubah angka.
- Ditambahkan bagian **Conclusion**.
- Bagian **Reproducibility** diganti nama menjadi **Data and code availability**; **Disclosure statement** menjadi **Conflict of interest**; Funding dan Acknowledgements dipertahankan.
- Dipastikan semua referensi silang, makro, dan nomor beres; kompilasi bersih 28 halaman (naskah utama) dan 7 halaman (suplemen), tanpa overfull box.

## 5. Kesenjangan yang masih perlu ditutup untuk standar Q1/SAM

1. **Kontribusi metodologis baru.** Perlu estimator atau prosedur inferensi baru dengan teori non-trivial dan demonstrasi bahwa prosedur itu berguna, bukan hanya pembacaan ulang descriptor sebagai plug-in average. Contoh: prosedur inferensi untuk koordinat descriptor dengan bukti konsistensi dan studi cakupan bootstrap yang ekstensif, atau uji formal untuk pemilihan skala/pyramid.
2. **Bukti data nyata yang lebih luas.** Perlu dataset ketiga dan keempat yang nyata (misalnya Fashion-MNIST, KMNIST, atau koleksi gambar dengan variasi pencahayaan nyata), bukan hanya MNIST/CIFAR-10, dan pembanding modern (representasi terpelajar) jika ingin mengklaim keunggulan praktis.
3. **Novelty dan signifikansi.** Klaim utama saat ini adalah hasil negatif/campuran: invariansi murah tetapi tidak terbukti memberi keuntungan praktis di data nyata. Ini penting dan jujur, tetapi bukan jenis kontribusi yang diterima SAM pada umumnya.
4. **Panjang dan fokus.** Untuk SAM, naskah perlu dipendekkan dan dipusatkan pada satu klaim metodologis; saat ini 28 halaman dengan banyak tabel/ablasi.

## 6. Rekomendasi

- Untuk tujuan "Q1 JCR": jangan kirim ke SAM; cari venue JCR Q1 di computer vision/image processing atau statistics and data science yang memang menilai studi representasi dan evaluasi rigorous, dan siapkan bukti tambahan.
- Untuk tujuan "Q1 CiteScore Scopus": SAM memenuhi syarat tersebut, tetapi risiko penolakan sangat tinggi karena mismatch ruang lingkup dan acceptance 6%.
- Jika tetap ingin mengirim ke SAM: gunakan paket di folder `submission/sam/`, tetapi sebaiknya lakukan penguatan minimal (dataset ketiga + satu kontribusi inferensi yang benar-benar diuji) sebelum finalisasi.
- Alternatif yang lebih realistis untuk naskah sekarang: PLOS ONE (menilai scientific validity/metodologi, bukan perceived significance; menerima hasil negatif/positif dan replikasi), atau Journal of Imaging.

## 7. Sumber pedoman submisi

- Author guidelines SAM: <https://onlinelibrary.wiley.com/page/journal/19321872/homepage/forauthors.html>
- Portal baru (Research Exchange): <https://authors.wiley.com/journal/SAM>
- Portal lama ScholarOne (ditutup untuk submisi baru): <https://mc.manuscriptcentral.com/sam>
- Panduan unggah LaTeX Research Exchange: <https://rex-docs.atypon.com/wiley-rex/author_portal/t_auth_upload-latex.html>
