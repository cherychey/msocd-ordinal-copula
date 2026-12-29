# Kandidat jurnal Q2 tanpa APC wajib

Disiapkan: 30 Desember 2026, setelah review Q1 internal (`submission/review/q1_peer_review_report.md`).

Kriteria yang dipakai:
- **Q2** pada JIF quartile JCR 2025 di sedikitnya satu kategori relevan;
- **tidak ada APC wajib** — jurnal hybrid/subscription, jadi jalur publikasi non-OA gratis; APC hanya jika memilih Open Access;
- ruang lingkup cukup dekat dengan naskah (representasi citra / pengolahan citra / statistika terapan);
- bukan jurnal yang sudah menolak naskah ini (CSSC) dan bukan jurnal dengan APC wajib (PLOS ONE, MDPI, IEEE Access).

> Peringatan: kuartil JCR berbeda per kategori. Sebelum submit, cocokkan kategori yang dipakai institusi Anda. Data JCR diambil dari LetPub (JCR 2025); APC dan kebijakan dapat berubah.

## Ringkasan pilihan

| Urutan | Jurnal | Q2 JCR 2025 (kategori) | APC wajib? | Kecocokan dan risiko |
|---|---|---|---:|---|
| 1 | **Journal of Visual Communication and Image Representation** (Elsevier) | Q2 Computer Science, Software Engineering (61/130); Q3 Information Systems | Tidak (jalur subscription gratis; OA opsional USD 2,660) | Paling dekat secara topik: representasi citra, pemrosesan, analisis. Naskah perlu diposisikan sebagai studi representasi citra yang rigorous. Risiko: reviewer vision bisa meminta pembanding modern dan dataset tambahan; waktu review bisa lama. |
| 2 | **Journal of Mathematical Imaging and Vision** (Springer) | Q2 Mathematics, Applied (89/347); Q3 CS Software Engineering; Q4 CS AI | Tidak (secara eksplisit tidak ada submission/publication fee; OA opsional) | Cocok bila kontribusi teori dan estimator ditonjolkan. Risiko: penilaian berbasis konten matematis; Proposition 1 saat ini baru proof sketch dan bukan kontribusi utama yang cukup. |
| 3 | **Pattern Recognition Letters** (Elsevier) | Q2 Computer Science, Artificial Intelligence (102/210) | Tidak (subscription gratis; OA opsional) | Jurnal Q2 yang bereputasi; tetapi artikel harus diringkas ke format Letter (sekitar 6–8 halaman). Naskah 28 halaman perlu dipotong drastis dan novelty harus ditonjolkan. |
| 4 | **The Visual Computer** (Springer) | Q2 Computer Science, Software Engineering (49/129 pada JCR 2024; cek JCR 2025) | Tidak (hybrid; APC hanya untuk OA) | Cadangan yang lebih luas (grafik, visi, visualisasi). Kecocokan sedang; kurang spesifik untuk deskriptor gambar, tetapi lebih longgar dari jurnal statistika. |
| 5 | **Computational Statistics** (Springer) | Q2 Statistics & Probability (84/170) | Tidak (hybrid; APC hanya untuk OA) | Kuartil cocok, tetapi kecocokan ruang lingkup lemah: reviewer CSSC sudah menilai naskah bukan metodologi computational statistics. Baru layak setelah penguatan metodologis besar. |
| 6 | **Journal of Classification** (Springer) | Q2 Statistics & Probability (49/170); Q3 Mathematics Interdisciplinary | Tidak (hybrid; APC hanya untuk OA) | Fokus klasifikasi/clustering. Naskah perlu diubah menjadi kontribusi metodologi clustering; bukan target cepat. |

## Catatan per jurnal

### 1. Journal of Visual Communication and Image Representation
- Penerbit: Elsevier; ISSN 1047-3203.
- Fokus: visual communication dan image representation, termasuk analisis dan pemrosesan citra.
- Q2 JCR di Computer Science, Software Engineering; Q3 di Computer Science, Information Systems. CiteScore 6.6 (LetPub).
- **Biaya:** laman resmi Elsevier menyediakan dua opsi: Open Access dengan APC USD 2,660 (di luar pajak), atau **Subscription dengan tidak ada publication fee**.
- Link: <https://www.sciencedirect.com/journal/journal-of-visual-communication-and-image-representation>
- Alasan direkomendasikan: naskah benar-benar tentang representasi citra (deskriptor ordinal multi-skala, invariansi terhadap tone map, clustering). Format artikel penuh, tidak perlu memotong ke Letter.
- Syarat realistis: perbaiki klaim praktis (lihat review Q1), tambahkan pembanding modern atau setidaknya posisikan sebagai studi representasi yang jujur; pertimbangkan satu dataset ketiga (misalnya Fashion-MNIST) dan uji paired langsung MSOCD vs HOG.

### 2. Journal of Mathematical Imaging and Vision
- Penerbit: Springer; ISSN 0924-9907.
- Fokus: dasar matematis untuk imaging dan vision, termasuk statistical/probabilistic models, image representation, image analysis.
- Q2 JCR Mathematics, Applied; Q4 CS AI; Q3 CS Software Engineering. CiteScore 3.7 (LetPub).
- **Biaya:** pedoman submisi Springer menyatakan jurnal **tidak mengenakan submission fee atau publication fee**; publikasi non-OA tanpa biaya; opsi Open Access dikenakan APC (sekitar USD 3,190) hanya bila dipilih.
- Link: <https://link.springer.com/journal/10851>
- Alasan direkomendasikan: satu-satunya kandidat Q2 yang benar-benar menghargai kontribusi teoretis. Jika kita memperkuat Teorema 2 agar mencakup lebih banyak blok, menulis bukti Proposition 1 secara lengkap, dan menambahkan studi cakupan bootstrap, peluangnya lebih baik.
- Risiko: jurnal menilai kontribusi dari konten matematika; naskah saat ini lebih kuat pada eksperimen dan reproduktibilitas daripada kedalaman matematika.

### 3. Pattern Recognition Letters
- Penerbit: Elsevier; ISSN 0167-8655.
- Q2 JCR Computer Science, Artificial Intelligence (102/210); CiteScore 7.8.
- **Biaya:** opsi subscription tanpa publication fee; Open Access opsional.
- Link: <https://www.sciencedirect.com/journal/pattern-recognition-letters>
- Alasan: Q2 yang dihormati di komunitas pattern recognition; sangat cocok jika naskah dirampingkan menjadi surat/letter yang fokus pada satu klaim: invariansi eksak deskriptor ordinal dan trade-off-nya.
- Risiko: batas panjang dan format Letter; harus memangkas teori, ablasi, dan tabel; novelty tetap harus jelas. Bukan target cepat.

### 4. The Visual Computer
- Penerbit: Springer; ISSN 0178-2789.
- Q2 JCR Computer Science, Software Engineering (data JCR 2024; verifikasi ulang untuk 2025).
- **Biaya:** hybrid; APC hanya untuk Open Access (sekitar USD 3,290); jalur subscription tidak mengenakan APC.
- Link: <https://link.springer.com/journal/371>
- Alasan: cadangan yang lebih longgar; menerima artikel tentang visi komputer, grafik, analisis visual.
- Risiko: fokus jurnal lebih ke grafik/visualisasi/animasi; deskriptor citra untuk clustering mungkin dianggap terlalu sempit; perlu pembingkaian ulang.

### 5. Computational Statistics
- Penerbit: Springer; ISSN 0943-4062.
- Q2 JCR Statistics & Probability (84/170); lihat LetPub untuk CiteScore terbaru.
- **Biaya:** hybrid; APC hanya untuk OA (sekitar USD 3,390).
- Link: <https://link.springer.com/journal/180>
- Mengapa bukan pilihan utama: reviewer CSSC menilai kontribusi ini bukan metodologi computational statistics; penambahan Proposition 1 belum mengubahnya secara substansial. Hanya cocok jika naskah dikembangkan menjadi paper metodologi statistika yang benar-benar baru.

### 6. Journal of Classification
- Penerbit: Springer; ISSN 0176-4268.
- Q2 JCR Statistics & Probability (49/170); Q3 Mathematics Interdisciplinary; CiteScore 4.0.
- **Biaya:** hybrid; APC hanya untuk OA (sekitar USD 3,390).
- Link: <https://link.springer.com/journal/357>
- Alasan: fokus clustering/klasifikasi; tetapi naskah kita tentang deskriptor citra dan benchmark, bukan metode clustering baru. Perlu perubahan posisi yang besar.

## Rekomendasi operasional

1. **Target utama: Journal of Visual Communication and Image Representation.** Posisikan naskah sebagai studi representasi citra yang rigorously reproducible; gunakan judul dan abstrak yang tidak menjanjikan keunggulan praktis yang tidak terbukti.
2. **Target alternatif: Journal of Mathematical Imaging and Vision** hanya jika kita menambah kekuatan matematis dan studi cakupan inferensi. Tanpa itu, jangan kirim.
3. **Pattern Recognition Letters** hanya jika Anda bersedia memangkas naskah secara radikal menjadi Letter.
4. **Hindari** Computational Statistics dan Journal of Classification untuk versi ini; keduanya akan menuntut kontribusi metodologis yang belum ada.

## Langkah sebelum submit ke kandidat Q2

- Selesaikan temuan mayor review Q1: klaim praktis, confound simulasi, pembanding modern/dataset tambahan, uji berpasangan antar-deskriptor, dan kejelasan Proposition 1.
- Perbarui Data availability statement dan angka unit test (sudah dilakukan di working copy; lihat commit berikutnya).
- Pastikan tidak mengirim ke dua jurnal sekaligus; CSSC sudah menolak, sehingga tidak ada duplikasi submisi.
- Cek ulang kategori Q2 yang dipakai institusi Anda (bukan sekadar label LetPub) dan pilih jalur **subscription/non-OA** agar tidak dikenakan APC.
