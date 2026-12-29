# Metadata submisi — Journal of Visual Communication and Image Representation (Elsevier)

Disiapkan: 30 Desember 2026. Status: **draf; belum dikirim**.

## Artikel

- Journal: **Journal of Visual Communication and Image Representation** (Elsevier; ISSN 1047-3203)
- Editor-in-Chief: **Prof. Junsong Yuan** (University at Buffalo)
- Article type: **Research Article** (artikel penuh)
- Title: **Invariance Is Not Free: A Multi-Scale Ordinal–Correlation Descriptor for Photometrically Robust Clustering**
- Short/running title: **Invariance Is Not Free** atau **Ordinal-correlation image descriptor** (opsional di Editorial Manager)
- Abstract: lihat `manuscript.pdf`; **196 kata** menurut hitungan konservatif; tidak ada sitasi di abstrak
- Keywords (6; JVCI menerima 1–7): Ordinal patterns; rank statistics; invariance; clustering; image descriptors; reproducibility
- Highlights: file `highlights.txt`, 5 butir, masing-masing < 85 karakter
- Bahasa: Inggris
- Jumlah halaman PDF: 29 halaman (elsarticle preprint, 12 pt, bernomor baris)

## Penulis dan afiliasi

Semua penulis berafiliasi dengan Department of Mathematics Education, Universitas Pendidikan Indonesia, Bandung, Indonesia.

1. **Husty Serviana Husain** — corresponding author
   - E-mail: serviana@upi.edu
   - ORCID: 0009-0000-1347-4027
2. **Utari Wijayanti**
   - E-mail: utari@upi.edu
   - ORCID: belum ditemukan di pendaftaran publik (isian dapat dikosongkan)
3. **Fitriani Agustina**
   - E-mail: fitriani_agustina@upi.edu
   - ORCID: 0000-0002-3025-4971

Urutan penulis: Husty Serviana Husain; Utari Wijayanti; Fitriani Agustina.

## Pernyataan

- **Declaration of competing interest:** The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.
- **Funding:** This work was supported by Universitas Pendidikan Indonesia under the Riset Afirmasi Dosen programme (Contract No. 990/UN40.F7/PT.01.01/2026).
- **Data availability:** The complete code, generated tables, figures and seeds are available in the public repository <https://github.com/cherychey/msocd-ordinal-copula> and archived at DOI <https://doi.org/10.5281/zenodo.23614828>. The analysis uses the public MNIST and CIFAR-10 benchmark datasets; no new data were collected. Download and checksum scripts are included.
- **Ethics:** Not applicable (public benchmark datasets; no human or animal subjects).
- **Preprint/duplication:** Not published and not under consideration elsewhere. The earlier CSSC submission was rejected; this is a new submission to JVCI.
- **AI-assisted tools:** the manuscript currently has no AIGC declaration. Since an AI assistant helped with language, LaTeX and revision, the corresponding author should decide whether to add a disclosure statement (Elsevier's policy asks authors to disclose generative AI use in the writing process where applicable, in a separate declaration; AI tools cannot be authors). Do not claim a disclosure if the authors do not approve it.

## APC / jalur publikasi

JVCI adalah jurnal hybrid Elsevier:
- **Subscription route: tidak ada publication fee/APC** (artikel tersedia untuk pelanggan; tetap dapat diakses sesuai kebijakan Elsevier/tautan).
- **Open access route: APC USD 2,660** (di luar pajak). **Jangan pilih Open Access** saat diminta, agar tidak dikenakan APC.

## Berkas yang sudah dibuat

| Berkas | Fungsi |
|---|---|
| `manuscript.pdf` | PDF naskah utama (elsarticle preprint, 29 halaman) |
| `manuscript.tex` | Sumber LaTeX versi Elsevier |
| `references.bib` | Bibliografi untuk elsarticle-num (tanpa field DOI karena masalah kompatibilitas `\path` pada Tectonic; canonical `paper/references.bib` tetap utuh) |
| `supplementary_material.pdf` | Suplemen 7 halaman (termasuk Table S6, paired contrasts) |
| `cover_letter.pdf` / `.tex` | Surat pengantar kepada Prof. Junsong Yuan (1 halaman) |
| `highlights.txt` | 5 butir highlights, < 85 karakter |
| `MSOCD_JVCI_LaTeX.zip` | Sumber LaTeX lengkap: `manuscript.tex`, `numbers.tex`, `references.bib`, `figures/` |
| `MSOCD_code.zip` | Kode, hasil CSV, notebook, README |

## Portal submisi

- Editorial Manager: <https://www.editorialmanager.com/jvci/>
- Pada saat submit: pilih artikel **Research Article**, unggah highlights, manuscript, figures/LaTeX source, supplementary, cover letter.
- Pilih jalur **Subscription/Non-Open Access** agar tidak ada APC.
- Isi declaration of competing interest, funding, data availability, dan ethical approval (Not applicable).
- Perlu login/akun Editorial Manager; belum dilakukan dari sesi ini.
- Jangan menekan Submit final sebelum konfirmasi penulis korespondensi, persetujuan seluruh co-author, dan keputusan deklarasi AI.

## Catatan teknis

- Naskah `elsarticle` dibangun oleh `scripts/build_jvci.py` dari `paper/main.tex` dan `paper/numbers.tex`.
- `references.bib` JVCI adalah salinan tanpa baris `doi = {...}`; ini hanya workaround kompilasi, bukan perubahan pada canonical bibliography.
- Untuk format final Elsevier, setelah acceptance kita dapat memindahkan metadata ke template elsarticle resmi dengan DOI aktif; untuk submisi awal format ini sudah sesuai free-format Elsevier.
