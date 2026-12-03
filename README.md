# Modifikasi: Legal NER Putusan PN Surabaya (UAS Ekstraksi Informasi)

Repositori ini adalah duplikasi + modifikasi dari kode
[tqgminh/SemEval2023_LegalNER_VTCC](https://github.com/tqgminh/SemEval2023_LegalNER_VTCC) untuk paper
*VTCC-NER at SemEval-2023 Task 6: An Ensemble Pre-trained Language Models for Named Entity Recognition*
(Tran & Doan, SemEval 2023) — https://aclanthology.org/2023.semeval-1.56/

| | Kode asli | Modifikasi |
|---|---|---|
| Dataset | Putusan pengadilan India (14 label) | 200 putusan Pengadilan Negeri Surabaya (11 label) |
| Bahasa | `lang = "en"` | `lang = "id"` |
| PLM | `roberta-base` | `indobenchmark/indobert-base-p1` |
| Training | 40.000 step | 3.000 step (GPU RTX 3050 4 GB) |

Label: VERN (nomor putusan), DEFN (terdakwa), CRIA (tindak pidana), ARTV (pasal), PENA (tuntutan),
PUNI (putusan hukuman), TIMV (tanggal putusan), JUDP (hakim ketua), JUDG (hakim anggota), REGI (panitera), ADVO (penasihat hukum).

**Hasil (data test):** Precision 64,10% · Recall 74,21% · **F1 68,79%** (paper: F1 90,99%).

## Struktur repositori

```
legal-ner-putusan-pn-surabaya/
├── README.md                     ← dokumentasi (file ini)
├── .gitignore                    ← daftar file yang tidak di-upload ke GitHub
│
├── ── KODE ASLI (VTCC-NER, SemEval-2023) ──────────────────────────
├── inference.py                  ← prediksi NER → JSON
├── ensemble.py                   ← gabungkan hasil beberapa model (weighted voting)
├── make_resume_config.py         ← buat config untuk melanjutkan training
├── requirements.txt              ← library kode asli
├── SAMPLE_SUBMISSION_NER.json    ← contoh input/output format SemEval
├── legal_NER/                    ← pipeline Legal NER (Kalamkar et al., 2022)
│   ├── legal_ner.py
│   ├── data_preparation.py
│   ├── postprocessing_utils.py
│   ├── requirements.txt
│   ├── README.md, LICENSE, img.png, NER_example.png
│   ├── representative_judgments_sample/README.md
│   └── training/
│       ├── config.cfg                         ← config training asli (RoBERTa)
│       ├── config_resume.cfg                  ← config lanjutan training
│       ├── config_modif.cfg                   ← ★ config modifikasi (IndoBERT)
│       └── Combined_Data_Judgement_Preamble_spacy_format/
│           ├── train.spacy, dev.spacy         ← dataset asli (putusan India)
│           └── labels/ner.json                ← daftar & jumlah label dataset asli
│
├── ── FILE MODIFIKASI (★ ditambahkan untuk UAS) ─────────────────────
├── convert_pnsby.py              ← konversi + pembersihan dataset PN Surabaya
├── run_modif.ps1                 ← menjalankan semua langkah modifikasi
├── demo_visualisasi.py           ← visualisasi prediksi data dummy → HTML
├── app_streamlit.py              ← aplikasi web uji coba NER
├── data_dummy_uji.csv            ← data dummy untuk diuji di Streamlit
├── requirements_modif.txt        ← library untuk modifikasi
├── data_pnsby/                   ← dataset PN Surabaya format spaCy
│   ├── train.spacy, dev.spacy, test.spacy, test_full.spacy
│   └── stats.json
└── output/
    ├── visualisasi_demo.html
    └── indobert_pnsby/
        ├── hasil_test.json
        └── hasil_test_full.json
```

## Penjelasan setiap file

### A. Kode asli (dari repo VTCC-NER, tidak diubah)

| File / folder | Fungsi |
|---|---|
| `inference.py` | Memuat model spaCy hasil training, membaca file JSON (format SemEval/Label Studio, contoh `SAMPLE_SUBMISSION_NER.json`), memprediksi entitas tiap dokumen, lalu menyimpan hasilnya ke JSON. Argumen: `--model`, `--input`, `--output`. |
| `ensemble.py` | Menggabungkan hasil prediksi beberapa model (mis. RoBERTa, BERT, LegalBERT, InLegalBERT, XLM-R) dengan *weighted voting*. Ini metode utama paper yang menghasilkan F1 90,99%. Argumen: `--list_input`, `--list_weight`, `--output`. |
| `make_resume_config.py` | Membuat `config_resume.cfg` dari `config.cfg`, supaya komponen `transformer` dan `ner` diambil dari model yang sudah pernah dilatih (untuk melanjutkan training yang terputus). |
| `requirements.txt` | Daftar library kode asli: `spacy`, `spacy-transformers`, `bs4`, `urllib3`. |
| `SAMPLE_SUBMISSION_NER.json` | Contoh data uji SemEval 2023 Task 6B (putusan India) dalam format JSON: teks dokumen + daftar entitas (`start`, `end`, `text`, `labels`). Dipakai sebagai input default `inference.py`. |
| `legal_NER/` | Pipeline Legal NER dari [Kalamkar et al., 2022](https://github.com/Legal-NLP-EkStep/legal_NER) yang dipakai ulang oleh tim VTCC. |
| `legal_NER/legal_ner.py` | Fungsi utama ekstraksi entitas dari putusan utuh: memisahkan *preamble* (kepala putusan) dan isi putusan, menjalankan model NER, lalu menjalankan *postprocessing*. |
| `legal_NER/data_preparation.py` | Persiapan teks putusan India: mengambil teks dari situs IndianKanoon, mencari batas akhir preamble (kata kunci JUDGMENT/ORDER), membersihkan teks, dan memecah kalimat. |
| `legal_NER/postprocessing_utils.py` | Aturan setelah prediksi: *coreference* PRECEDENT, OTHER_PERSON, dan PROVISION–STATUTE, menghapus entitas yang tumpang tindih, serta mengekspor hasil ke CSV. |
| `legal_NER/requirements.txt`, `README.md`, `LICENSE`, `img.png`, `NER_example.png` | Dependensi, dokumentasi, lisensi, dan gambar contoh dari repo legal_NER asli. |
| `legal_NER/representative_judgments_sample/README.md` | Penjelasan sampel putusan India yang representatif (sumber data penelitian asli). |
| `legal_NER/training/config.cfg` | Konfigurasi training asli: bahasa Inggris (`lang = "en"`), PLM `roberta-base`, transformer dengan *strided spans* (window 128, stride 96), NER *transition-based parser*, Adam (lr 5e-5, warmup), 40.000 step. |
| `legal_NER/training/config_resume.cfg` | Konfigurasi untuk melanjutkan training dari model yang sudah ada (hasil `make_resume_config.py`). |
| `legal_NER/training/Combined_Data_Judgement_Preamble_spacy_format/train.spacy`, `dev.spacy` | Dataset asli paper (putusan pengadilan India, bagian *preamble* + *judgement*) dalam format biner spaCy. |
| `legal_NER/training/Combined_Data_Judgement_Preamble_spacy_format/labels/ner.json` | Daftar 14 label dataset asli beserta jumlahnya (PRECEDENT, RESPONDENT, COURT, PETITIONER, PROVISION, LAWYER, STATUTE, CASE_NUMBER, DATE, OTHER_PERSON, JUDGE, ORG, GPE, WITNESS). |

### B. File modifikasi (★ ditambahkan untuk UAS)

| File / folder | Fungsi |
|---|---|
| `convert_pnsby.py` | Mengubah dataset CSV PN Surabaya (`id_putusan, token, tag`) menjadi format spaCy. Langkahnya: (1) ubah tag `B_DEFN` menjadi `B-DEFN`; (2) buang noise watermark PDF berupa huruf tunggal (a, i, s, e, …), totalnya 493.184 token; (3) perbaiki label yang salah dari pelabelan otomatis (mis. DEFN "tidak", "h k"); (4) perbaiki urutan BIO; (5) potong putusan per kalimat, maksimal 128 token, tanpa memotong entitas; (6) bagi **per putusan** 80/10/10 (train/dev/test, seed 42); (7) ambil semua kalimat berentitas + 50% kalimat tanpa entitas. |
| `legal_NER/training/config_modif.cfg` | Salinan `config.cfg` yang diubah: `lang = "id"`, PLM `indobenchmark/indobert-base-p1`, path data ke `data_pnsby/`, `max_steps` 3000, `eval_frequency` 200, `patience` 1500, batch 1000, `mixed_precision` aktif (supaya muat di GPU 4 GB). |
| `run_modif.ps1` | Script PowerShell untuk menjalankan semua langkah dengan penjelasan di terminal. **Langkah 1** cek Python/PyTorch/GPU/CuPy · **2** konversi dataset · **3** training · **4** evaluasi di data test · **5** contoh prediksi satu kalimat · **6** visualisasi data dummy. Bisa per langkah: `-Langkah 3`, atau pakai CPU: `-Gpu -1`. |
| `demo_visualisasi.py` | Menguji model pada 5 potongan putusan **dummy** (nama & nomor perkara fiktif), lalu membuat halaman HTML berisi teks berwarna (displaCy), keterangan label, grafik jumlah entitas, dan tabel entitas. Juga berisi daftar `DUMMY` dan warna `LABELS` yang dipakai ulang oleh `app_streamlit.py`. |
| `app_streamlit.py` | Aplikasi web uji coba NER dengan 3 tab: **Uji teks** (ketik/pilih teks lalu lihat entitas, tabel, grafik, unduh CSV) · **Uji banyak teks** (upload `.txt`/`.csv`, proses sekaligus) · **Evaluasi model** (P/R/F1 total dan per label + statistik dataset). Berjalan di CPU. |
| `data_dummy_uji.csv` | 7 teks putusan **dummy** (kolom `bagian`, `teks`) untuk dicoba di tab *Uji banyak teks* pada Streamlit. |
| `requirements_modif.txt` | Versi library yang dipakai untuk modifikasi: spaCy 3.8.18, spacy-transformers 1.3.9, transformers 4.49.0, CuPy 13 (CUDA 12), pandas, streamlit. PyTorch CUDA dipasang terpisah (lihat *Cara menjalankan*). |
| `data_pnsby/train.spacy` | Data latih: 160 putusan → 3.559 potongan kalimat. |
| `data_pnsby/dev.spacy` | Data validasi: 20 putusan → 601 potongan, dipakai saat training untuk memilih `model-best`. |
| `data_pnsby/test.spacy` | Data uji: 20 putusan → 544 potongan (komposisi sama seperti train/dev). |
| `data_pnsby/test_full.spacy` | Data uji **lengkap**: semua 1.405 potongan dari 20 putusan uji, termasuk yang tanpa entitas. Hasilnya lebih realistis. |
| `data_pnsby/stats.json` | Statistik dataset: jumlah token & entitas per label **sebelum** dan **sesudah** pembersihan, jumlah data per split, dan daftar id putusan yang masuk data test. |
| `output/indobert_pnsby/hasil_test.json` | Hasil `spacy evaluate` di `test.spacy`: Precision, Recall, F1 total dan per label (**F1 68,79%**). |
| `output/indobert_pnsby/hasil_test_full.json` | Hasil evaluasi di `test_full.spacy` (**F1 56,90%**, precision turun karena lebih banyak kalimat tanpa entitas). |
| `output/visualisasi_demo.html` | Hasil `demo_visualisasi.py`, bisa dibuka langsung di browser. |

### C. Tidak di-upload ke GitHub (lihat `.gitignore`)

| File / folder | Alasan |
|---|---|
| `venv/`, `venv_modif/` | Environment Python (±5 GB); dibuat ulang dengan `pip install`. |
| `output/indobert_pnsby/model-best/`, `model-last/` | Model hasil training (±480 MB), melebihi batas GitHub 100 MB per file. `model-best` = skor dev tertinggi, `model-last` = kondisi di step terakhir. |
| `.claude/`, `data_pnsby_log.txt`, `__pycache__/` | File lokal / sementara. |
| Dataset mentah `PN-SBY-230411100140.csv` | Disimpan di luar repo (folder Tugas 4); 200 putusan, 1.969.665 token, format `id_putusan, token, tag`. |

### Label entitas dataset PN Surabaya

| Tag | Arti | | Tag | Arti |
|---|---|---|---|---|
| `VERN` | Nomor putusan | | `PUNI` | Putusan hukuman (vonis) |
| `DEFN` | Nama terdakwa | | `TIMV` | Tanggal putusan |
| `CRIA` | Tindak pidana | | `JUDP` | Hakim ketua |
| `ARTV` | Pasal yang dilanggar | | `JUDG` | Hakim anggota |
| `PENA` | Tuntutan hukuman | | `REGI` | Panitera |
| `ADVO` | Penasihat hukum | | | |

## Cara menjalankan
```powershell
py -3.11 -m venv venv_modif
venv_modif\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
venv_modif\Scripts\python.exe -m pip install -r requirements_modif.txt
powershell -ExecutionPolicy Bypass -File .\run_modif.ps1          # konversi + training + evaluasi
venv_modif\Scripts\python.exe -m streamlit run app_streamlit.py   # aplikasi uji coba
```
Model hasil training (±480 MB) tidak di-upload ke GitHub karena melebihi batas 100 MB per file;
jalankan training untuk membuatnya ulang.

---

# SemEval 2023 Task 6 Subtask B: Legal Named Entities Extraction

This is the repository of solutions created by the VTCC-NER team for the [SemEval 2023](https://semeval.github.io/SemEval2023/) competition in [Task 6 Subtask B: Legal Named Entities Extraction](https://sites.google.com/view/legaleval/#h.fbpoqsn0hjeh). We achieved a 90.9873% F1 score on the private test set, ranking 2nd on the leaderboard for the competition.

# How to train a single model

We reused the pipeline proposed by [Kalamar et al., 2022](https://arxiv.org/pdf/2211.03442.pdf) to train models with five pre-trained language models (PLMs) including RoBERTa, BERT, LegalBERT, InLegalBERT, and XLM-RoBERTa as the backbone. The source code of the pipeline was implemented on the spaCy framework and is available [here](https://github.com/Legal-NLP-EkStep/legal_NER).

First, install all required dependencies:

```
pip install -r requirements.txt
```

To train models with a custom PLM as the backbone, run this command:

```
python -m spacy train legal_NER/training/config.cfg --output OUTPUT_DIR  --paths.plm PLM_PATH --gpu-id GPU_ID
```

# Inference

To obtain the result in JSON format of each model, run the following command:

```
python inference.py --model MODEL_PATH --input INPUT_PATH --output OUTPUT_PATH
```

# Ensemble

After obtaining the results of multiple models, you can improve performance through weighted voting. To generate the final prediction using an ensemble method with two (or more) models, run the following command:

```
python ensemble.py --list_input INPUT_PATH_1 INPUT_PATH_2 --list_weight WEIGHT_1 WEIGHT_2 --output OUTPUT_PATH
```


