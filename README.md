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

## File tambahan
| File | Fungsi |
|---|---|
| `convert_pnsby.py` | CSV token-tag → `.spacy` (bersihkan watermark PDF, perbaiki label, potong kalimat, split 80/10/10 per putusan) |
| `data_pnsby/` | hasil konversi: `train/dev/test/test_full.spacy` + `stats.json` |
| `legal_NER/training/config_modif.cfg` | config training modifikasi |
| `run_modif.ps1` | menjalankan langkah 1–6 (cek env, konversi, training, evaluasi, prediksi, visualisasi) |
| `demo_visualisasi.py` | visualisasi displaCy pada data dummy → HTML |
| `app_streamlit.py` | aplikasi uji coba NER (Streamlit) |
| `data_dummy_uji.csv` | contoh data dummy untuk diupload di Streamlit |
| `output/indobert_pnsby/hasil_test*.json` | skor evaluasi |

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


