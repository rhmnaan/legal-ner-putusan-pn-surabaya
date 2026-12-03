"""
Aplikasi Streamlit untuk uji coba model NER putusan pengadilan
(IndoBERT + spaCy, pipeline VTCC-NER dilatih ulang pada dataset PN Surabaya).

Jalankan di terminal VS Code:
  venv_modif\\Scripts\\python.exe -m streamlit run app_streamlit.py
"""
import json
import os
import re

import pandas as pd
import spacy
import streamlit as st
import streamlit.components.v1 as components
from spacy import displacy
from spacy.tokens import Doc

from demo_visualisasi import DUMMY, LABELS

DEFAULT_MODEL = "output/indobert_pnsby/model-best"
# Model (±460 MB) terlalu besar untuk git, jadi disimpan sebagai aset GitHub Release.
# Bisa diganti lewat environment variable / Streamlit secrets bernama MODEL_URL.
MODEL_URL = ("https://github.com/rhmnaan/legal-ner-putusan-pn-surabaya/"
             "releases/download/v1.0/model-best.zip")
COLORS = {k: v[1] for k, v in LABELS.items()}

st.set_page_config(page_title="NER Putusan Pengadilan", page_icon="⚖️", layout="wide")


# ------------------------------------------------------------------ util
def get_model_url():
    try:
        return st.secrets["MODEL_URL"]
    except Exception:
        return os.environ.get("MODEL_URL", MODEL_URL)


@st.cache_resource(show_spinner=False)
def ensure_model(path):
    """Kalau folder model belum ada (mis. di Streamlit Cloud), unduh zip dari GitHub Release lalu ekstrak."""
    if os.path.exists(os.path.join(path, "meta.json")):
        return True
    import requests
    import tempfile
    import zipfile

    url = get_model_url()
    target = os.path.dirname(path.rstrip("/\\")) or "."
    os.makedirs(target, exist_ok=True)
    info = st.info("Model belum ada di server, mengunduh model dari GitHub Release (±460 MB, sekali saja)...")
    bar = st.progress(0.0)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        done = 0
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                tmp.write(chunk)
                done += len(chunk)
                if total:
                    bar.progress(min(done / total, 1.0), text=f"{done / 1e6:.0f} / {total / 1e6:.0f} MB")
            zip_path = tmp.name
    info.info("Mengekstrak model...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(target)  # isi zip: model-best/...
    os.remove(zip_path)
    info.empty()
    bar.empty()
    return os.path.exists(os.path.join(path, "meta.json"))


@st.cache_resource(show_spinner="Memuat model IndoBERT NER...")
def load_model(path):
    # Streamlit menjalankan script di thread berbeda-beda; GPU (CuPy) terikat per thread
    # sehingga error "invalid device ordinal". Untuk prediksi teks pendek, CPU sudah cukup cepat.
    spacy.require_cpu()
    return spacy.load(path)


PUNCT = ",;:()\"'!?"


def tokenize(text):
    """Pisahkan tanda baca di awal/akhir kata, mengikuti format token dataset training.
    '1032/Pid.B/2026/PN' dan 'S.H.' tetap utuh, '( 1 )' dipisah."""
    words = []
    for raw in text.split():
        lead, tail = [], []
        while raw and raw[0] in PUNCT:
            lead.append(raw[0]); raw = raw[1:]
        while raw and raw[-1] in PUNCT:
            tail.insert(0, raw[-1]); raw = raw[:-1]
        if raw.endswith(".") and raw.count(".") == 1 and len(raw) > 1:
            tail.insert(0, "."); raw = raw[:-1]  # titik akhir kalimat
        words += lead + ([raw] if raw else []) + tail
    return words


def predict(nlp, text):
    return nlp(Doc(nlp.vocab, words=tokenize(text)))


def ents_table(doc):
    return pd.DataFrame(
        [{"Teks entitas": e.text, "Label": e.label_, "Arti": LABELS.get(e.label_, (e.label_,))[0],
          "Token ke": f"{e.start}-{e.end - 1}"} for e in doc.ents],
        columns=["Teks entitas", "Label", "Arti", "Token ke"])


def render(doc, height=None):
    html = displacy.render(doc, style="ent", jupyter=False, options={"colors": COLORS})
    html = (f'<div style="font-family:Segoe UI,Arial;line-height:2.4;font-size:15px;background:#fff;'
            f'color:#222;padding:10px 16px;border-radius:10px">{html}</div>')
    n_lines = max(3, len(doc.text) // 110 + 2)
    components.html(html, height=height or n_lines * 42, scrolling=True)


def load_json(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚖️ NER Putusan")
model_path = st.sidebar.text_input("Path model", DEFAULT_MODEL)
st.sidebar.markdown("**Keterangan label**")
for k, (arti, warna) in LABELS.items():
    st.sidebar.markdown(
        f'<span style="background:{warna};padding:2px 8px;border-radius:6px;font-weight:600;font-size:12px">{k}</span> {arti}',
        unsafe_allow_html=True)
st.sidebar.caption("Model: IndoBERT + spaCy NER (VTCC-NER, SemEval-2023 Task 6) "
                   "dilatih ulang pada 200 putusan PN Surabaya.")

try:
    ok = ensure_model(model_path)
except Exception as e:
    ok = False
    st.error(f"Gagal mengunduh model dari `{get_model_url()}`: {e}")
if not ok:
    st.error(f"Model tidak ditemukan di `{model_path}`. Jalankan training dulu (run_modif.ps1 -Langkah 3) "
             "atau pastikan file model-best.zip sudah diupload ke GitHub Release v1.0.")
    st.stop()
nlp = load_model(model_path)

st.title("Uji Coba Named Entity Recognition — Putusan Pengadilan")
tab1, tab2, tab3 = st.tabs(["🔍 Uji teks", "📄 Uji banyak teks (upload)", "📊 Evaluasi model"])

# ------------------------------------------------------------------ tab 1
with tab1:
    pilihan = ["(ketik sendiri)"] + [j for j, _ in DUMMY]
    contoh = st.selectbox("Pilih contoh data dummy", pilihan, index=1)
    default = "" if contoh == pilihan[0] else dict(DUMMY)[contoh]
    teks = st.text_area("Teks putusan", value=default, height=150, key=f"teks_{contoh}",
                        placeholder="Tempel potongan teks putusan di sini...")

    if st.button("Ekstrak Entitas", type="primary") and teks.strip():
        doc = predict(nlp, teks)
        st.subheader("Hasil visualisasi")
        render(doc)

        df = ents_table(doc)
        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader(f"Daftar entitas ({len(df)})")
            st.dataframe(df, use_container_width=True, hide_index=True)
        with c2:
            st.subheader("Jumlah per label")
            if len(df):
                st.bar_chart(df["Label"].value_counts())
            else:
                st.info("Tidak ada entitas terdeteksi.")
        if len(df):
            st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                               "hasil_ner.csv", "text/csv")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.write("Upload file **.txt** (satu teks per baris) atau **.csv** (pilih kolom teks). "
             "Kalau tidak ada file, semua contoh dummy dipakai.")
    up = st.file_uploader("File data uji", type=["txt", "csv"])
    texts = []
    if up is not None:
        if up.name.lower().endswith(".csv"):
            dfu = pd.read_csv(up)
            kol = st.selectbox("Kolom teks", dfu.columns)
            texts = dfu[kol].dropna().astype(str).tolist()
        else:
            texts = [l.strip() for l in up.read().decode("utf-8", errors="ignore").splitlines() if l.strip()]
    else:
        texts = [t for _, t in DUMMY]
    st.caption(f"{len(texts)} teks siap diuji")

    if st.button("Proses semua teks", type="primary"):
        rows = []
        bar = st.progress(0.0)
        docs = []
        for i, t in enumerate(texts):
            d = predict(nlp, t)
            docs.append(d)
            rows += [{"No teks": i + 1, "Teks entitas": e.text, "Label": e.label_,
                      "Arti": LABELS.get(e.label_, (e.label_,))[0]} for e in d.ents]
            bar.progress((i + 1) / len(texts))
        hasil = pd.DataFrame(rows, columns=["No teks", "Teks entitas", "Label", "Arti"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah teks", len(texts))
        m2.metric("Total entitas", len(hasil))
        m3.metric("Jenis label terdeteksi", hasil["Label"].nunique() if len(hasil) else 0)

        c1, c2 = st.columns([3, 2])
        with c1:
            st.dataframe(hasil, use_container_width=True, hide_index=True, height=360)
        with c2:
            if len(hasil):
                st.bar_chart(hasil["Label"].value_counts())
        st.download_button("Unduh semua hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                           "hasil_ner_batch.csv", "text/csv")

        st.subheader("Visualisasi per teks")
        for i, d in enumerate(docs[:20]):
            with st.expander(f"Teks {i + 1} — {len(d.ents)} entitas", expanded=(i == 0)):
                render(d)

# ------------------------------------------------------------------ tab 3
with tab3:
    out_dir = os.path.dirname(model_path.rstrip("/\\"))
    for nama, file in [("Data test (sampel, sama seperti dev)", "hasil_test.json"),
                       ("Data test lengkap (semua kalimat)", "hasil_test_full.json")]:
        res = load_json(os.path.join(out_dir, file))
        st.subheader(nama)
        if not res:
            st.info(f"`{file}` belum ada. Jalankan run_modif.ps1 -Langkah 4.")
            continue
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{res['ents_p'] * 100:.2f}%")
        m2.metric("Recall", f"{res['ents_r'] * 100:.2f}%")
        m3.metric("F1-score", f"{res['ents_f'] * 100:.2f}%")
        per = pd.DataFrame(res["ents_per_type"]).T.rename(columns={"p": "Precision", "r": "Recall", "f": "F1"})
        per.insert(0, "Arti", [LABELS.get(k, (k,))[0] for k in per.index])
        per = per.sort_values("F1", ascending=False)
        c1, c2 = st.columns([3, 2])
        with c1:
            st.dataframe(per.style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1": "{:.2f}"}),
                         use_container_width=True)
        with c2:
            st.bar_chart(per["F1"])

    stats = load_json("data_pnsby/stats.json")
    if stats:
        st.subheader("Statistik dataset PN Surabaya")
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah putusan", stats["sebelum"]["jumlah_putusan"])
        c2.metric("Token sebelum dibersihkan", f"{stats['sebelum']['jumlah_token']:,}")
        c3.metric("Token noise dibuang", f"{stats['sesudah_pembersihan']['token_noise_dibuang']:,}")
        ent = pd.DataFrame({"Sebelum": stats["sebelum"]["entitas_per_label"],
                            "Sesudah dibersihkan": stats["sesudah_pembersihan"]["entitas_per_label"]}).fillna(0).astype(int)
        st.dataframe(ent, use_container_width=True)
        st.caption("Perbandingan dengan paper VTCC-NER (SemEval-2023): F1 90,99% pada data putusan India "
                   "(anotasi manual, ensemble 5 model).")
