"""
Demo uji model NER (IndoBERT + spaCy) hasil training dataset PN Surabaya
pada DATA DUMMY (contoh putusan fiktif), lalu divisualisasikan dengan displaCy.

Pemakaian:
  venv_modif\\Scripts\\python.exe demo_visualisasi.py
  venv_modif\\Scripts\\python.exe demo_visualisasi.py --model output/indobert_pnsby/model-best

Hasil: output/visualisasi_demo.html (otomatis dibuka di browser)
"""
import argparse
import html
import os
import webbrowser
from collections import Counter

import spacy
from spacy import displacy
from spacy.tokens import Doc

# Semua nama, nomor perkara, dan tanggal di bawah ini FIKTIF (data dummy).
# Teks sengaja diberi spasi di sekitar tanda baca, mengikuti format token di dataset training.
DUMMY = [
    ("Kepala putusan",
     "PUTUSAN Nomor 1234/Pid.B/2026/PN Sby DEMI KEADILAN BERDASARKAN KETUHANAN YANG MAHA ESA "
     "Pengadilan Negeri Surabaya yang mengadili perkara pidana dengan acara pemeriksaan biasa "
     "dalam tingkat pertama menjatuhkan putusan sebagai berikut dalam perkara Terdakwa : "
     "Nama lengkap : BUDI SANTOSO bin SLAMET ; Tempat lahir : Surabaya ;"),
    ("Dakwaan dan pasal",
     "Menyatakan Terdakwa BUDI SANTOSO bin SLAMET telah terbukti secara sah dan meyakinkan bersalah "
     "melakukan tindak pidana pencurian dengan pemberatan sebagaimana diatur dalam "
     "Pasal 363 ayat ( 1 ) ke-4 KUHP ;"),
    ("Tuntutan penuntut umum",
     "Menjatuhkan pidana terhadap Terdakwa BUDI SANTOSO bin SLAMET dengan "
     "pidana penjara selama 2 ( dua ) tahun dikurangi selama Terdakwa berada dalam tahanan ;"),
    ("Amar putusan",
     "MENGADILI : Menyatakan Terdakwa RINA WULANDARI binti HASAN tersebut di atas terbukti bersalah "
     "melakukan tindak pidana penipuan sebagaimana dalam Pasal 378 KUHP ; Menjatuhkan pidana kepada "
     "Terdakwa oleh karena itu dengan pidana penjara selama 1 ( satu ) tahun 6 ( enam ) bulan ;"),
    ("Penutup putusan",
     "Demikian diputuskan dalam rapat permusyawaratan Majelis Hakim Pengadilan Negeri Surabaya pada hari "
     "Senin tanggal 12 Oktober 2026 oleh Agus Pranoto , S.H. , M.H. sebagai Hakim Ketua , "
     "Dewi Lestari , S.H. dan Hendra Kusuma , S.H. masing-masing sebagai Hakim Anggota , "
     "dibantu oleh Siti Rahmawati , S.H. Panitera Pengganti pada Pengadilan Negeri Surabaya ;"),
]

LABELS = {
    "VERN": ("Nomor putusan", "#7aecec"),
    "DEFN": ("Nama terdakwa", "#feca74"),
    "CRIA": ("Tindak pidana", "#ff9561"),
    "ARTV": ("Pasal yang dilanggar", "#bfeeb7"),
    "PENA": ("Tuntutan hukuman", "#c887fb"),
    "PUNI": ("Putusan hukuman", "#ff8197"),
    "TIMV": ("Tanggal putusan", "#bfe1d9"),
    "JUDP": ("Hakim ketua", "#aa9cfc"),
    "JUDG": ("Hakim anggota", "#9cc9cc"),
    "REGI": ("Panitera", "#e4e7d2"),
    "ADVO": ("Penasihat hukum", "#ffeb80"),
}

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#222;background:#fafafa}
h1{margin-bottom:4px} .sub{color:#666;margin-top:0}
.card{background:#fff;border:1px solid #e3e3e3;border-radius:10px;padding:18px 22px;margin:18px 0}
.card h3{margin:0 0 6px 0;font-size:16px;color:#444}
table{border-collapse:collapse;width:100%;font-size:14px} th,td{border:1px solid #ddd;padding:6px 10px;text-align:left}
th{background:#f0f0f0} .chip{display:inline-block;padding:2px 8px;border-radius:6px;font-weight:600;font-size:12px}
.bar{height:14px;border-radius:4px;display:inline-block;vertical-align:middle}
.legend span{margin:3px 6px 3px 0}
"""


def chip(label):
    return f'<span class="chip" style="background:{LABELS.get(label, ("", "#ddd"))[1]}">{label}</span>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="output/indobert_pnsby/model-best")
    ap.add_argument("--output", default="output/visualisasi_demo.html")
    args = ap.parse_args()

    try:
        spacy.prefer_gpu()
    except Exception:
        pass
    print(f"Memuat model: {args.model}")
    nlp = spacy.load(args.model)

    parts, rows, counter = [], [], Counter()
    for judul, teks in DUMMY:
        # tokenisasi per spasi, sama seperti format token dataset training
        doc = nlp(Doc(nlp.vocab, words=teks.split()))
        doc.user_data["title"] = judul
        ent_html = displacy.render(doc, style="ent", page=False, jupyter=False,
                                   options={"colors": {k: v[1] for k, v in LABELS.items()}})
        parts.append(f'<div class="card"><h3>{html.escape(judul)}</h3>{ent_html}</div>')
        print(f"\n[{judul}]")
        for e in doc.ents:
            counter[e.label_] += 1
            rows.append((judul, e.text, e.label_))
            print(f"  {e.label_:5} -> {e.text}")

    legend = " ".join(f'{chip(k)} {html.escape(v[0])}' for k, v in LABELS.items())
    table = "".join(
        f"<tr><td>{i}</td><td>{html.escape(j)}</td><td>{html.escape(t)}</td>"
        f"<td>{chip(l)}</td><td>{html.escape(LABELS.get(l, (l,))[0])}</td></tr>"
        for i, (j, t, l) in enumerate(rows, 1))
    mx = max(counter.values()) if counter else 1
    bars = "".join(
        f"<tr><td>{chip(l)} {html.escape(LABELS.get(l, (l,))[0])}</td><td>"
        f'<span class="bar" style="width:{int(300 * n / mx)}px;background:{LABELS.get(l, ("", "#999"))[1]}"></span> {n}</td></tr>'
        for l, n in counter.most_common())

    page = f"""<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>Demo NER Putusan PN Surabaya</title><style>{CSS}</style></head><body>
<h1>Demo Named Entity Recognition &mdash; Putusan Pengadilan</h1>
<p class="sub">Model: IndoBERT + spaCy NER (pipeline VTCC-NER, SemEval-2023 Task 6) dilatih ulang pada dataset
putusan PN Surabaya. Teks di bawah adalah <b>data dummy</b> (nama &amp; nomor perkara fiktif).</p>
<div class="card legend"><h3>Keterangan label</h3>{legend}</div>
{''.join(parts)}
<div class="card"><h3>Jumlah entitas terdeteksi per label</h3><table>{bars}</table></div>
<div class="card"><h3>Daftar entitas hasil prediksi ({len(rows)} entitas)</h3>
<table><tr><th>No</th><th>Bagian</th><th>Teks entitas</th><th>Label</th><th>Arti</th></tr>{table}</table></div>
</body></html>"""

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(page)
    path = os.path.abspath(args.output)
    print(f"\nVisualisasi tersimpan: {path}")
    webbrowser.open("file:///" + path.replace("\\", "/"))


if __name__ == "__main__":
    main()
