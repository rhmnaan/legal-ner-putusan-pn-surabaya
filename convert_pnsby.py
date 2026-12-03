"""
Konversi dataset NER putusan PN Surabaya (CSV: id_putusan, token, tag)
ke format spaCy (.spacy) supaya bisa dilatih dengan pipeline VTCC-NER.

Langkah:
  1. Baca CSV (format IOB dengan garis bawah: B_DEFN, I_DEFN, O).
  2. Bersihkan noise watermark PDF ("Mahkamah Agung Republik Indonesia" yang
     terpecah jadi huruf tunggal a, i, s, e, n, ...). Huruf tunggal dibuang,
     kecuali kalau ia bagian dari entitas multi-token (misal inisial nama).
  3. Perbaiki urutan BIO (I_ tanpa B_ di depannya -> jadi B_).
  4. Potong tiap putusan menjadi kalimat/potongan pendek (maks MAX_TOKENS),
     tanpa memotong di tengah entitas.
  5. Bagi data PER PUTUSAN: 80% train, 10% dev, 10% test (seed tetap).
  6. Ambil semua potongan yang berisi entitas + sebagian potongan tanpa entitas
     (rasio NEG_RATIO), supaya training muat di laptop.
  7. Simpan train.spacy, dev.spacy, test.spacy, test_full.spacy + statistik.

Pemakaian:
  python convert_pnsby.py --input "PATH/PN-SBY-230411100140.csv" --output data_pnsby
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

import pandas as pd
import spacy
from spacy.tokens import Doc, DocBin

SENT_END = {".", ";", "?", "!"}


def load_docs(path):
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    df["tag"] = df["tag"].str.replace("_", "-", n=1)  # B_DEFN -> B-DEFN
    docs = {}
    for doc_id, g in df.groupby("id_putusan", sort=False):
        docs[doc_id] = list(zip(g["token"].tolist(), g["tag"].tolist()))
    return df, docs


PERSON_LABELS = {"DEFN", "JUDG", "JUDP", "REGI", "ADVO", "PROS"}
STOP_ENTITIES = {"tidak", "sebagaimana", "dan", "yang", "atau"}


def single_letter(tok):
    return len(tok) == 1 and tok.isalpha()


def spans(tokens):
    """Kembalikan daftar (start, end, label) entitas dari tag BIO."""
    out, i = [], 0
    while i < len(tokens):
        tag = tokens[i][1]
        if tag.startswith("B-") or tag.startswith("I-"):
            lab, j = tag[2:], i + 1
            while j < len(tokens) and tokens[j][1] == "I-" + lab:
                j += 1
            out.append((i, j, lab))
            i = j
        else:
            i += 1
    return out


def clean(tokens):
    tokens = list(tokens)
    drop = set()
    # 1) perbaiki entitas yang salah label (hasil auto-labeling yang kena watermark)
    for s, e, lab in spans(tokens):
        words = [t for t, _ in tokens[s:e]]
        text = " ".join(words)
        if all(single_letter(w) for w in words):
            drop.update(range(s, e))  # mis. "h k", "a i" = pecahan watermark
        elif (lab in PERSON_LABELS and not any(ch.isupper() for ch in text)) \
                or text.lower() in STOP_ENTITIES:
            for k in range(s, e):  # mis. DEFN "tidak" -> bukan nama orang
                tokens[k] = (tokens[k][0], "O")
    # 2) buang huruf tunggal watermark yang berlabel O
    for i, (tok, tag) in enumerate(tokens):
        if tag == "O" and single_letter(tok):
            drop.add(i)
    out = [t for i, t in enumerate(tokens) if i not in drop]
    # perbaiki BIO
    fixed, prev = [], "O"
    for tok, tag in out:
        if tag.startswith("I-") and prev[2:] != tag[2:]:
            tag = "B-" + tag[2:]
        fixed.append((tok, tag))
        prev = tag
    return fixed


def chunk(tokens, max_tokens):
    """Potong per akhir kalimat, gabung kalimat pendek, maks max_tokens token."""
    sents, cur = [], []
    for i, (tok, tag) in enumerate(tokens):
        cur.append((tok, tag))
        nxt = tokens[i + 1][1] if i + 1 < len(tokens) else "O"
        inside_entity = nxt.startswith("I-")
        if not inside_entity and (tok in SENT_END or len(cur) >= max_tokens):
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    # gabungkan kalimat pendek supaya konteks cukup
    chunks, buf = [], []
    for s in sents:
        if buf and len(buf) + len(s) > max_tokens:
            chunks.append(buf)
            buf = []
        buf = buf + s
    if buf:
        chunks.append(buf)
    return chunks


def has_entity(c):
    return any(tag != "O" for _, tag in c)


def to_doc(nlp, c):
    words = [t for t, _ in c]
    tags = [tag for _, tag in c]
    return Doc(nlp.vocab, words=words, ents=tags)


def count_ents(chunks):
    cnt = Counter()
    for c in chunks:
        for _, tag in c:
            if tag.startswith("B-"):
                cnt[tag[2:]] += 1
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="data_pnsby")
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--neg_ratio", type=float, default=0.5,
                    help="jumlah potongan tanpa entitas = neg_ratio x potongan berentitas")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    nlp = spacy.blank("id")

    df, docs = load_docs(args.input)
    stats = {"sebelum": {
        "jumlah_putusan": len(docs),
        "jumlah_token": len(df),
        "entitas_per_label": dict(Counter(t[2:] for t in df["tag"] if t.startswith("B-")).most_common()),
    }}

    cleaned = {k: clean(v) for k, v in docs.items()}
    all_tok = [t for v in cleaned.values() for t in v]
    stats["sesudah_pembersihan"] = {
        "jumlah_token": len(all_tok),
        "token_noise_dibuang": len(df) - len(all_tok),
        "entitas_per_label": dict(Counter(t[2:] for _, t in all_tok if t.startswith("B-")).most_common()),
    }

    ids = list(cleaned.keys())
    random.shuffle(ids)
    n = len(ids)
    n_train, n_dev = int(0.8 * n), int(0.1 * n)
    split_ids = {"train": ids[:n_train], "dev": ids[n_train:n_train + n_dev], "test": ids[n_train + n_dev:]}

    stats["split"] = {}
    for split, sids in split_ids.items():
        chunks = [c for d in sids for c in chunk(cleaned[d], args.max_tokens)]
        pos = [c for c in chunks if has_entity(c)]
        neg = [c for c in chunks if not has_entity(c)]
        k = min(len(neg), int(len(pos) * args.neg_ratio))
        sampled = pos + random.sample(neg, k)
        random.shuffle(sampled)

        DocBin(docs=[to_doc(nlp, c) for c in sampled]).to_disk(os.path.join(args.output, f"{split}.spacy"))
        if split == "test":  # versi lengkap (semua potongan) untuk evaluasi yang realistis
            DocBin(docs=[to_doc(nlp, c) for c in chunks]).to_disk(os.path.join(args.output, "test_full.spacy"))

        stats["split"][split] = {
            "jumlah_putusan": len(sids),
            "potongan_total": len(chunks),
            "potongan_berentitas": len(pos),
            "potongan_tanpa_entitas_dipakai": k,
            "jumlah_contoh_disimpan": len(sampled),
            "entitas_per_label": dict(count_ents(sampled).most_common()),
        }
    stats["id_putusan_test"] = split_ids["test"]

    with open(os.path.join(args.output, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in stats.items() if k != "id_putusan_test"}, indent=2, ensure_ascii=False))
    print(f"\nFile tersimpan di folder: {args.output}")


if __name__ == "__main__":
    main()
