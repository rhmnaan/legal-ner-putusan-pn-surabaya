# ==========================================================
#  UAS IE - Modifikasi VTCC-NER dengan dataset PN Surabaya
#  Jalankan di terminal VS Code:   .\run_modif.ps1
#  Atau per langkah:               .\run_modif.ps1 -Langkah 3
# ==========================================================
param(
    [int]$Langkah = 0,          # 0 = jalankan semua langkah
    [int]$Gpu = 0               # 0 = pakai GPU, -1 = pakai CPU
)

$ErrorActionPreference = "Stop"
$PY      = ".\venv_modif\Scripts\python.exe"
$CSV     = "..\..\Tugas4\PN-SBY-230411100140.csv"
$DATA    = "data_pnsby"
$CONFIG  = "legal_NER\training\config_modif.cfg"
$OUTPUT  = "output\indobert_pnsby"

function Judul($teks) {
    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host "  $teks" -ForegroundColor Cyan
    Write-Host "==========================================================" -ForegroundColor Cyan
}

# ---------- LANGKAH 1: cek environment ----------
if ($Langkah -eq 0 -or $Langkah -eq 1) {
    Judul "LANGKAH 1 - Cek Python, PyTorch, GPU, dan spaCy"
    Write-Host "Memastikan library terpasang dan GPU terdeteksi..."
    & $PY -c "import torch, spacy; print('Python OK | spaCy', spacy.__version__, '| PyTorch', torch.__version__); print('GPU terdeteksi :', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
    if ($Gpu -ge 0) {
        & $PY -c "import cupy as cp; cp.arange(3).sum(); print('CuPy (GPU untuk spaCy) : OK')"
        if ($LASTEXITCODE -ne 0) { throw "CuPy belum siap. Tunggu instalasi selesai, atau jalankan dengan -Gpu -1 (CPU, lambat)." }
    }
}

# ---------- LANGKAH 2: konversi dataset ----------
if ($Langkah -eq 0 -or $Langkah -eq 2) {
    Judul "LANGKAH 2 - Konversi dataset CSV PN Surabaya -> format spaCy"
    Write-Host "- membaca CSV (id_putusan, token, tag)"
    Write-Host "- membuang noise watermark PDF (huruf tunggal a, i, s, e, ...)"
    Write-Host "- memperbaiki label salah (mis. DEFN 'tidak', 'h k')"
    Write-Host "- memotong putusan per kalimat (maks 128 token)"
    Write-Host "- membagi per putusan: 80% train, 10% dev, 10% test"
    & $PY convert_pnsby.py --input $CSV --output $DATA
    if ($LASTEXITCODE -ne 0) { throw "Konversi gagal" }
}

# ---------- LANGKAH 3: training ----------
if ($Langkah -eq 0 -or $Langkah -eq 3) {
    Judul "LANGKAH 3 - Training NER (IndoBERT + spaCy transition-based NER)"
    Write-Host "Kolom log: E=epoch, #=step, LOSS TRANS..=loss transformer, LOSS NER=loss NER,"
    Write-Host "           ENTS_F/P/R = F1/Precision/Recall di data dev, SCORE = skor yang dipakai pilih model terbaik"
    Write-Host "Model terbaik disimpan di $OUTPUT\model-best"
    & $PY -m spacy train $CONFIG --output $OUTPUT --gpu-id $Gpu
    if ($LASTEXITCODE -ne 0) { throw "Training gagal" }
}

# ---------- LANGKAH 4: evaluasi ----------
if ($Langkah -eq 0 -or $Langkah -eq 4) {
    Judul "LANGKAH 4 - Evaluasi model di data TEST (P, R, F1 per label)"
    & $PY -m spacy evaluate "$OUTPUT\model-best" "$DATA\test.spacy" --gpu-id $Gpu --output "$OUTPUT\hasil_test.json"
    Judul "LANGKAH 4b - Evaluasi di data TEST lengkap (semua kalimat, lebih realistis)"
    & $PY -m spacy evaluate "$OUTPUT\model-best" "$DATA\test_full.spacy" --gpu-id $Gpu --output "$OUTPUT\hasil_test_full.json"
}

# ---------- LANGKAH 5: contoh prediksi ----------
if ($Langkah -eq 0 -or $Langkah -eq 5) {
    Judul "LANGKAH 5 - Contoh prediksi model pada kalimat putusan"
    & $PY -c "import spacy; nlp = spacy.load(r'$OUTPUT\model-best'); doc = nlp('Menyatakan Terdakwa AHMAD NADHIR telah terbukti secara sah dan meyakinkan bersalah melakukan tindak pidana pencurian sebagaimana dalam Pasal 363 ayat ( 1 ) KUHP dalam perkara Nomor 1032/Pid.B/2026/PN Sby'); [print(f'{e.label_:6} -> {e.text}') for e in doc.ents]"
}

# ---------- LANGKAH 6: visualisasi data dummy ----------
if ($Langkah -eq 0 -or $Langkah -eq 6) {
    Judul "LANGKAH 6 - Visualisasi prediksi pada data dummy (displaCy -> HTML)"
    & $PY demo_visualisasi.py --model "$OUTPUT\model-best"
}

Judul "SELESAI"
