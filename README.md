# Live Technical Lecture Subtitler & Glossary Tracker

Final project COMP6822001 Speech Recognition, BINUS University (Kelompok 6).

Aplikasi subtitle real-time untuk kuliah teknis berbahasa Indonesia yang bercampur istilah Inggris.
Audio dari mikrofon ditranskripsi secara lokal di GPU laptop (tanpa API speech recognition eksternal),
dan istilah dari glossary mata kuliah ditandai serta dicatat kapan pertama kali disebut.

## Fitur
- Transkripsi streaming lokal dengan Whisper-small (faster-whisper / CTranslate2, float16).
- Teks parsial diperbarui tiap ±1 detik, lalu dikunci menjadi teks final dengan LocalAgreement-2.
- Glossary mata kuliah sebagai prompt Whisper agar istilah teknis lebih sering ditulis benar.
- Model hasil fine-tuning LoRA dengan rekaman kuliah dosen yang sama.
- Glossary tracker: highlight istilah, waktu pertama disebut, dan jumlah kemunculan.
- Mode file WAV untuk evaluasi dengan audio yang identik di setiap kondisi.

## Cara kerja singkat
1. Audio mic 16 kHz masuk ke buffer; setiap 1 detik buffer ditranskripsi ulang (VAD + word timestamps).
2. LocalAgreement-2: kata yang sama di dua hipotesis berturut-turut dikunci sebagai teks final,
   sisanya ditampilkan sebagai teks parsial.
3. Buffer dipotong di kata final terakhir (maks. 15 s) sehingga waktu proses tetap stabil.
4. Prompt Whisper = istilah glossary + konteks teks final terakhir.

## Hasil (test set 3 × 10 menit rekaman kuliah asli, 2.149 kata)
| Kondisi | Model | Glossary | WER | Recall istilah inti | Latensi final median |
|---|---|---|---|---|---|
| B1 (baseline) | Whisper-small | – | 29,4% | 14/16 | 1,95 s |
| B2 | Whisper-small | ✓ | 28,2% | 15/16 | 2,00 s |
| FT | Whisper-small + LoRA | – | 26,4% | 13/16 | 1,85 s |
| **FTG** | Whisper-small + LoRA | ✓ | **25,2%** | **16/16** | 1,87 s |

Detail per segmen ada di `results/eval_test_runs.csv`; keputusan data dan evaluasi di `docs/decisions.md`.
Uji awal dengan teks yang dibacakan (pilot) ada di `results/b1_vs_b2_same_audio.md` dan hanya berlaku sebagai pilot.

## Struktur repo
```
app/            server.py (FastAPI + WebSocket) dan static/index.html (UI)
scripts/        stream_v1.py (pipeline streaming), evaluate.py, run_test_set.ps1, mic_test.py, streams_v0.py
glossary/       speech_recognition.txt (glossary terkunci: tag glossary-v1)
notebooks/      notebook Colab: pseudo-label, pembersihan data, LoRA, konversi CTranslate2
docs/           decisions.md, transcription_guide.md, ai_usage_log.md
results/        hasil evaluasi yang sudah dirangkum
data/test/      audio + transkrip referensi test set (TIDAK di-commit)
models/         ct2_finetuned/ hasil fine-tuning (TIDAK di-commit)
runs/           output mentah tiap run (TIDAK di-commit)
```

## Setup (Windows, GPU NVIDIA)
Diuji di laptop RTX 4060 (8 GB VRAM), Python 3.11, Anaconda.
```bash
conda create -n sr_project python=3.11 -y
conda activate sr_project
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # harus True
```
Jika muncul `no CUDA-capable device`, pastikan charger tercolok dan mode GPU di Lenovo Vantage = Hybrid/Discrete.

## Menjalankan aplikasi
```bash
python app/server.py                                  # Whisper-small asli, input mic
python app/server.py --model models/ct2_finetuned     # model fine-tuning (konfigurasi terbaik bersama glossary)
python app/server.py --wav "path/audio.wav"           # putar file WAV dengan kecepatan asli
```
Buka http://127.0.0.1:8000, tekan **Mulai**, dan centang **Bantu dengan glossary** untuk mengaktifkan prompt glossary.

## Menjalankan pipeline dari terminal
```bash
python scripts/stream_v1.py [--glossary] [--model models/ct2_finetuned]
python scripts/stream_v1.py --wav "path/audio.wav" [--glossary] [--model ...]
python scripts/stream_v1.py --test                    # unit test logika LocalAgreement
```

## Evaluasi
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\run_test_set.ps1                                 # B1 + B2
.\scripts\run_test_set.ps1 -Model models\ct2_finetuned     # FT + FTG
python scripts/evaluate.py --show-errors
```
`evaluate.py` menghitung WER, recall istilah (30 istilah inti dan 35 istilah), istilah palsu, dan latensi,
dengan normalisasi ejaan yang sama untuk referensi dan keluaran model.

## Fine-tuning
Dijalankan di Google Colab (GPU T4) dengan notebook di `notebooks/`:
pseudo-label Whisper large-v3 → pembersihan klip (termasuk klip berisi nama mahasiswa) →
LoRA (r = 32, q_proj + v_proj, 1,44% parameter) → konversi ke CTranslate2 float16.
Data latih: 358 klip (127,7 menit) dari sesi 1, 5, dan 6 di luar rentang test.
Checkpoint terbaik: epoch 2 (validation loss 0,553). Hasil konversi disalin ke `models/ct2_finetuned/`.

## Data & privasi
- Rekaman kuliah dipakai atas izin dosen dan tidak diunggah ke repo.
- Klip yang memuat nama mahasiswa dibuang dari data latih; nama di referensi test diganti `[nama]`.
- Test set: sesi 3 (10:00–20:00), sesi 5 (05:00–15:00), sesi 6 (07:30–17:30); transkrip manual.

## Tim (Kelompok 6)
| Nama | NIM |
|---|---|
| Evan Jonathan Tjahjadi | 2802446030 |
| Muhammad Faiqi Harumantaka | 2802445753 |
| Javier Shaw | 2802445034 |
| Darvesh Azraf Fakhri | 2802443842 |
| Aldeeza Praditha Efendi | 2802405043 |
| Jowen Geonardo | 2802484943 |

## Penggunaan AI
Bantuan AI dicatat di `docs/ai_usage_log.md` sesuai ketentuan tugas.
