# Live Technical Lecture Subtitler & Glossary Tracker

Final project COMP6822001 Speech Recognition, BINUS University.

Aplikasi subtitle real-time untuk kuliah teknis berbahasa Indonesia. Audio dari mikrofon ditranskripsi
secara lokal (tanpa API ASR eksternal), dan istilah teknis dari glossary mata kuliah ditandai serta dicatat
kapan pertama kali disebut.

## Fitur
- Transkripsi streaming lokal dengan Whisper-small (faster-whisper / CTranslate2, GPU).
- Teks parsial (abu-abu) diperbarui tiap ±1 detik, lalu dikunci jadi teks final dengan LocalAgreement-2.
- Opsi glossary sebagai prompt supaya istilah teknis lebih sering dikenali dengan benar.
- Glossary tracker: highlight istilah, waktu pertama disebut, dan jumlah kemunculan.
- Mode file WAV untuk evaluasi yang adil (audio identik untuk setiap kondisi).
- Unduh transkrip, dan log sesi tersimpan otomatis di `runs/`.

## Cara kerja singkat
1. Audio mic 16 kHz masuk ke buffer, dan setiap 1 detik buffer ditranskripsi ulang (VAD + word timestamps).
2. **LocalAgreement-2**: kata yang sama di dua hipotesis berturut-turut dikunci sebagai final.
   Sisanya ditampilkan sebagai teks parsial.
3. Buffer dipotong di kata final terakhir (maks. 15 s), jadi waktu proses tetap stabil.
4. Prompt Whisper = konteks teks final terakhir + istilah glossary (kondisi B2).

## Struktur repo
```
app/            server.py (FastAPI + WebSocket) dan static/index.html (UI)
scripts/        mic_test.py, streams_v0.py (baseline naif), stream_v1.py (pipeline utama)
glossary/       speech_recognition.txt (glossary terkunci: tag glossary-v1)
data/           test_script.txt (teks pilot); audio & manifest TIDAK di-commit
results/        hasil eksperimen yang sudah dirangkum
docs/           ai_usage_log.md
notebooks/      notebook Colab (pseudo-label, LoRA, konversi)
runs/           output mentah tiap run (di-gitignore)
```

## Setup (Windows, GPU NVIDIA)
Diuji di laptop RTX 4060, Python 3.11, Anaconda.
```bash
conda create -n subtitler python=3.11 -y
conda activate subtitler
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # harus True
```
`stream_v1.py` memuat DLL cuBLAS/cuDNN dari paket `nvidia-*` secara otomatis (perbaikan error
`cublas64_12.dll not found`).

## Menjalankan
**Cek mikrofon dan GPU**
```bash
python scripts/mic_test.py
```

**Pipeline streaming (terminal)**
```bash
python scripts/stream_v1.py                     # B1: mic, tanpa glossary
python scripts/stream_v1.py --glossary          # B2: mic + glossary prompt
python scripts/stream_v1.py --save-audio        # simpan audio mic untuk diputar ulang
python scripts/stream_v1.py --wav "path/audio.wav" [--glossary] [--realtime]
python scripts/stream_v1.py --test              # unit test logika LocalAgreement
```
Output tersimpan di `runs/stream_v1/` (`.txt` transkrip, `.json` metrik: waktu proses, latensi final).

**Aplikasi web**
```bash
python app/server.py                 # mode mic
python app/server.py --wav "path/audio.wav"   # mode file, diputar dengan kecepatan real-time
```
Buka http://127.0.0.1:8000, lalu tekan Start. Toggle "Bantu dengan glossary" mengaktifkan kondisi B2.

**Model fine-tuned**: unduh folder `ct2_finetuned/` dari hasil notebook Colab, lalu ubah `MODEL_SIZE`
di `scripts/stream_v1.py` menjadi path folder tersebut.

## Kondisi eksperimen
| Kode | Kondisi |
|---|---|
| B0 | Whisper-small offline (seluruh audio sekaligus) |
| B1 | Streaming LocalAgreement, tanpa glossary |
| B2 | Streaming + glossary prompt |
| FT / FT+G | Whisper-small fine-tuned LoRA (pseudo-label sesi kuliah), tanpa / dengan glossary |

Metrik: WER, recall istilah glossary, waktu proses per update, dan latensi final per kata
(waktu kata dikunci − waktu kata selesai diucapkan).

## Status hasil
Hasil pilot (1 pembaca, teks skrip, audio identik): B1 → B2 WER 14,3% → 7,1%, recall istilah 65,5% → 93,1%.
Lihat `results/b1_vs_b2_same_audio.md`. **Ini hanya pilot**, karena sebagian glossary dipilih setelah melihat
hasil pilot. Angka resmi diambil dari sesi test terpisah yang dikunci, dengan glossary `glossary-v1` dan
transkrip referensi manual.

## Data & privasi
- Rekaman kuliah dipakai atas izin, dan **tidak di-upload** ke repo (audio, klip, transkrip mentah, manifest di-gitignore).
- Klip yang memuat nama mahasiswa