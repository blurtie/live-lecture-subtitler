# B1 vs B2 pada audio yang sama (uji pilot)

- **Tanggal:** 2026-12-02
- **Audio:** `runs/stream_v1/mic_20261202_171818.wav` (93,6 detik, mic bawaan laptop, satu pembaca membacakan `data/test_script.txt`)
- **Sistem:** `scripts/stream_v1.py` (Whisper-small, float16, bahasa `id`, beam 1, step 1 s, buffer maks 15 s, LocalAgreement + VAD)
  - **B1:** tanpa glossary
  - **B2:** glossary `glossary/speech_recognition.txt` (35 istilah) sebagai prompt
- **Mode:** `--wav` (audio dialirkan per 1 detik; waktu dihitung dalam waktu audio + waktu proses)
- **Referensi:** teks `data/test_script.txt`; normalisasi huruf kecil, tanda baca dibuang. Metrik dihitung dengan skrip perbandingan kata (Levenshtein) oleh Claude.

| Metrik | B1 | B2 |
|---|---|---|
| WER | 14,3% (22/154; S=16, D=2, I=4) | **7,1%** (11/154; S=8, D=2, I=1) |
| Recall istilah | 65,5% (19/29) | **93,1%** (27/29) |
| Waktu proses median / maks | 0,196 s / 0,369 s | 0,210 s / 0,384 s |
| Update lebih lambat dari step (1 s) | 0 dari 94 | 0 dari 94 |
| Latency final per kata median / maks | 1,82 s / 8,98 s | 1,73 s / 4,48 s |

**Istilah yang terlewat:** B1: spectrogram, MFCC, Viterbi, argmax, Bayes theorem, Wav2Vec, encoder decoder, decoding, word error rate, deletion. B2: MFCC ("emasvisi"), Bayes theorem ("Bayes teorem").

## Catatan
- Mode `--realtime` (B1) menghasilkan transkrip yang identik dengan mode cepat, jadi mode file setara dengan pemutaran real-time untuk keperluan evaluasi.
- Latency maks B1 (8,98 s) berasal dari kalimat "Viterbi … argmax … Bayes theorem" yang lama tidak disepakati antar update; di B2 kalimat yang sama cepat disepakati.
- Pembaca tidak selalu membaca persis sesuai teks (mis. menambah "sebagai", melewatkan "dulu"). Selisih ini ikut terhitung sebagai kesalahan di kedua sistem, sehingga WER absolut sedikit lebih tinggi dari seharusnya, tapi perbandingan B1 vs B2 tetap adil.
- **Keterbatasan:** satu pembaca, satu rekaman, ruangan tenang, teks yang memang memuat istilah glossary. Ini uji pilot, bukan hasil eksperimen utama. Hasil utama harus dari test set rekaman kuliah dengan transkrip referensi manual.
