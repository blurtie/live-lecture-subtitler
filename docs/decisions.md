# Keputusan Desain & Eksperimen

## Split data
| Sesi | Peran | Keterangan |
|---|---|---|
| s1 penuh; s5 dan s6 di luar rentang test (±30 s) | Train | Pseudo-label Whisper large-v3. s1 dibersihkan (17 klip dibuang: 13 tertandai otomatis + 4 klip absen); s5/s6 dibersihkan dengan aturan yang sama |
| s3 (kecuali menit 10–20) | Validation | 20–30 klip dikoreksi manual → `val_manifest.csv`; untuk memilih checkpoint. **Klip speechrec_s3_00004–00031 (tumpang tindih dengan menit 10–20) tidak boleh dipakai.** |
| s3 10:00–20:00, s5 05:00–15:00, s6 07:30–17:30 | Test (terkunci) | Hanya untuk evaluasi akhir; tidak untuk training, tuning, atau memilih pengaturan |

Rencana awal (s2 + s4 sebagai test) diganti pada 2026-12-14/15: s2 tidak ada rekaman audionya dan s4 adalah sesi penugasan.
Sesi kuliah yang tersedia: s1, s3, s5, s6. Split dilakukan per rentang menit di dalam sesi.

## Test set
| Segmen | Rentang | Durasi | Istilah glossary-v1 di referensi | Fungsi |
|---|---|---|---|---|
| s3 | 10:00–20:00 | 10 menit | 18 (12 dari 30 istilah inti) | Recall istilah + WER |
| s5 | 05:00–15:00 | 10 menit | 0 | WER sesi lain; uji istilah palsu akibat glossary prompt |
| s6 | 07:30–17:30 | 10 menit | 2 | WER sesi lain, topik di luar glossary |

- Transkrip ditulis manual dari nol mengikuti `docs/transcription_guide.md` (s3, s5, s6: Evan).
- Referensi selesai dan dikunci sebelum output model apa pun dijalankan pada segmen ini.
- Nama mahasiswa di referensi diganti `[nama]` (tidak dinilai).
- File: `data/test/<seg>_test.wav` dan `data/test/<seg>_ref.txt` (tidak di-commit).

**Keterbatasan:** s3 menit 10–20 berasal dari sesi yang sama dengan validation (pembicara, mikrofon,
topik sama), sehingga split di s3 bukan split per sesi murni; hasil di s3 bisa sedikit optimis.
s5 dan s6 juga dipakai untuk train di luar rentang test (dengan jarak aman 30 s), sehingga test dan train
berbagi pembicara, mikrofon, dan topik sesi yang sama. Semua sesi diajar dosen yang sama, sesuai skenario pemakaian aplikasi.

## Evaluasi
- `scripts/evaluate.py`: WER (gabungan = total error / total kata referensi), recall istilah, istilah palsu,
  latensi dari metadata run.
- Normalisasi ejaan (`NORMALIZE_MAP`) diterapkan sama ke referensi dan hipotesis: varian informal
  (temen→teman, kalo→kalau, gk/nggak→gak, ...), tanda hubung reduplikasi, "nya" terpisah, angka 0–10.
- Recall utama memakai 30 istilah inti; recall dengan 35 istilah dilaporkan sebagai pendamping
  (lihat bagian Glossary).

## Glossary
- Versi evaluasi: tag git `glossary-v1` (35 istilah, dari materi kuliah).
- Dikunci sebelum test set dievaluasi. Perubahan setelahnya dicatat sebagai versi baru.
- Catatan: 5 istilah (HMM, GMM, argmax, Bayes theorem, deep learning) ditambahkan setelah pilot;
  karena itu angka pilot hanya dilaporkan sebagai pilot.
- Kelima istilah tambahan itu dijustifikasi dari isi kuliah s3, yang kini juga menjadi segmen test.
  Karena itu recall utama di test set dihitung dengan 30 istilah inti (tanpa kelima istilah tersebut).

## Pengaturan model
- Whisper-small, float16, beam size 1, bahasa `id`: kompromi latensi vs akurasi di RTX 4060 laptop.
- Streaming: LocalAgreement-2, step 1 s, buffer maks. 15 s (hard max 25 s), VAD aktif.

## Pemeriksaan ulang referensi test (2026-12-15)
Setelah run B1/B2, tiga bagian referensi diperiksa ulang dengan mendengarkan audio (bukan disesuaikan dengan keluaran model):
- s3: referensi terpotong di akhir; ditambahkan "gitu ya kita punya audio habis itu dilakukan feature extraction" (750 -> 760 kata).
- s5: "Phonetic" (3x) dikoreksi menjadi "Phonetics", sesuai yang terdengar.
- s6: frasa "okay, same thing pairs" yang ditulis model tidak terdengar di audio; referensi tidak diubah.
Aturan pencocokan istilah tidak diubah (tidak ada aturan jamak tambahan). Angka final dihitung ulang dengan `scripts/evaluate.py`.

## Fine-tuning (2026-12-15)
- Train: 405 klip dari s1, s5, s6 (di luar rentang test); 47 dibuang (26 tertandai otomatis dengan CPS_MIN=3, 23 klip berisi nama mahasiswa via DROP_CLIPS) -> 358 klip, 127,7 menit.
- Validation: 30 klip s3 (tanpa s3_00004-00031) diperiksa manual; 5 klip teksnya dikoreksi.
- LoRA r=32, alpha=64, q_proj+v_proj; 3.538.944 parameter dilatih (1,44%); 115 step, 5 epoch, 8 menit 4 detik di T4.
- Validation loss terendah di epoch 2 (0,553, checkpoint-46); naik lagi setelahnya (overfitting). Adapter dari checkpoint-46 yang dikonversi ke `ct2_finetuned`.

## Sweep hyperparameter (2026-12-15)
Tujuan: memeriksa apakah konfigurasi LoRA lain memberi validation loss lebih rendah. Dipilih hanya dari validation loss (30 klip s3); test set tidak dipakai.
Aturan: model diganti hanya jika val loss terbaik lebih rendah minimal 0,02 dari konfigurasi saat ini.

| Konfigurasi | r | LR | Parameter | Epoch | Val loss terbaik (epoch) |
|---|---|---|---|---|---|
| A | 32 | 5e-4 | 3.538.944 | 3 | 0,5612 (2) |
| B | 32 | 2e-4 | 3.538.944 | 3 | 0,5944 (3) |
| C | 32 | 1e-4 | 3.538.944 | 3 | 0,6613 (3) |
| D | 8 | 5e-4 | 884.736 | 3 | 0,5867 (3) |
| B + early stopping | 32 | 2e-4 | 3.538.944 | 6 dari maks. 10 | 0,5611 (4) |
| C + early stopping | 32 | 1e-4 | 3.538.944 | 8 dari maks. 10 | 0,5677 (6) |
| D + early stopping | 8 | 5e-4 | 884.736 | 5 dari maks. 10 | 0,5603 (3) |

- B, C, D pada batas 3 epoch masih turun di epoch terakhir, sehingga dijalankan ulang dengan early stopping (patience 2, maks. 10 epoch). Jadwal LR linear mengikuti total epoch, jadi run early stopping tidak identik dengan run 3 epoch yang diperpanjang.
- Tiga konfigurasi terbaik berselisih <= 0,001; konfigurasi yang sama (A) menghasilkan 0,553 pada run 5 epoch dan 0,561 pada run 3 epoch, jadi selisih sekecil itu berada dalam variasi akibat jadwal LR.
- Keputusan: model fine-tuned tetap (r=32, LR 5e-4, checkpoint-46); test set tidak dijalankan ulang.
- Temuan: r=8 (4x lebih sedikit parameter) mencapai val loss yang sama; LR lebih kecil hanya menunda titik terbaik. Semua konfigurasi berhenti di sekitar 0,56, jadi batasnya kemungkinan jumlah dan kualitas data (pseudo-label), bukan kapasitas adapter.
- Hasil mentah: `MyDrive/subtitler/sweep_results.csv`.
