# AI Usage Log — Live Technical Lecture Subtitler & Glossary Tracker

Format mengikuti Form Final Project COMP6822001 bagian 21.2.
Kolom **Verifikasi Mahasiswa** diisi berdasarkan apa yang benar-benar dilakukan. Baris bertanda `[ISI]` wajib dilengkapi atau dikoreksi oleh anggota tim sebelum laporan dikumpulkan, dan jangan diisi dengan verifikasi yang tidak pernah dilakukan.

| No. | Tanggal | AI Tool | Tujuan | Ringkasan Prompt/Instruksi | Output yang Dipakai | Verifikasi Mahasiswa |
|---|---|---|---|---|---|---|
| 1 | 2026-10-07 | Claude (Anthropic) | Ideation & kesesuaian dengan rubrik | Meminta kritik dan pengembangan ide "Live Technical Lecture Subtitler & Glossary Tracker" terhadap form final project | Sebagian: gagasan glossary sebagai *biasing*, metrik recall istilah, rancangan eksperimen | Topik sudah disepakati kelompok sebelumnya; saran dipilah oleh tim. [ISI: siapa yang memutuskan] |
| 2 | 2026-10-09 | Claude | Klarifikasi aturan model | Menanyakan apakah Whisper boleh dipakai mengingat larangan API eksternal | Dipakai: pembedaan inferensi lokal vs API | Dikonfirmasi langsung ke dosen: model pretrained boleh asalkan di-fine-tune dan dibandingkan |
| 3 | 2026-10-09 | Claude | Strategi data | Diskusi sumber data, ukuran test set, pseudo-label, split data, kualitas audio Zoom | Dipakai sebagai rencana: rekaman Zoom kuliah, pseudo-label Whisper large-v3, split per sesi | Izin pemakaian rekaman diperoleh dari dosen. [ISI: ukuran test set final yang dipakai] |
| 4 | 2026-10-09 | Claude | Eksplorasi model | Meminta daftar model ASR pretrained selain Whisper | Referensi saja (wav2vec2/XLS-R, MMS, NeMo, dll.) | Tidak dipakai langsung; keputusan akhir: Whisper-small |
| 5 | 2026-10-14 | Claude | Setup environment | Panduan conda, daftar library, pilihan CUDA 12.6 vs 13.2, perbaikan PyTorch versi CPU | Dipakai: environment `sr_project`, PyTorch cu126 | Diuji dengan menjalankan model di GPU laptop demo (lihat No. 13) |
| 6 | 2026-10-14 | Claude | Penelusuran literatur | Mencari paper yang bisa dijadikan baseline/acuan | Dipakai: Whisper-Streaming/LocalAgreement (Macháček dkk., 2023) sebagai baseline utama; paper contextual biasing & pseudo-labeling sebagai acuan | Link paper dicek ada. [ISI: paper yang benar-benar dibaca tim] |
| 7 | 2026-10-14 | Claude; Canva AI | Presentasi progress | Membuat rangkuman progress, teks WhatsApp, dan deck presentasi | Dipakai untuk presentasi progress di kelas | Isi dicek agar tidak memuat klaim hasil eksperimen yang belum ada |
| 8 | 2026-10-22 | Claude | Dokumentasi tim | Membuat PDF rangkuman projek untuk dibagikan ke anggota tim | Dipakai sebagai dokumen koordinasi | [ISI: dibaca/dikoreksi oleh siapa] |
| 9 | 2026-11-16 | Claude | Review kode tim | Review notebook Colab pseudo-label & LoRA milik anggota tim | Temuan: warmup hampir menyamai total step, klip mencurigakan belum dibuang, ada nama mahasiswa di data, glossary tanpa alias | [ISI: temuan mana yang ditindaklanjuti dan bagaimana] |
| 10 | 2026-11-16 | Claude | Pemilihan toolkit | Menanyakan SpeechBrain untuk fine-tuning | Keputusan: tetap Hugging Face transformers + peft | Diputuskan sendiri dengan pertimbangan kode tim yang sudah ada |
| 11 | 2026-11-16 | Claude | Workflow & repo | Struktur folder, `.gitignore`, alur Git, diagnosis error push pertama | Dipakai: struktur repo saat ini | Push ke GitHub berhasil setelah identitas git diatur dan commit dibuat |
| 12 | 2026-11-16 | Claude | Reproduksibilitas | Mengecek versi library Colab vs laptop dan mengunci versi | Dipakai: `requirements.txt` dengan versi terkunci | Versi dicek dengan menjalankan `pip list` di Colab |
| 13 | 2026-11-30 | Claude | Debugging & pengukuran | Memperbaiki error `cublas64_12.dll` di Windows dan menambah pengukuran waktu proses di `scripts/mic_test.py` | Dipakai: fungsi penambah path DLL CUDA, warm-up, pengulangan run, cek level audio | Dijalankan di laptop demo: transkrip uji benar, RTF median 0,035 |
| 14 | 2026-12-02 | Claude | Review kode streaming | Review `scripts/stream_v0.py` | Temuan: perbaikan DLL belum ada, `language="en"` seharusnya `"id"`, `beam_size` berbeda dari uji sebelumnya | [ISI: hasil setelah diperbaiki] |
| 15 | 2026-12-02 | Claude | Pembuatan dokumentasi | Meminta draf AI Usage Log dari riwayat penggunaan AI selama projek | Dipakai: dokumen ini (`docs/ai_usage_log.md`) | Entri dicek terhadap riwayat kerja; kolom verifikasi yang tidak diketahui Claude ditandai [ISI] untuk dilengkapi tim |
| 16 | 2026-12-02 | Claude | Perbaikan kode streaming | Meminta kode perbaikan `scripts/streams_v0.py`: perbaikan DLL CUDA, bahasa `id`, kolom jeda antar update dan level audio | Dipakai: versi lengkap `streams_v0.py` (transkrip ulang seluruh buffer tiap ±1 detik) | Dijalankan di laptop demo dengan teks uji ±80 detik: berjalan di GPU tanpa error DLL; waktu proses naik dari ±0,2 s (buffer 10 s) ke ±0,6 s (30 s) dan ±1,2 s (60 s); jeda antar update naik dari ±1,2 s ke ±2,3 s; teks awal masih berubah antar update; muncul halusinasi "Terima kasih." saat hening di awal. Temuan ini menjadi alasan desain tahap berikutnya (pemotongan buffer, LocalAgreement, VAD) |
| 17 | 2026-12-02 | Claude | Analisis hasil uji | Meminta teks uji streaming dan analisis log output `streams_v0.py` | Dipakai: teks uji berisi istilah glossary; ringkasan pola waktu proses, ketidakstabilan teks, dan kesalahan istilah | Angka dicek ulang langsung dari log terminal yang disimpan |
| 18 | [ISI] | [ISI: AI lain yang dipakai, mis. untuk draf awal `mic_test.py` / `streams_v0.py`] | [ISI] | [ISI] | [ISI] | [ISI] |

## Catatan untuk anggota tim
- Tambahkan penggunaan AI masing-masing (termasuk untuk notebook Colab, koreksi transkrip, atau penulisan laporan) sebagai baris baru.
- Kolom verifikasi harus menjelaskan bagaimana output AI diuji atau dicek, bukan sekadar "sudah dicek".

## AI Usage Declaration (untuk akhir laporan)

> I acknowledge that AI tools were used during the development of this project. I have disclosed the relevant AI tools and their purposes in the AI Usage Log. I remain responsible for the correctness of the application, experimental results, analysis, user testing, and conclusions presented in this report.
