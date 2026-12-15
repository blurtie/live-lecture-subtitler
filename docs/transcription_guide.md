# Panduan Transkrip Referensi (Test Set)

Berlaku untuk s2 dan s4. Tujuannya: referensi yang konsisten, sehingga WER hanya mengukur kesalahan model.

## Aturan umum
- Tulis **dari nol** sambil mendengarkan audio. **Jangan** mengedit output Whisper/model apa pun.
- Tulis apa yang **benar-benar diucapkan**, bukan versi yang dirapikan.
- Huruf besar/kecil dan tanda baca bebas (dihapus saat penilaian).
- Tambahkan penanda waktu tiap ±1 menit di baris sendiri: `[12:00]` (diabaikan saat penilaian).

## Aturan khusus
| Kasus | Aturan | Contoh |
|---|---|---|
| Filler | Tidak ditulis | eh, em, hmm, ehm |
| Kata terpotong / false start | Tidak ditulis, tulis kata utuh berikutnya | "ki- kita" → `kita` |
| Pengulangan utuh | Tulis sesuai jumlah diucapkan | "kita kita lihat" → `kita kita lihat` |
| Istilah Inggris | Ejaan baku Inggris, walau dilafalkan ala Indonesia | `spectrogram`, `feature extraction` |
| Singkatan dieja huruf | Huruf kapital tanpa titik | `MFCC`, `HMM`, `ASR` |
| Angka | Tulis sebagai digit | `16000`, `2`, `30 detik` |
| Negasi informal | ga / gak / nggak / enggak → `gak` | |
| Reduplikasi | Pakai tanda hubung | `teman-teman` |
| Bagian tidak jelas | Tebakan terbaik; jika sama sekali tidak jelas tulis `[?]` | |
| Suara mahasiswa | Tulis jika terdengar jelas; jika tidak, abaikan | |

## Pemilihan potongan
- ±10 menit **berurutan** per sesi (streaming butuh konteks berurutan).
- Hindari bagian absen atau bagian yang menyebut nama mahasiswa.
- Tentukan dan catat rentang menit di `docs/decisions.md` **sebelum** melihat output model.

## Kontrol kualitas
- Setelah 2 menit pertama, tukar dengan rekan dan cek kesesuaian dengan panduan ini.
- Simpan di `data/test/s2_ref.txt` dan `data/test/s4_ref.txt` (tidak di-commit).