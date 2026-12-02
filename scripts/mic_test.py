import os
import time
import statistics
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


def add_cuda_dll_dirs():
    """Windows: tunjukkan lokasi DLL CUDA 12 (cuBLAS, cuDNN) ke CTranslate2.

    PyTorch versi cu126 sudah membawa cublas64_12.dll dan cuDNN di folder torch/lib.
    Kalau paket nvidia-cublas-cu12 / nvidia-cudnn-cu12 terpasang, foldernya ikut ditambahkan.
    Harus dipanggil SEBELUM `import faster_whisper`.
    """
    if os.name != "nt":
        return
    candidates = []
    try:
        import torch
        candidates.append(Path(torch.__file__).parent / "lib")
    except ImportError:
        pass
    try:
        import nvidia.cublas
        import nvidia.cudnn
        for pkg in (nvidia.cublas, nvidia.cudnn):
            candidates.append(Path(list(pkg.__path__)[0]) / "bin")
    except ImportError:
        pass
    for d in candidates:
        if d.is_dir():
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
            print(f"[DLL] ditambahkan: {d}")


add_cuda_dll_dirs()
from faster_whisper import WhisperModel  # noqa: E402  (sengaja setelah add_cuda_dll_dirs)

# ---------------- Konfigurasi ----------------
SAMPLE_RATE = 16000
DURATION = 5                       # detik
FRAMES = SAMPLE_RATE * DURATION    # 80.000 sampel
DEVICE_ID = None                   # isi nomor mic dari sd.query_devices() kalau default salah

MODEL_SIZE = "small"
COMPUTE_TYPE = "float16"
LANGUAGE = "id"
BEAM_SIZE = 5                      # default faster-whisper; dicatat agar perbandingan adil
N_RUNS = 5                         # jumlah run setelah warm-up

OUT_DIR = Path("runs/mic_test")    # folder runs/ sudah di-.gitignore
OUT_WAV = OUT_DIR / "debug_mic.wav"
SILENCE_PEAK = 0.01                # di bawah ini kemungkinan mic tidak menangkap suara


def transcribe_once(model, audio):
    """Transkripsi penuh; generator di-iterasi di dalam timer."""
    t0 = time.perf_counter()
    segments, _info = model.transcribe(audio, language=LANGUAGE, beam_size=BEAM_SIZE)
    text = " ".join(s.text.strip() for s in segments)
    return text, time.perf_counter() - t0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Parameter: model={MODEL_SIZE}, compute={COMPUTE_TYPE}, "
          f"lang={LANGUAGE}, beam={BEAM_SIZE}, durasi={DURATION}s\n")

    # 1. Muat model (bukan bagian dari latency)
    t0 = time.perf_counter()
    model = WhisperModel(MODEL_SIZE, device="cuda", compute_type=COMPUTE_TYPE)
    print(f"Model dimuat dalam {time.perf_counter() - t0:.2f} detik "
          f"(run pertama termasuk unduh model).\n")

    # 2. Rekam dari mic
    print(f"Mulai bicara sekarang selama {DURATION} detik...")
    rec = sd.rec(FRAMES, samplerate=SAMPLE_RATE, channels=1,
                 dtype="float32", device=DEVICE_ID)
    sd.wait()
    audio = rec.squeeze()
    print("Rekaman selesai.")

    # 3. Cek level audio
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    print(f"Level audio: peak={peak:.4f}, RMS={rms:.4f}")
    if peak < SILENCE_PEAK:
        print("PERINGATAN: audio hampir hening. Cek mic/DEVICE_ID; "
              "Whisper bisa berhalusinasi pada audio hening.")

    # 4. Simpan WAV untuk didengarkan ulang
    sf.write(OUT_WAV, audio, SAMPLE_RATE)
    print(f"Audio disimpan ke {OUT_WAV}\n")

    # 5. Warm-up (tidak dihitung)
    text, t_warm = transcribe_once(model, audio)
    print(f"[Warm-up] waktu proses {t_warm:.3f} s | RTF {t_warm / DURATION:.3f}")
    print(f"Teks: {text}\n")

    # 6. Run terukur
    times = []
    for i in range(1, N_RUNS + 1):
        _, t = transcribe_once(model, audio)
        times.append(t)
        print(f"[Run {i}] waktu proses {t:.3f} s | RTF {t / DURATION:.3f}")

    med = statistics.median(times)
    print(f"\nMedian waktu proses: {med:.3f} s | RTF median: {med / DURATION:.3f}")
    print(f"Rata-rata: {statistics.mean(times):.3f} s | "
          f"min {min(times):.3f} s | max {max(times):.3f} s")
    print("Catatan: latency yang dialami pengguna ≈ durasi rekaman + waktu proses "
          "(skrip ini belum streaming).")


if __name__ == "__main__":
    main()