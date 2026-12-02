import os
import queue
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd


# BARU: perbaikan DLL CUDA 12 di Windows (sama seperti di mic_test.py).
# Harus dipanggil SEBELUM `from faster_whisper import WhisperModel`.
def add_cuda_dll_dirs():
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


add_cuda_dll_dirs()
from faster_whisper import WhisperModel  # noqa: E402

# ---------------- Konfigurasi ----------------
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_DURATION = 0.1                             # detik
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)   # 1600 frames
STEP = 1.0                                       # detik

MODEL_SIZE = "small"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"
LANGUAGE = "id"       # DIUBAH: kuliah berbahasa Indonesia (+ istilah Inggris)
BEAM_SIZE = 1         # BARU: dicatat sebagai keputusan desain (greedy, demi kecepatan)

audio_queue: queue.Queue[np.ndarray] = queue.Queue()


def audio_callback(indata, frames, time_info, status):
    """Dipanggil di thread terpisah oleh sounddevice setiap 0.1 detik."""
    if status:
        print(f"[WARNING] Audio status: {status}", file=sys.stderr)
    audio_queue.put(indata[:, 0].copy())


def warmup(model: WhisperModel):
    """Pemanasan CUDA/cuDNN dengan 1 detik audio hening."""
    print("Melakukan warm-up model...")
    dummy_audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    t0 = time.perf_counter()
    segments, _ = model.transcribe(dummy_audio, language=LANGUAGE,   # DIUBAH
                                   beam_size=BEAM_SIZE)
    _ = list(segments)
    print(f"Warm-up selesai dalam {time.perf_counter() - t0:.2f}s.\n")


def main():
    print(f"Parameter: model={MODEL_SIZE}, compute={COMPUTE_TYPE}, "
          f"lang={LANGUAGE}, beam={BEAM_SIZE}, step={STEP}s")       # BARU
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    warmup(model)

    buffer = np.empty(0, dtype=np.float32)
    start_time = time.perf_counter()
    last_update = start_time                                         # BARU

    print("Mulai merekam... Bicara selama 60-90 detik. Tekan Ctrl+C untuk berhenti.\n")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            callback=audio_callback,
        ):
            while True:
                time.sleep(STEP)

                chunks = []
                while True:
                    try:
                        chunks.append(audio_queue.get_nowait())
                    except queue.Empty:
                        break

                if chunks:
                    buffer = np.concatenate([buffer] + chunks)

                buffer_duration = len(buffer) / SAMPLE_RATE

                if buffer_duration > 1.0:
                    # BARU: level 1 detik terakhir, untuk mengenali saat kamu diam
                    last_sec = buffer[-SAMPLE_RATE:]
                    rms_last = float(np.sqrt(np.mean(last_sec ** 2)))

                    t_proc_start = time.perf_counter()
                    segments, _ = model.transcribe(
                        buffer,
                        language=LANGUAGE,                           # DIUBAH
                        beam_size=BEAM_SIZE,
                    )
                    text = " ".join(seg.text.strip() for seg in segments).strip()
                    proc_time = time.perf_counter() - t_proc_start

                    now = time.perf_counter()
                    elapsed = now - start_time
                    interval = now - last_update                     # BARU
                    last_update = now
                    print(
                        f"[t={elapsed:5.1f}s | jeda={interval:4.2f}s | "
                        f"buffer={buffer_duration:5.1f}s | proses={proc_time:4.2f}s | "
                        f"rms1s={rms_last:.4f}] {text}"
                    )

    except KeyboardInterrupt:
        print("\nRekaman dihentikan oleh pengguna. Selesai.")


if __name__ == "__main__":
    main()