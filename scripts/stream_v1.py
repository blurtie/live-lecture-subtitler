"""Streaming v1: LocalAgreement + pemotongan buffer + VAD.

Cara pakai (jalankan dari root repo):
    python scripts/stream_v1.py                         # B1, dari mic
    python scripts/stream_v1.py --glossary              # B2 (glossary sebagai prompt), dari mic
    python scripts/stream_v1.py --save-audio            # rekaman mic ikut disimpan ke WAV
    python scripts/stream_v1.py --wav FILE.wav          # B1, audio dari file (cepat)
    python scripts/stream_v1.py --wav FILE.wav --glossary
    python scripts/stream_v1.py --wav FILE.wav --realtime   # file diputar dengan kecepatan asli
    python scripts/stream_v1.py --wav FILE.wav --model models/ct2_finetuned   # model fine-tuned (FT / FT+G)
    python scripts/stream_v1.py --test                  # uji logika tanpa mic/GPU
"""
import os
import queue
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------- Konfigurasi ----------------
SAMPLE_RATE = 16000
BLOCK_SIZE = 1600            # 0,1 detik per potongan dari mic
STEP = 1.0                   # detik antar update
MIN_BUFFER_S = 1.0           # jangan transkrip kalau buffer < 1 detik
MAX_BUFFER_S = 15.0          # di atas ini, buffer dipotong sampai kata final terakhir
HARD_MAX_S = 25.0            # batas aman (jendela Whisper 30 detik): paksa final kalau terlewati
PROMPT_CHARS = 150           # panjang konteks dari teks final sebelumnya

MODEL_SIZE = "small"
COMPUTE_TYPE = "float16"
LANGUAGE = "id"
BEAM_SIZE = 1

GLOSSARY_PATH = Path("glossary/speech_recognition.txt")
OUT_DIR = Path("runs/stream_v1")


# ---------------- Perbaikan DLL CUDA (Windows) ----------------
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


# ---------------- Logika LocalAgreement (tanpa mic/GPU) ----------------
@dataclass
class Word:
    start: float   # detik, waktu absolut sejak stream mulai
    end: float
    text: str      # token asli dari Whisper, termasuk spasi depannya (untuk ditampilkan)


def norm(text: str) -> str:
    """Bentuk pembanding: huruf kecil, tanpa tanda baca/spasi."""
    return re.sub(r"[^\w]", "", text.lower())


def common_prefix(prev: list[Word], curr: list[Word]) -> list[Word]:
    """Kata-kata dari `curr` yang sepakat dengan `prev` dari awal, tanpa terputus."""
    agreed = []
    for p, c in zip(prev, curr):
        if norm(p.text) != norm(c.text):
            break
        agreed.append(c)
    return agreed


def join_words(words: list[Word]) -> str:
    """Gabungkan token sesuai spasi aslinya, supaya 'teman' + '-teman' jadi 'teman-teman'."""
    return "".join(w.text for w in words).strip()


def drop_overlap(new: list[Word], committed: list[Word], max_n: int = 5) -> list[Word]:
    """Buang kata di awal `new` yang mengulang ekor teks final (n-gram 1..max_n)."""
    for n in range(min(max_n, len(new), len(committed)), 0, -1):
        if [norm(w.text) for w in committed[-n:]] == [norm(w.text) for w in new[:n]]:
            return new[n:]
    return new


def load_glossary(path: Path) -> list[str]:
    """Satu istilah per baris; kalau ada alias 'A | B', yang dipakai bentuk utama A."""
    if not path.exists():
        return []
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            terms.append(line.split("|")[0].strip())
    return terms


class LocalAgreementStreamer:
    def __init__(self, model, glossary_terms=None):
        self.model = model
        self.glossary = glossary_terms or []
        self.buffer = np.empty(0, dtype=np.float32)
        self.offset = 0.0               # waktu sampel pertama buffer (detik sejak mulai)
        self.committed: list[Word] = []  # teks final
        self.prev: list[Word] = []       # hipotesis belum final dari update sebelumnya

    def add_audio(self, audio: np.ndarray):
        self.buffer = np.concatenate([self.buffer, audio])

    def buffer_duration(self) -> float:
        return len(self.buffer) / SAMPLE_RATE

    def last_committed_end(self) -> float:
        return self.committed[-1].end if self.committed else 0.0

    def prompt(self):
        # Konteks = teks final yang audionya sudah dibuang dari buffer.
        context = join_words([w for w in self.committed if w.end <= self.offset])
        context = context[-PROMPT_CHARS:]
        if self.glossary:
            context = ", ".join(self.glossary) + ". " + context
        return context.strip() or None

    def transcribe_buffer(self) -> list[Word]:
        segments, _ = self.model.transcribe(
            self.buffer,
            language=LANGUAGE,
            beam_size=BEAM_SIZE,
            word_timestamps=True,
            vad_filter=True,                                  # cegah halusinasi saat hening
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            initial_prompt=self.prompt(),
        )
        words = []
        for seg in segments:                                  # generator: proses terjadi di sini
            for w in seg.words or []:
                if norm(w.word):
                    words.append(Word(self.offset + w.start, self.offset + w.end, w.word))
        return words

    def step(self):
        """Satu update. Mengembalikan (kata yang baru final, kata partial)."""
        words = self.transcribe_buffer()
        new = [w for w in words if w.start > self.last_committed_end() - 0.1]
        new = drop_overlap(new, self.committed)
        agreed = common_prefix(self.prev, new)
        self.committed.extend(agreed)
        self.prev = new[len(agreed):]
        self.trim()
        return agreed, self.prev

    def trim(self):
        if self.buffer_duration() <= MAX_BUFFER_S:
            return
        nothing_final_in_buffer = self.last_committed_end() <= self.offset
        if nothing_final_in_buffer and not self.prev:
            # Tidak ada ucapan: buang semua kecuali 1 detik terakhir.
            keep = SAMPLE_RATE
            cut = max(0, len(self.buffer) - keep)
        else:
            if nothing_final_in_buffer and self.buffer_duration() > HARD_MAX_S:
                # Belum pernah sepakat terlalu lama: paksa hipotesis jadi final.
                self.committed.extend(self.prev)
                self.prev = []
            cut_time = self.last_committed_end()
            cut = int(round((cut_time - self.offset) * SAMPLE_RATE))
            cut = max(0, min(cut, len(self.buffer)))
        self.buffer = self.buffer[cut:]
        self.offset += cut / SAMPLE_RATE

    def flush(self) -> list[Word]:
        """Saat berhenti: sisa hipotesis dianggap final."""
        rest = self.prev
        self.committed.extend(rest)
        self.prev = []
        return rest


# ---------------- Uji logika tanpa mic ----------------
def _words(s: str) -> list[Word]:
    return [Word(i, i + 0.5, t) for i, t in enumerate(s.split())]


def run_tests():
    def texts(ws):
        return [w.text for w in ws]

    a = common_prefix(_words("ok teman-teman hari ini kita"),
                      _words("ok teman-teman hari ini kita lanjut membahas"))
    assert texts(a) == "ok teman-teman hari ini kita".split(), texts(a)

    b = common_prefix(_words("kita potong perform biasanya"),
                      _words("kita potong per frame biasanya"))
    assert texts(b) == ["kita", "potong"], texts(b)

    c = common_prefix(_words("Ok, teman-teman hari"), _words("ok teman-teman, hari ini"))
    assert texts(c) == ["ok", "teman-teman,", "hari"], texts(c)

    d = drop_overlap(_words("ini kita lanjut"), _words("hari ini kita"))
    assert texts(d) == ["lanjut"], texts(d)

    e = common_prefix([], _words("halo semua"))
    assert texts(e) == [], texts(e)

    f = join_words([Word(0, 1, " teman"), Word(1, 2, "-teman"), Word(2, 3, " hari")])
    assert f == "teman-teman hari", f

    print("Semua tes lulus.")


# ---------------- Program utama ----------------
def load_model(model_path: str | None = None):
    add_cuda_dll_dirs()
    from faster_whisper import WhisperModel
    model = WhisperModel(model_path or MODEL_SIZE, device="cuda", compute_type=COMPUTE_TYPE)
    # Warm-up: panggilan pertama ke GPU selalu lebih lambat
    segs, _ = model.transcribe(np.zeros(SAMPLE_RATE, np.float32), language=LANGUAGE,
                               beam_size=BEAM_SIZE, word_timestamps=True)
    list(segs)
    return model


def load_wav(path: Path) -> np.ndarray:
    """Baca WAV jadi float32 mono 16 kHz."""
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


class Recorder:
    """Mencatat hasil setiap update dan menghitung metrik di akhir."""

    def __init__(self):
        self.proc_times: list[float] = []
        self.final_lags: list[float] = []

    def log(self, now_s, interval, streamer, proc, new_final, partial):
        self.proc_times.append(proc)
        # Latency final per kata ≈ saat kata jadi final − saat kata selesai diucapkan
        self.final_lags += [now_s - w.end for w in new_final]
        print(f"[t={now_s:5.1f}s | jeda={interval:4.2f}s | "
              f"buffer={streamer.buffer_duration():4.1f}s | proses={proc:4.2f}s] "
              f"FINAL+: {join_words(new_final)}  ||  PARTIAL: {join_words(partial)}")

    def summary(self) -> dict:
        s = {"n_update": len(self.proc_times)}
        if self.proc_times:
            s["proses_median_s"] = round(statistics.median(self.proc_times), 3)
            s["proses_maks_s"] = round(max(self.proc_times), 3)
            s["update_lebih_lambat_dari_step"] = sum(p > STEP for p in self.proc_times)
        if self.final_lags:
            s["latency_final_median_s"] = round(statistics.median(self.final_lags), 3)
            s["latency_final_mean_s"] = round(statistics.mean(self.final_lags), 3)
            s["latency_final_maks_s"] = round(max(self.final_lags), 3)
        return s


def run_mic(streamer, rec: Recorder, save_audio: bool):
    """Sumber audio: mic laptop, real-time."""
    import sounddevice as sd

    q: queue.Queue = queue.Queue()
    recorded = []

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[WARNING] {status}", file=sys.stderr)
        q.put(indata[:, 0].copy())

    print("Mulai merekam. Tekan Ctrl+C untuk berhenti.\n")
    start = time.perf_counter()
    last = start
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=BLOCK_SIZE, callback=callback):
            while True:
                time.sleep(STEP)
                chunks = []
                while True:
                    try:
                        chunks.append(q.get_nowait())
                    except queue.Empty:
                        break
                if chunks:
                    audio = np.concatenate(chunks)
                    streamer.add_audio(audio)
                    if save_audio:
                        recorded.append(audio)
                if streamer.buffer_duration() < MIN_BUFFER_S:
                    continue
                t0 = time.perf_counter()
                new_final, partial = streamer.step()
                proc = time.perf_counter() - t0
                now = time.perf_counter()
                rec.log(now - start, now - last, streamer, proc, new_final, partial)
                last = now
    except KeyboardInterrupt:
        pass

    if save_audio and recorded:
        import soundfile as sf
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        wav_out = OUT_DIR / f"mic_{time.strftime('%Y%m%d_%H%M%S')}.wav"
        sf.write(str(wav_out), np.concatenate(recorded), SAMPLE_RATE)
        print(f"\nAudio mic disimpan ke {wav_out}")


def run_wav(streamer, rec: Recorder, path: Path, realtime: bool):
    """Sumber audio: file WAV, dialirkan per 0,1 detik seperti dari mic.

    Waktu 't' di sini adalah waktu AUDIO (berapa detik audio sudah masuk) + waktu proses,
    sehingga latency yang dihitung setara dengan kalau audio ini diputar secara real-time.
    Dengan --realtime, script juga benar-benar menunggu seperti mic (untuk demo/cek visual).
    """
    audio = load_wav(path)
    total_s = len(audio) / SAMPLE_RATE
    print(f"Memproses {path} ({total_s:.1f} detik audio)\n")
    blocks_per_step = int(round(STEP * SAMPLE_RATE / BLOCK_SIZE))
    fed = 0
    last_t = 0.0
    while fed < len(audio):
        step_audio = audio[fed: fed + blocks_per_step * BLOCK_SIZE]
        fed += len(step_audio)
        streamer.add_audio(step_audio)
        if realtime:
            time.sleep(len(step_audio) / SAMPLE_RATE)
        if streamer.buffer_duration() < MIN_BUFFER_S:
            continue
        t0 = time.perf_counter()
        new_final, partial = streamer.step()
        proc = time.perf_counter() - t0
        now_t = fed / SAMPLE_RATE + proc
        rec.log(now_t, now_t - last_t, streamer, proc, new_final, partial)
        last_t = now_t
    # Ekor audio: beri beberapa update tambahan tanpa audio baru supaya kata terakhir bisa disepakati
    for _ in range(2):
        if streamer.buffer_duration() < MIN_BUFFER_S or not streamer.prev:
            break
        t0 = time.perf_counter()
        new_final, partial = streamer.step()
        proc = time.perf_counter() - t0
        now_t = fed / SAMPLE_RATE + proc
        rec.log(now_t, now_t - last_t, streamer, proc, new_final, partial)
        last_t = now_t


def main(args: list[str]):
    use_glossary = "--glossary" in args
    wav_path = Path(args[args.index("--wav") + 1]) if "--wav" in args else None
    realtime = "--realtime" in args
    save_audio = "--save-audio" in args
    model_path = args[args.index("--model") + 1] if "--model" in args else None
    if model_path and not Path(model_path).is_dir():
        sys.exit(f"Folder model tidak ditemukan: {model_path}")

    glossary = load_glossary(GLOSSARY_PATH) if use_glossary else []
    if model_path:                       # model fine-tuned
        system = "ftg" if use_glossary else "ft"
    else:                                # Whisper-small asli
        system = "b2" if use_glossary else "b1"
    source = f"wav:{wav_path}" if wav_path else "mic"
    print(f"Sistem: {system.upper()} ({'glossary, ' + str(len(glossary)) + ' istilah' if use_glossary else 'tanpa glossary'})"
          f" | Sumber: {source}")
    print(f"Parameter: model={model_path or MODEL_SIZE}, compute={COMPUTE_TYPE}, lang={LANGUAGE}, "
          f"beam={BEAM_SIZE}, step={STEP}s, max_buffer={MAX_BUFFER_S}s")

    model = load_model(model_path)
    streamer = LocalAgreementStreamer(model, glossary)
    rec = Recorder()

    if wav_path:
        run_wav(streamer, rec, wav_path, realtime)
    else:
        run_mic(streamer, rec, save_audio)

    streamer.flush()
    transcript = join_words(streamer.committed)
    summary = rec.summary()
    print("\n=== Transkrip final ===")
    print(transcript)
    print("\n=== Ringkasan ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    # Simpan transkrip + metrik dengan nama yang menyebut sistem dan sumber audio
    import json
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_tag = wav_path.stem if wav_path else "mic"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = OUT_DIR / f"{system}_{src_tag}_{stamp}"
    base.with_suffix(".txt").write_text(transcript, encoding="utf-8")
    meta = {
        "system": system, "source": source, "glossary_terms": len(glossary),
        "model": model_path or MODEL_SIZE, "compute_type": COMPUTE_TYPE, "language": LANGUAGE,
        "beam_size": BEAM_SIZE, "step_s": STEP, "max_buffer_s": MAX_BUFFER_S,
        **summary,
    }
    base.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nTranskrip & metrik disimpan ke {base}.txt / .json")


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_tests()
    else:
        main(sys.argv[1:])
