"""Live Technical Lecture Subtitler — aplikasi web lokal.

Jalankan dari root repo:
    python app/server.py                    # sumber audio: mic laptop
    python app/server.py --wav FILE.wav     # putar file WAV dengan kecepatan asli (demo tanpa bicara)
    python app/server.py --model models/ct2_finetuned   # pakai model hasil fine-tuning (bisa digabung dengan --wav)
Lalu buka http://127.0.0.1:8000 di browser.

Semua inferensi ASR berjalan lokal di laptop (faster-whisper di GPU); browser hanya menampilkan hasil.
"""
import asyncio
import json
import queue
import re
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stream_v1 as core  # noqa: E402  (LocalAgreementStreamer, load_model, load_wav, join_words)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402

STATIC = Path(__file__).parent / "static"
GLOSSARY_PATH = ROOT / "glossary" / "speech_recognition.txt"
OUT_DIR = ROOT / "runs" / "app"


# ---------------- Glossary tracker ----------------
def tokens(text: str) -> list[str]:
    """Pecah teks jadi kata huruf kecil; tanda baca & tanda hubung jadi pemisah."""
    return re.sub(r"[^\w]+", " ", text.lower()).split()


def load_glossary_entries(path: Path) -> list[dict]:
    """Satu istilah per baris. 'Hidden Markov Model | HMM' = satu istilah dengan alias."""
    entries = []
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        forms = [f.strip() for f in line.split("|") if f.strip()]
        if forms:
            entries.append({"term": forms[0], "forms": forms,
                            "forms_tok": [tokens(f) for f in forms]})
    return entries


class GlossaryTracker:
    """Menghitung kemunculan istilah di teks FINAL dan mencatat kapan pertama disebut."""

    def __init__(self, entries):
        self.entries = entries
        self.toks: list[str] = []
        self.covered: set[int] = set()   # posisi kata yang sudah jadi bagian istilah
        self.counts = {e["term"]: 0 for e in entries}
        self.first: dict[str, float] = {}

    def add(self, new_words):
        if not new_words:
            return
        old_len = len(self.toks)
        self.toks += tokens("".join(w.text for w in new_words))
        t_mention = round(new_words[-1].end, 1)
        # Kumpulkan semua kecocokan yang berakhir di bagian baru
        matches = []
        for e in self.entries:
            for form in e["forms_tok"]:
                n = len(form)
                if n == 0:
                    continue
                for i in range(max(0, old_len - n + 1), len(self.toks) - n + 1):
                    if self.toks[i:i + n] == form:
                        matches.append((n, i, e["term"]))
        # Istilah terpanjang menang: "Mel spectrogram" tidak ikut dihitung sebagai "spectrogram"
        for n, i, term in sorted(matches, key=lambda m: -m[0]):
            span = set(range(i, i + n))
            if span & self.covered:
                continue
            self.covered |= span
            self.counts[term] += 1
            self.first.setdefault(term, t_mention)

    def snapshot(self):
        mentioned = [{"term": t, "count": c, "first": self.first[t]}
                     for t, c in self.counts.items() if c > 0]
        mentioned.sort(key=lambda x: x["first"])
        return mentioned


# ---------------- Satu sesi rekaman ----------------
class Session:
    def __init__(self, model, entries, use_glossary: bool, wav_path, emit):
        prompt_terms = [e["term"] for e in entries] if use_glossary else []
        self.streamer = core.LocalAgreementStreamer(model, prompt_terms)
        self.tracker = GlossaryTracker(entries)
        self.use_glossary = use_glossary
        self.wav_path = wav_path
        self.emit = emit
        self.stop_evt = threading.Event()
        self.proc_times: list[float] = []
        self.lags: list[float] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    # Sumber audio: generator yang menghasilkan potongan audio setiap ±STEP detik
    def _mic_chunks(self):
        import sounddevice as sd
        q: queue.Queue = queue.Queue()

        def callback(indata, frames, time_info, status):
            if status:
                print(f"[WARNING] {status}", file=sys.stderr)
            q.put(indata[:, 0].copy())

        with sd.InputStream(samplerate=core.SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=core.BLOCK_SIZE, callback=callback):
            while not self.stop_evt.is_set():
                time.sleep(core.STEP)
                chunks = []
                while True:
                    try:
                        chunks.append(q.get_nowait())
                    except queue.Empty:
                        break
                yield np.concatenate(chunks) if chunks else np.empty(0, np.float32)

    def _wav_chunks(self):
        audio = core.load_wav(Path(self.wav_path))
        step_len = int(core.STEP * core.SAMPLE_RATE)
        for i in range(0, len(audio), step_len):
            if self.stop_evt.is_set():
                return
            time.sleep(core.STEP)  # kecepatan asli, seperti mic
            yield audio[i:i + step_len]

    def _run(self):
        self.emit({"type": "status", "status": "listening"})
        start = time.perf_counter()
        source = self._wav_chunks() if self.wav_path else self._mic_chunks()
        try:
            for chunk in source:
                if len(chunk):
                    self.streamer.add_audio(chunk)
                if self.streamer.buffer_duration() < core.MIN_BUFFER_S:
                    continue
                t0 = time.perf_counter()
                new_final, partial = self.streamer.step()
                proc = time.perf_counter() - t0
                now = time.perf_counter() - start
                self.proc_times.append(proc)
                self.lags += [now - w.end for w in new_final]
                self.tracker.add(new_final)
                self._emit_update(now, new_final, partial, proc)
        except Exception as exc:  # tampilkan error di UI, jangan diam-diam mati
            self.emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            rest = self.streamer.flush()
            self.tracker.add(rest)
            now = time.perf_counter() - start
            self._emit_update(now, rest, [], 0.0)
            saved = self._save()
            self.emit({"type": "stopped", "saved": saved, "summary": self._summary()})

    def _emit_update(self, now, new_final, partial, proc):
        self.emit({
            "type": "update",
            "t": round(now, 1),
            # teks final mentah (dengan spasi asli) supaya bisa langsung disambung di browser
            "final": "".join(w.text for w in new_final),
            "partial": core.join_words(partial),
            "proc": round(proc, 2),
            "latency_median": round(statistics.median(self.lags), 2) if self.lags else None,
            "buffer": round(self.streamer.buffer_duration(), 1),
            "terms": self.tracker.snapshot(),
        })

    def _summary(self):
        s = {"system": "b2" if self.use_glossary else "b1",
             "source": f"wav:{self.wav_path}" if self.wav_path else "mic",
             "n_update": len(self.proc_times)}
        if self.proc_times:
            s["proses_median_s"] = round(statistics.median(self.proc_times), 3)
            s["proses_maks_s"] = round(max(self.proc_times), 3)
            s["update_lebih_lambat_dari_step"] = sum(p > core.STEP for p in self.proc_times)
        if self.lags:
            s["latency_final_median_s"] = round(statistics.median(self.lags), 3)
            s["latency_final_maks_s"] = round(max(self.lags), 3)
        return s

    def _save(self):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        base = OUT_DIR / f"session_{time.strftime('%Y%m%d_%H%M%S')}"
        base.with_suffix(".txt").write_text(core.join_words(self.streamer.committed),
                                            encoding="utf-8")
        data = {**self._summary(), "model": STATE["model_path"] or core.MODEL_SIZE,
                "glossary": self.tracker.snapshot()}
        base.with_suffix(".json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
        return str(base.relative_to(ROOT))


# ---------------- Server web ----------------
app = FastAPI()
STATE = {"model": None, "model_path": None, "entries": [], "wav": None, "session": None}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    outq: asyncio.Queue = asyncio.Queue()

    def emit(msg):  # dipanggil dari thread sesi
        loop.call_soon_threadsafe(outq.put_nowait, msg)

    await websocket.send_json({
        "type": "hello",
        "source": "file" if STATE["wav"] else "mic",
        "glossary": [e["term"] for e in STATE["entries"]],
        "forms": [f for e in STATE["entries"] for f in e["forms"]],
    })

    async def sender():
        while True:
            await websocket.send_json(await outq.get())

    send_task = asyncio.create_task(sender())
    try:
        while True:
            data = await websocket.receive_json()
            current = STATE["session"]
            if data.get("action") == "start":
                if current and current.thread.is_alive():
                    continue
                session = Session(STATE["model"], STATE["entries"],
                                  bool(data.get("glossary")), STATE["wav"], emit)
                STATE["session"] = session
                session.thread.start()
            elif data.get("action") == "stop" and current:
                current.stop_evt.set()
    except WebSocketDisconnect:
        if STATE["session"]:
            STATE["session"].stop_evt.set()
    finally:
        send_task.cancel()


def main(args):
    import uvicorn
    STATE["wav"] = args[args.index("--wav") + 1] if "--wav" in args else None
    STATE["model_path"] = args[args.index("--model") + 1] if "--model" in args else None
    if STATE["model_path"] and not Path(STATE["model_path"]).is_dir():
        sys.exit(f"Folder model tidak ditemukan: {STATE['model_path']}")
    STATE["entries"] = load_glossary_entries(GLOSSARY_PATH)
    print(f"Glossary: {len(STATE['entries'])} istilah | Sumber: {STATE['wav'] or 'mic'}")
    print(f"Memuat model {STATE['model_path'] or core.MODEL_SIZE} (sekali di awal)...")
    STATE["model"] = core.load_model(STATE["model_path"])
    print("Siap. Buka http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main(sys.argv[1:])
