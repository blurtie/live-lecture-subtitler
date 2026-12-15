"""Evaluasi test set: WER, recall istilah glossary, dan latensi dari run stream_v1.

Cara pakai (dari root repo):
    python scripts/evaluate.py                 # semua run di runs/stream_v1 yang cocok dengan data/test
    python scripts/evaluate.py --show-errors   # + daftar substitusi terbanyak per sistem

Pasangan file:
    data/test/<seg>_ref.txt        referensi manual (seg = s3, s5, s6, ...)
    runs/stream_v1/<sistem>_<seg>_test_<stamp>.txt/.json   output stream_v1.py --wav data/test/<seg>_test.wav
Kalau ada beberapa run untuk sistem + segmen yang sama, yang terbaru dipakai.

Output:
    results/eval_test_runs.csv     satu baris per (sistem, segmen)
    results/eval_test_summary.csv  satu baris per sistem (digabung semua segmen)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import jiwer

REF_DIR = Path("data/test")
RUN_DIR = Path("runs/stream_v1")
GLOSSARY_PATH = Path("glossary/speech_recognition.txt")
OUT_DIR = Path("results")

# Istilah yang ditambahkan SETELAH pilot (dijustifikasi dari isi kuliah s3).
# Recall utama dihitung tanpa istilah ini; recall dengan semua istilah dilaporkan sebagai pendamping.
ADDED_AFTER_PILOT = {"hmm", "gmm", "argmax", "bayes theorem", "deep learning"}

# Normalisasi ejaan: diterapkan SAMA ke referensi dan hipotesis (lihat docs/transcription_guide.md).
# Hanya varian ejaan/ucapan informal dari kata yang sama, bukan sinonim.
NORMALIZE_MAP = {
    "temen": "teman", "kalo": "kalau", "liat": "lihat", "kemaren": "kemarin",
    "belom": "belum", "sebenernya": "sebenarnya", "abis": "habis", "karna": "karena",
    "tau": "tahu", "denger": "dengar", "kedengeran": "kedengaran", "pake": "pakai",
    "gk": "gak", "ga": "gak", "nggak": "gak", "ngak": "gak", "enggak": "gak", "engga": "gak",
    "gkpapa": "gak papa", "gakpapa": "gak papa", "gapapa": "gak papa", "nggakpapa": "gak papa",
    "didalam": "di dalam", "kedalam": "ke dalam",
    "focus": "fokus", "projek": "proyek", "system": "sistem",
    "ok": "oke", "okay": "oke", "okey": "oke",
    "nol": "0", "satu": "1", "dua": "2", "tiga": "3", "empat": "4", "lima": "5",
    "enam": "6", "tujuh": "7", "delapan": "8", "sembilan": "9", "sepuluh": "10",
}
DROP_TOKENS = {"[nama]", "[?]"}       # penanda di referensi, tidak dinilai


def normalize(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\[\d+:\d\d\]", " ", t)                 # penanda waktu [mm:ss]
    for tok in DROP_TOKENS:
        t = t.replace(tok, " ")
    t = t.replace("-", " ")                              # teman-teman == teman teman
    t = re.sub(r"[^\w\s]", " ", t)                       # tanda baca
    t = re.sub(r"\s+nya\b", "nya", t)                    # "noise nya" == "noisenya"
    words = []
    for w in t.split():
        words.extend(NORMALIZE_MAP.get(w, w).split())
    return " ".join(words)


def load_terms(path: Path) -> list[tuple[str, list[str]]]:
    """[(nama kanonik, [varian ternormalisasi, ...])]; alias dipisah dengan '|'."""
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split("|") if p.strip()]
        terms.append((parts[0], sorted({normalize(p) for p in parts}, key=len, reverse=True)))
    return terms


def count_terms(text: str, terms) -> Counter:
    """Hitung istilah, pencocokan terpanjang dulu (Mel spectrogram tidak ikut dihitung sbg spectrogram)."""
    padded = f" {text} "
    variants = sorted(((v, name) for name, vs in terms for v in vs), key=lambda x: -len(x[0]))
    counts = Counter()
    for v, name in variants:
        pat = f" {v} "
        n = padded.count(pat)
        if n:
            counts[name] += n
            padded = padded.replace(pat, " " + "#" * len(v) + " ")  # tandai supaya tidak dihitung lagi
    return counts


def latest_runs() -> dict[tuple[str, str], Path]:
    """{(sistem, segmen): path .txt terbaru}"""
    runs = {}
    for txt in sorted(RUN_DIR.glob("*_test_*.txt")):
        m = re.match(r"(.+?)_(s\d+)_test_(\d{8}_\d{6})$", txt.stem)
        if not m:
            continue
        system, seg, _ = m.groups()
        if (REF_DIR / f"{seg}_ref.txt").exists():
            runs[(system, seg)] = txt          # sorted -> yang terakhir = stamp terbaru
    return runs


def main(args: list[str]):
    import pandas as pd

    terms = load_terms(GLOSSARY_PATH)
    core = [t for t in terms if t[0].lower() not in ADDED_AFTER_PILOT]
    runs = latest_runs()
    if not runs:
        print(f"Tidak ada run yang cocok. Jalankan dulu: python scripts/stream_v1.py --wav {REF_DIR}/s3_test.wav")
        return

    rows, subs = [], {}
    for (system, seg), txt in sorted(runs.items()):
        ref = normalize((REF_DIR / f"{seg}_ref.txt").read_text(encoding="utf-8"))
        hyp = normalize(txt.read_text(encoding="utf-8"))
        out = jiwer.process_words(ref, hyp)
        meta = json.loads(txt.with_suffix(".json").read_text(encoding="utf-8"))

        row = {"sistem": system, "segmen": seg, "model": meta.get("model"),
               "n_ref": len(ref.split()), "S": out.substitutions, "D": out.deletions,
               "I": out.insertions, "wer": out.wer,
               "latency_final_median_s": meta.get("latency_final_median_s"),
               "latency_final_maks_s": meta.get("latency_final_maks_s"),
               "proses_median_s": meta.get("proses_median_s"),
               "update_lebih_lambat_dari_step": meta.get("update_lebih_lambat_dari_step"),
               "run": txt.name}
        for label, tset in (("inti", core), ("semua", terms)):
            rc, hc = count_terms(ref, tset), count_terms(hyp, tset)
            row[f"istilah_ref_{label}"] = sum(rc.values())
            row[f"istilah_benar_{label}"] = sum(min(n, hc[k]) for k, n in rc.items())
            row[f"istilah_palsu_{label}"] = sum(max(0, n - rc[k]) for k, n in hc.items())
        rows.append(row)

        # Pasangan substitusi untuk analisis error
        try:
            rw, hw = ref.split(), hyp.split()
            c = subs.setdefault(system, Counter())
            for ch in out.alignments[0]:
                if ch.type == "substitute":
                    for i, j in zip(range(ch.ref_start_idx, ch.ref_end_idx),
                                    range(ch.hyp_start_idx, ch.hyp_end_idx)):
                        c[(rw[i], hw[j])] += 1
        except Exception as e:                                  # versi jiwer lain
            print(f"(daftar substitusi dilewati: {e})")

    df = pd.DataFrame(rows)
    for label in ("inti", "semua"):
        df[f"recall_{label}"] = df[f"istilah_benar_{label}"] / df[f"istilah_ref_{label}"].where(df[f"istilah_ref_{label}"] > 0)

    # Gabungan per sistem: WER = total error / total kata referensi (bukan rata-rata WER segmen)
    g = df.groupby("sistem")
    summ = pd.DataFrame({
        "segmen": g["segmen"].apply(lambda s: "+".join(sorted(s))),
        "n_ref": g["n_ref"].sum(),
        "wer": (g["S"].sum() + g["D"].sum() + g["I"].sum()) / g["n_ref"].sum(),
        "recall_inti": g["istilah_benar_inti"].sum() / g["istilah_ref_inti"].sum(),
        "recall_semua": g["istilah_benar_semua"].sum() / g["istilah_ref_semua"].sum(),
        "istilah_palsu_semua": g["istilah_palsu_semua"].sum(),
        "latency_median_s": g["latency_final_median_s"].median(),
        "latency_maks_s": g["latency_final_maks_s"].max(),
    }).reset_index()

    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / "eval_test_runs.csv", index=False)
    summ.to_csv(OUT_DIR / "eval_test_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== Per segmen ===")
    print(df[["sistem", "segmen", "n_ref", "S", "D", "I", "wer", "recall_inti", "recall_semua",
              "istilah_palsu_semua", "latency_final_median_s", "latency_final_maks_s"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== Gabungan per sistem ===")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nTersimpan: {OUT_DIR / 'eval_test_runs.csv'}, {OUT_DIR / 'eval_test_summary.csv'}")

    if "--show-errors" in args:
        for system, c in sorted(subs.items()):
            print(f"\n--- {system}: substitusi terbanyak (ref -> hyp) ---")
            for (r, h), n in c.most_common(15):
                print(f"{n:3d}  {r} -> {h}")


if __name__ == "__main__":
    main(sys.argv[1:])
