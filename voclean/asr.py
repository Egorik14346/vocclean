"""Speech-to-text with word timings -> JSON.

Usage:
  python -m voclean asr --wav track.wav --out track.asr.json [--model base] [--device cpu|cuda]
"""
import argparse
import json
import os
import time

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

TARGET = 16000


def load16k(path, start=None, end=None):
    x, sr = sf.read(path, always_2d=True, dtype="float32")
    x = x.mean(axis=1)
    if start is not None or end is not None:
        a = int((start or 0) * sr)
        b = int(end * sr) if end else len(x)
        x = x[a:b]
    if sr != TARGET:
        from math import gcd
        g = gcd(int(sr), TARGET)
        x = resample_poly(x, TARGET // g, int(sr) // g).astype(np.float32)
    return x


_MODELS = {}


def get_model(model, device, compute_type, threads=6):
    key = (model, device, compute_type, threads)
    if key not in _MODELS:
        _MODELS[key] = WhisperModel(model, device=device,
                                    compute_type=compute_type,
                                    cpu_threads=threads)
    return _MODELS[key]


def transcribe(audio, model="base", device="cpu", compute_type="int8",
               threads=6, beam=1, vad=False, initial_prompt=None):
    m = get_model(model, device, compute_type, threads)
    segs, info = m.transcribe(
        audio, language="ru", beam_size=beam, temperature=0.0,
        condition_on_previous_text=False, vad_filter=vad,
        word_timestamps=True, initial_prompt=initial_prompt,
    )
    words = []
    for s in segs:
        for w in (s.words or []):
            words.append({"w": w.word.strip(), "s": round(w.start, 3),
                          "e": round(w.end, 3), "p": round(float(w.probability or 0), 2)})
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="base")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute", default="int8")
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--vad", action="store_true")
    ap.add_argument("--offset", type=float, default=0.0)
    args = ap.parse_args()

    audio = load16k(args.wav)
    t = time.time()
    words = transcribe(audio, args.model, args.device, args.compute,
                       beam=args.beam, vad=args.vad)
    dt = time.time() - t
    dur = len(audio) / TARGET
    for w in words:
        w["s"] = round(w["s"] + args.offset, 3)
        w["e"] = round(w["e"] + args.offset, 3)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"dur": dur, "model": args.model, "device": args.device,
                   "words": words}, f, ensure_ascii=False, indent=0)
    print(f"{os.path.basename(args.wav)}: {dur:.0f}s audio -> {len(words)} words "
          f"in {dt:.0f}s ({dur/dt:.2f}x)")


if __name__ == "__main__":
    main()
