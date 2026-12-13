"""Does a confirmed audit hit survive in the CLEAN file?

`coverage_audit.py` lists the swear words the mat-prompt pass heard on the
ORIGINAL and the part of each word that is not covered by a cut. Arithmetic
only says the cut is short; it cannot say whether the word is still audible,
because a cut that is 0.1 s late can swallow the whole consonant.

This listens to the same place in the ORIGINAL and in the CLEAN file with two
models and no prompt at all. A word heard in the clean file is a leak. A word
heard only in the original means the cut does its job.

  python -m voclean hitleak               # every uncovered audit hit
  python -m voclean hitleak "Artist"      # only tracks matching a substring
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

from . import asr as ASR
from . import paths
from . import profanity as PF

ROOT = paths.MUSIC
WORK = paths.WORK
TMP = os.path.join(WORK, "tmp", "hitleak")
PAD = 0.7
NEAR = 0.35          # a hit counts when heard this close to the flagged span


def norm(w):
    return PF.normalise(w)


def is_mat(w):
    return bool(PF.classify(w) or PF.fuzzy(w) or "сиськ" in norm(w))


def clip(src, a, b, dst):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", src,
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst],
                   check=True)
    x, _ = sf.read(dst, dtype="int16")
    return x.astype(np.float32) / 32768.0


def listen(x, off):
    out = {}
    for model in ("base", "small"):
        words = ASR.transcribe(x, model=model, device="cpu",
                               compute_type="int8", beam=1, vad=False)
        out[model] = [(w["w"], round(off + w["s"], 2), round(off + w["e"], 2),
                       round(w["p"], 2)) for w in words]
    return out


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")]
    os.makedirs(TMP, exist_ok=True)

    struct = {r["file"].replace(" (clean).flac", ".mp3"): r.get("reg", [])
              for r in json.load(open(os.path.join(ROOT, "_verify_structure.json"),
                                      encoding="utf-8"))}
    audit = json.load(open(os.path.join(ROOT, "_audit_asr.json"), encoding="utf-8"))

    def uncovered(f, a, b):
        cov = sum(max(0.0, min(b, y) - max(a, x)) for x, y in struct.get(f, []))
        return (b - a) - cov

    jobs = []
    for r in audit:
        key = r["file"].replace(" (clean).flac", ".mp3")
        if want and not any(w.lower() in key.lower() for w in want):
            continue
        for h in r.get("hits", []):
            if h.get("p", 0) < 0.45:
                continue
            a, b = float(h["a"]), float(h["b"])
            if b - a < 0.1:
                b = a + 0.35
            if uncovered(key, a, b) < 0.15:
                continue
            jobs.append({"file": key, "word": h["word"], "a": a, "b": b,
                         "p": h["p"], "ctx": h.get("ctx", "")})

    jobs.sort(key=lambda r: (r["file"], r["a"]))
    print(f"{len(jobs)} uncovered hit(s) to listen to\n")

    src_map = {}
    for fn in os.listdir(ROOT):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".mp3", ".wav", ".flac", ".m4a"):
            src_map.setdefault(stem, fn)

    cache = {}
    rows = []
    for i, j in enumerate(jobs, 1):
        stem = j["file"][:-4]
        orig = src_map.get(stem)
        if not orig:
            print("!!! no original for", stem)
            continue
        o_path = os.path.join(ROOT, orig)
        c_path = os.path.join(ROOT, stem + " (clean).flac")
        if not os.path.exists(c_path):
            print("!!! no clean for", stem)
            continue
        a = max(0.0, j["a"] - PAD)
        b = j["b"] + PAD
        ck = (stem, round(a, 1), round(b, 1))
        if ck not in cache:
            xo = clip(o_path, a, b, os.path.join(TMP, "o.wav"))
            xc = clip(c_path, a, b, os.path.join(TMP, "c.wav"))
            cache[ck] = {"orig": listen(xo, a), "clean": listen(xc, a)}
        got = cache[ck]

        def nearby(items):
            return [w for w in items
                    if is_mat(w[0]) and w[3] >= 0.35
                    and w[2] >= j["a"] - NEAR and w[1] <= j["b"] + NEAR]

        o_hit = {m: nearby(got["orig"][m]) for m in got["orig"]}
        c_hit = {m: nearby(got["clean"][m]) for m in got["clean"]}
        verdict = "LEAK" if (c_hit["base"] or c_hit["small"]) else "cut works"
        rows.append({"file": j["file"], "flag": j["word"], "a": round(j["a"], 2),
                     "b": round(j["b"], 2), "p": j["p"], "ctx": j["ctx"],
                     "window": [round(a, 2), round(b, 2)],
                     "orig": got["orig"], "clean": got["clean"],
                     "orig_hit": o_hit, "clean_hit": c_hit, "verdict": verdict})
        mark = "LEAK" if verdict == "LEAK" else "  ok"
        print(f"[{i}/{len(jobs)}] {mark} {stem[:30]:30s} {j['word'].strip('.,!?'):9s} "
              f"{j['a']:7.2f}-{j['b']:6.2f}  clean said: "
              + (" | ".join("%s@%.2f" % (w[0], w[1]) for m in c_hit for w in c_hit[m])[:80]
                 or "-"))
        if verdict == "LEAK":
            for m in ("base", "small"):
                print("        clean %s: %s" % (m, " | ".join(
                    "%s@%.2f-%.2f p=%.2f" % w[:4] for w in got["clean"][m])[:170]))

    dst = os.path.join(WORK, "_hitleak.json")
    json.dump(rows, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    leaks = [r for r in rows if r["verdict"] == "LEAK"]
    print(f"\n{len(rows)} hit(s) listened, {len(leaks)} LEAK -> {dst}")
    for r in leaks:
        print("  LEAK %-34s %-9s %7.2f-%6.2f p=%.2f"
              % (r["file"][:-4][:34], r["flag"].strip(".,!?"), r["a"], r["b"], r["p"]))


if __name__ == "__main__":
    main()
