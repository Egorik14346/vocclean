"""Residual audit: find swear words that are still audible in the (clean) files.

Idea: transcribe the ORIGINAL mix, take every swear hit, and check how much of
it lies outside the cut regions of the matching (clean) file.  If the word is
not fully covered by a cut, it is still audible -> a missed spot.

  python -m voclean audit [--only SUBSTR] [--model base] [--p 0.3]

Writes _audit_asr.json / _audit_asr.txt next to the tracks.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import soundfile as sf

from . import asr as ASR
from . import paths
from . import profanity as PF

ROOT = paths.MUSIC
WORK = paths.WORK
TMP = os.path.join(WORK, "tmp", "audit")
STRUCT = os.path.join(ROOT, "_verify_structure.json")
EXTS = (".mp3", ".wav", ".flac", ".m4a", ".aiff", ".aif", ".opus", ".ogg")

PROMPT = ("Нахуй, похуй, охуеть, охуенно, пиздец, пиздато, блядь, бля, сука, суки, "
          "ебать, ебал, ебу, заебал, хуй, хуйня, жопа, мудак, долбоёб, уёбок, "
          "ебанутый, шлюха, дрочить, трахать, сиськи, шалава, давалки.")


def decode16(src, dst):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src,
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst], check=True)
    a, _ = sf.read(dst, dtype="int16")
    return (a.astype(np.float32) / 32768.0)


def load_regions():
    try:
        rows = json.load(open(STRUCT, encoding="utf-8"))
    except Exception:
        return {}
    return {r["file"]: r.get("reg", []) for r in rows}


def overlap(a, b, regs):
    """total seconds of [a,b] covered by cut regions"""
    tot = 0.0
    for x, y in regs:
        lo, hi = max(a, x), min(b, y)
        if hi > lo:
            tot += hi - lo
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--model", default="base")
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--beam", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    regs = load_regions()

    files = []
    for fn in sorted(os.listdir(ROOT)):
        if not fn.endswith(" (clean).flac"):
            continue
        if args.only and not any(o.lower() in fn.lower() for o in args.only):
            continue
        files.append(fn)

    print(f"{len(files)} tracks", flush=True)
    t0 = time.time()
    rows = []
    for i, fn in enumerate(files, 1):
        stem = fn[: -len(" (clean).flac")]
        src = None
        for f2 in os.listdir(ROOT):
            if os.path.splitext(f2)[0] == stem and os.path.splitext(f2)[1].lower() in EXTS:
                src = os.path.join(ROOT, f2)
                break
        if not src:
            print(f"[{i}/{len(files)}] NO SOURCE {stem}", flush=True)
            continue
        try:
            wav = os.path.join(TMP, "a.wav")
            x = decode16(src, wav)
            words = ASR.transcribe(x, model=args.model, device="cpu", compute_type="int8",
                                   beam=args.beam, vad=False, initial_prompt=PROMPT)
            r = regs.get(fn, [])
            cand = []
            for k, w in enumerate(words):
                hit = PF.classify(w["w"]) or PF.fuzzy(w["w"])
                if not hit or w.get("p", 0) < args.p:
                    continue
                cov = overlap(w["s"], w["e"], r)
                exposed = max(0.0, (w["e"] - w["s"]) - cov)
                ctx = " ".join(t["w"] for t in words[max(0, k - 4):k + 5])
                cand.append({"word": w["w"], "hit": hit, "a": float(w["s"]),
                             "b": float(w["e"]), "p": float(w["p"]),
                             "exposed": round(float(exposed), 2),
                             "inside_cut": bool(exposed < 0.05), "ctx": ctx})
            misses = [c for c in cand if not c["inside_cut"]]
            rows.append({"file": fn, "src": os.path.basename(src),
                         "words": len(words), "cuts": len(r),
                         "hits": cand, "misses": misses})
            tag = f"{len(misses)} MISS" if misses else "clean"
            print(f"[{i}/{len(files)}] {stem[:40]:40s} {len(words):4d}w {tag}"
                  f" {[(m['word'], round(m['a'],1), m['exposed']) for m in misses][:6]}",
                  flush=True)
        except Exception as e:
            print(f"[{i}/{len(files)}] FAILED {stem}: {type(e).__name__}: {e}", flush=True)
        with open(os.path.join(ROOT, "_audit_asr.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        el = time.time() - t0
        print(f"    elapsed {el/60:.0f} min, eta {el/i*(len(files)-i)/60:.0f} min", flush=True)

    with open(os.path.join(ROOT, "_audit_asr.txt"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"\n=== {r['file']}  ({r['words']} words, {r['cuts']} cuts)\n")
            if not r["misses"]:
                f.write("   no residual swears\n")
            for m in r["misses"]:
                f.write(f"   {m['hit']:6s} {m['word']:14s} {m['a']:7.2f}-{m['b']:6.2f} "
                        f"p={m['p']:.2f} exposed={m['exposed']:.2f}\n     {m['ctx']}\n")


if __name__ == "__main__":
    main()
