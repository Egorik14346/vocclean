"""Final check: listen to the CLEAN files and list swear words that fall
outside the cuts (i.e. are still audible).

  python -m voclean recheck [--only SUBSTR] [--p 0.3]

A hit inside a cut region is ignored: that audio was replaced by the
instrumental, so it can only be a decoding artefact.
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
TMP = os.path.join(WORK, "tmp", "recheck")
STRUCT = os.path.join(ROOT, "_verify_structure.json")
PROMPT = ("Нахуй, похуй, охуеть, охуенно, пиздец, пиздато, блядь, бля, сука, суки, "
          "ебать, ебал, ебу, заебал, хуй, хуйня, жопа, мудак, долбоёб, уёбок, "
          "ебанутый, шлюха, дрочить, трахать, сиськи, шалава, давалки.")


def decode16(src, dst):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src,
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst], check=True)
    a, _ = sf.read(dst, dtype="int16")
    return a.astype(np.float32) / 32768.0


def covered(a, b, regs):
    tot = 0.0
    for x, y in regs:
        lo, hi = max(a, x), min(b, y)
        if hi > lo:
            tot += hi - lo
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--model", default="base")
    ap.add_argument("--tag", default="")      # "" -> _recheck.json, "_small" -> _recheck_small.json
    args = ap.parse_args()
    out_json = os.path.join(ROOT, f"_recheck{args.tag}.json")
    out_txt = os.path.join(ROOT, f"_recheck{args.tag}.txt")
    os.makedirs(TMP, exist_ok=True)
    regs = {r["file"]: r.get("reg", []) for r in json.load(open(STRUCT, encoding="utf-8"))}

    files = [f for f in sorted(os.listdir(ROOT)) if f.endswith(" (clean).flac")
             and (not args.only or any(o.lower() in f.lower() for o in args.only))]
    print(f"{len(files)} files", flush=True)
    t0 = time.time()
    rows, bad = [], 0
    for i, fn in enumerate(files, 1):
        try:
            x = decode16(os.path.join(ROOT, fn), os.path.join(TMP, "a.wav"))
            words = ASR.transcribe(x, model=args.model, device="cpu", compute_type="int8",
                                   beam=1, vad=False, initial_prompt=PROMPT)
            r = regs.get(fn, [])
            out = []
            for k, w in enumerate(words):
                hit = PF.classify(w["w"]) or PF.fuzzy(w["w"])
                if not hit or w.get("p", 0) < args.p:
                    continue
                cov = covered(w["s"], w["e"], r)
                exposed = (w["e"] - w["s"]) - cov
                ctx = " ".join(t["w"] for t in words[max(0, k - 4):k + 5])
                out.append({"word": w["w"], "a": float(w["s"]), "b": float(w["e"]),
                            "p": float(w["p"]), "exposed": round(float(exposed), 2),
                            "inside": bool(exposed < 0.06), "ctx": ctx})
            left = [o for o in out if not o["inside"]]
            if left:
                bad += 1
            rows.append({"file": fn, "words": len(words), "hits": out, "left": left})
            print(f"[{i}/{len(files)}] {fn[:46]:46s} {len(words):4d}w "
                  f"{'LEFT ' + str(len(left)) if left else 'clean'}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(files)}] FAILED {fn}: {type(e).__name__}: {e}", flush=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        el = time.time() - t0
        print(f"    elapsed {el/60:.0f} min, eta {el/i*(len(files)-i)/60:.0f} min", flush=True)
    print(f"tracks with leftovers: {bad}/{len(files)}", flush=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        for r in rows:
            if not r["left"]:
                continue
            f.write(f"\n=== {r['file']}\n")
            for o in r["left"]:
                f.write(f"   {o['word']:14s} {o['a']:7.2f}-{o['b']:6.2f} p={o['p']:.2f} "
                        f"exp={o['exposed']:.2f}\n     {o['ctx']}\n")


if __name__ == "__main__":
    main()
