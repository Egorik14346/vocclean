"""Neutral listen of the ORIGINAL at every leftover that is still outside the cuts.

covercheck does this for the audit hits; this does the same for the leftovers of a
`recheck.py` pass (files `_recheck*.json`). A leftover is "open" when part of it is
not covered by the cuts that exist NOW.

  python -m voclean opencheck _recheck.json _recheck_small.json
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
TMP = os.path.join(WORK, "tmp", "opencheck")
PAD = 1.0
GAP = 2.0


def clip(src, a, b):
    dst = os.path.join(TMP, "c.wav")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", src,
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst],
                   check=True)
    x, _ = sf.read(dst, dtype="int16")
    return x.astype(np.float32) / 32768.0


def is_hit(w):
    return bool(PF.classify(w) or PF.fuzzy(w) or "сиськ" in PF.normalise(w))


def covered(regs, f, t):
    """the word sits inside a cut that exists now, so it is already gone"""
    return any(x - 0.05 <= t <= y + 0.05 for x, y in regs.get(f, []))


def rescore(rows, regs):
    for r in rows:
        for m in ("base", "small"):
            cell = r.get(m) or {}
            if isinstance(cell, list):          # old schema: plain hit list
                cell = {"heard": [], "hits": cell}
            cell["hits"] = [h for h in cell.get("hits", [])
                            if not covered(regs, r["file"], h[1])]
            r[m] = cell
        r["verdict"] = "REAL" if (r["base"]["hits"] or r["small"]["hits"]) else "ghost"
    return rows


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not names:
        names = ["_recheck.json", "_recheck_small.json"]
    os.makedirs(TMP, exist_ok=True)

    regs = {}
    for r in json.load(open(os.path.join(ROOT, "_verify_structure.json"), encoding="utf-8")):
        regs[r["file"].replace(" (clean).flac", ".mp3")] = r.get("reg", [])

    def uncovered(f, a, b):
        cov = sum(max(0.0, min(b, y) - max(a, x)) for x, y in regs.get(f, []))
        return (b - a) - cov

    if "--rescore" in sys.argv:
        dst = os.path.join(WORK, "_opencheck.json")
        rows = rescore(json.load(open(dst, encoding="utf-8")), regs)
        json.dump(rows, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        real = [r for r in rows if r["verdict"] == "REAL"]
        print(f"{len(rows)} clusters rescored, {len(real)} REAL")
        for r in real:
            print("  REAL", r["file"], r["a"], r["b"], r["base"], r["small"])
        return

    src_map = {}
    for fn in sorted(os.listdir(ROOT)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".mp3", ".wav", ".flac", ".m4a"):
            src_map[stem] = fn

    rows = []
    for name in names:
        p = os.path.join(ROOT, name)
        if not os.path.exists(p):
            print("!!! missing", p)
            continue
        for r in json.load(open(p, encoding="utf-8")):
            f = r["file"].replace(" (clean).flac", ".mp3")
            for h in r.get("left", []):
                if uncovered(f, h["a"], h["b"]) > 0.12:
                    rows.append({"src": name, "file": f, "word": h["word"],
                                 "a": h["a"], "b": h["b"], "p": h["p"]})
    rows.sort(key=lambda r: (r["file"], r["a"]))

    groups = []
    for r in rows:
        if groups and groups[-1]["file"] == r["file"] and r["a"] - groups[-1]["end"] < GAP:
            groups[-1]["hits"].append(r)
            groups[-1]["end"] = max(groups[-1]["end"], r["b"])
        else:
            groups.append({"file": r["file"], "hits": [r], "end": r["b"]})

    print(f"{len(rows)} open leftover(s) in {len(groups)} cluster(s), from {names}\n")
    out_rows = []
    for g in groups:
        stem = g["file"][:-4]
        src = src_map.get(stem)
        if not src:
            print("!!! no original for", stem)
            continue
        a = max(0.0, g["hits"][0]["a"] - PAD)
        b = g["end"] + PAD
        x = clip(os.path.join(ROOT, src), a, b)
        print(f"{stem:38s} {a:7.2f}-{b:7.2f}  flag: "
              + ", ".join("%s@%.1f p=%.2f" % (h["word"].strip(".,!?"), h["a"], h["p"])
                          for h in g["hits"][:6]))
        real = {}
        heard_all = {}
        for model in ("base", "small"):
            words = ASR.transcribe(x, model=model, device="cpu",
                                   compute_type="int8", beam=1, vad=False)
            heard = [(w["w"], round(a + w["s"], 2), round(a + w["e"], 2), round(w["p"], 2))
                     for w in words]
            found = [h for h in heard if is_hit(h[0]) and h[3] >= 0.35]
            real[model] = found
            heard_all[model] = heard
            print(f"    {model:5s}: "
                  + (" | ".join("%s@%.2f p=%.2f" % (w, t, p) for w, t, _e, p in heard)[:190]
                     or "-"))
            if found:
                print(f"           HIT {found}")
        verdict = "REAL" if (real["base"] or real["small"]) else "ghost"
        print(f"    -> {verdict}\n")
        out_rows.append({"file": g["file"], "a": round(a, 2), "b": round(b, 2),
                         "flag": [(h["word"], h["a"], h["p"],
                                   round(uncovered(g["file"], h["a"], h["b"]), 2))
                                  for h in g["hits"]],
                         "verdict": verdict,
                         "base": {"heard": heard_all["base"], "hits": real["base"]},
                         "small": {"heard": heard_all["small"], "hits": real["small"]}})
    rescore(out_rows, regs)
    for r in out_rows:
        if r["verdict"] == "REAL":
            print("REAL after the cut filter:", r["file"], r["a"], r["b"],
                  r["base"]["hits"], r["small"]["hits"])
    dst = os.path.join(WORK, "_opencheck.json")
    json.dump(out_rows, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(out_rows)} clusters, "
          f"{sum(1 for r in out_rows if r['verdict'] == 'REAL')} REAL -> {dst}")


if __name__ == "__main__":
    main()
