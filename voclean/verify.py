"""Final checks: structure + one more listening pass over risky tracks."""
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
TMP = os.path.join(WORK, "tmp", "verify")


def source_of(stem):
    for fn in sorted(os.listdir(ROOT)):
        if os.path.splitext(fn)[0] == stem and os.path.splitext(fn)[1].lower() in (
                ".mp3", ".wav", ".flac", ".m4a", ".aiff", ".aif", ".opus", ".ogg"):
            return os.path.join(ROOT, fn)
    return None


def decode16(p, dst):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", p,
                    "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", dst], check=True)
    return sf.read(dst, always_2d=True, dtype="int16")[0]


def _load_struct():
    p = os.path.join(ROOT, "_verify_structure.json")
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return []


def structure(only=None):
    os.makedirs(TMP, exist_ok=True)
    prev = {r["file"]: r for r in _load_struct()}
    rows = []
    for fn in sorted(os.listdir(ROOT)):
        if not fn.endswith(" (clean).flac"):
            continue
        if only and not any(o.lower() in fn.lower() for o in only):
            if fn in prev:
                rows.append(prev[fn])
            continue
        stem = fn[: -len(" (clean).flac")]
        src = source_of(stem)
        a = decode16(os.path.join(ROOT, fn), os.path.join(TMP, "a.wav"))
        b = decode16(src, os.path.join(TMP, "b.wav")) if src else a
        diff = np.abs(a.astype(np.int32) - b.astype(np.int32)).max(axis=1)
        idx = np.where(diff > 0)[0]
        reg = []
        if len(idx):
            st = pv = idx[0]
            for i in idx[1:]:
                if i - pv > 44100 * 0.4:
                    reg.append((round(st / 44100, 2), round(pv / 44100, 2)))
                    st = i
                pv = i
            reg.append((round(st / 44100, 2), round(pv / 44100, 2)))
        rows.append({"file": fn, "samples": len(a), "src_samples": len(b),
                     "length_ok": len(a) == len(b), "peak": int(np.abs(a).max()),
                     "regions": len(reg), "reg": reg})
        print(f"{fn[:42]:42s} len {len(a)==len(b)} peak {np.abs(a).max():5d} "
              f"cuts {len(reg)}", flush=True)
    with open(os.path.join(ROOT, "_verify_structure.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return rows


def listen(names):
    os.makedirs(TMP, exist_ok=True)
    rows = []
    for name in names:
        stem = name
        if not stem.endswith(" (clean)"):
            stem = stem + " (clean)"
        p = os.path.join(ROOT, stem + ".flac")
        if not os.path.exists(p):
            print("MISSING", p)
            continue
        x, sr = sf.read(p, always_2d=True, dtype="float32")
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), 16000)
        y = resample_poly(x.mean(axis=1), 16000 // g, int(sr) // g).astype(np.float32)
        words = ASR.transcribe(y, model="base", device="cpu", compute_type="int8",
                               beam=1, vad=False)
        hits = [{"w": w["w"], "t": round(w["s"], 2), "hit": PF.classify(w["w"]) or PF.fuzzy(w["w"]),
                 "p": round(w.get("p", 0), 2)} for w in words
                if (PF.classify(w["w"]) or PF.fuzzy(w["w"])) and w.get("p", 0) >= 0.4]
        rows.append({"file": os.path.basename(p), "words": len(words), "hits": hits})
        print(f"{os.path.basename(p)}: {len(words)} words, {len(hits)} possible swears "
              f"-> {hits[:12]}", flush=True)
    with open(os.path.join(ROOT, "_verify_listen.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return rows


USAGE = """verify — structural check of the clean files

  python -m voclean --music DIR verify             structure: length, peak, cuts
  python -m voclean --music DIR verify listen [NAME ...]

Writes _verify_structure.json next to the tracks; `audit`, `recheck`,
`opencheck`, `restores` and `report` all read it.
"""


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "listen":
        listen(sys.argv[2:])
    else:
        structure([a for a in sys.argv[1:] if not a.startswith("-")])


if __name__ == "__main__":
    main()
