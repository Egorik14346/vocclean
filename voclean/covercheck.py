"""Listen to the ORIGINAL mix at every spot that coverage_audit flagged, with
two models and no profanity prompt.

coverage_audit compares the old audit hits with the cuts that exist NOW, so it
flags audio that is no longer covered. Most of those hits are prompt echoes of
the audit pass; this tool separates the real words from the echoes by simply
listening to the original, where no prompt can push the decoder.

  python -m voclean covercheck                # p>=0.55, exposed>=0.20
  python -m voclean covercheck --p 0.5 --exp 0.15
  python -m voclean covercheck "BRITNEY"      # only matching files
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
TMP = os.path.join(WORK, "tmp", "covercheck")
PAD = 1.2
GAP = 2.0


def clip(src, a, b):
    a = max(0.0, a)
    dst = os.path.join(TMP, "c.wav")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", src,
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst],
                   check=True)
    x, _ = sf.read(dst, dtype="int16")
    return x.astype(np.float32) / 32768.0


def is_hit(w):
    return bool(PF.classify(w) or PF.fuzzy(w) or "сиськ" in PF.normalise(w))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    p_min, exp_min = 0.55, 0.20
    if "--p" in sys.argv:
        p_min = float(sys.argv[sys.argv.index("--p") + 1])
        args = [a for a in args if a != str(p_min)]
    if "--exp" in sys.argv:
        exp_min = float(sys.argv[sys.argv.index("--exp") + 1])
        args = [a for a in args if a != str(exp_min)]
    only = [a.lower() for a in args]
    os.makedirs(TMP, exist_ok=True)

    rows = [r for r in json.load(open(os.path.join(WORK, "_coverage.json"),
                                      encoding="utf-8"))
            if r["p"] >= p_min and r["exposed"] >= exp_min
            and (not only or any(o in r["file"].lower() for o in only))]
    rows.sort(key=lambda r: (r["file"], r["a"]))

    # group into time clusters per file
    groups = []
    for r in rows:
        if groups and groups[-1][0] == r["file"] and r["a"] - groups[-1][2] < GAP:
            groups[-1][1].append(r)
            groups[-1][2] = max(groups[-1][2], r["b"])
        else:
            groups.append([r["file"], [r], r["b"]])

    src_map = {}
    for fn in sorted(os.listdir(ROOT)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".mp3", ".wav", ".flac", ".m4a"):
            src_map[stem] = fn

    verdicts = []
    print(f"{len(rows)} hit(s) in {len(groups)} cluster(s), p>={p_min} exp>={exp_min}\n")
    for f, hits, last in groups:
        stem = f[:-4]
        src = src_map.get(stem)
        if not src:
            print(f"!!! no original for {stem}")
            continue
        a = max(0.0, hits[0]["a"] - PAD)
        b = last + PAD
        x = clip(os.path.join(ROOT, src), a, b)
        print(f"{stem:38s} {a:7.2f}-{b:7.2f}  flag: "
              + ", ".join("%s@%.1f" % (h["word"].strip(".,!?"), h["a"]) for h in hits))
        real = {}
        for model in ("base", "small"):
            words = ASR.transcribe(x, model=model, device="cpu",
                                   compute_type="int8", beam=1, vad=False)
            heard = [(w["w"], round(a + w["s"], 2), round(a + w["e"], 2), round(w["p"], 2))
                     for w in words]
            found = [h for h in heard if is_hit(h[0]) and h[3] >= 0.35]
            real[model] = found
            txt = " | ".join("%s@%.2f p=%.2f" % (w, t, p) for w, t, _e, p in heard)
            print(f"    {model:5s}: {txt[:190] or '-'}")
            if found:
                print(f"           HIT {found}")
        verdict = "REAL" if (real["base"] or real["small"]) else "ghost"
        print(f"    -> {verdict}\n")
        verdicts.append({"file": f, "a": round(a, 2), "b": round(b, 2),
                         "flag": [(h["word"], h["a"], h["p"], h["exposed"]) for h in hits],
                         "verdict": verdict,
                         "base": real["base"], "small": real["small"]})
    out = os.path.join(WORK, "_covercheck.json")
    json.dump(verdicts, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = sum(1 for v in verdicts if v["verdict"] == "REAL")
    print(f"{len(verdicts)} clusters, {n} REAL -> {out}")


if __name__ == "__main__":
    main()
