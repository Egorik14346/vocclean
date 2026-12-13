"""Neutral check of one spot: listen to the ORIGINAL mix and to the clean file
around a given time, with two models, WITHOUT any profanity prompt.

  python -m voclean neutral "Tour de France" 120.4 128.1
  python -m voclean neutral "DON'T PLAY" 75.7 --pad 2

Why the original: a word heard in the clean file can be an echo of the prompt,
but if the same word is heard in the original at that time, it is really sung.
"""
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
TMP = os.path.join(WORK, "tmp", "neutral")


def clip(src, a, b, tag):
    a = max(0.0, a)
    dst = os.path.join(TMP, tag + ".wav")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", src,
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst],
                   check=True)
    x, _ = sf.read(dst, dtype="int16")
    return x.astype(np.float32) / 32768.0


def listen(x, a, model):
    words = ASR.transcribe(x, model=model, device="cpu", compute_type="int8",
                           beam=1, vad=False)
    hits = [(w["w"], round(a + w["s"], 2), round(a + w["e"], 2), round(w["p"], 2))
            for w in words
            if PF.classify(w["w"]) or PF.fuzzy(w["w"])
            or "сиськ" in PF.normalise(w["w"])]
    txt = " | ".join("%s@%.2f" % (w["w"], a + w["s"]) for w in words)
    return hits, txt


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    name = sys.argv[1]
    times = [float(t) for t in sys.argv[2:] if not t.startswith("-")]
    pad = 2.0
    if "--pad" in sys.argv:
        pad = float(sys.argv[sys.argv.index("--pad") + 1])
        times = [t for t in times if t != pad]
    os.makedirs(TMP, exist_ok=True)
    clean = [f for f in os.listdir(ROOT)
             if f.endswith(" (clean).flac") and name.lower() in f.lower()]
    src = [f for f in os.listdir(ROOT)
           if f.endswith(".mp3") and name.lower() in f.lower()]
    if not clean or not src:
        print(f"not found: clean={clean} src={src}")
        return
    for t in times:
        a, b = t - pad, t + pad
        print(f"\n=== {clean[0]} @ {t:.2f}  ({a:.2f}-{b:.2f})")
        for label, path in (("original", os.path.join(ROOT, src[0])),
                            ("clean", os.path.join(ROOT, clean[0]))):
            x = clip(path, a, b, label)
            lvl = 20 * np.log10(np.sqrt(np.mean(x ** 2) + 1e-20) + 1e-12)
            print(f"  {label:8s} level {lvl:5.1f} dB")
            for model in ("base", "small"):
                hits, txt = listen(x, a, model)
                print(f"    {model:5s} hits={hits if hits else '-'}")
                print(f"          {txt[:220]}")


if __name__ == "__main__":
    main()
