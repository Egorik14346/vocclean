"""Decide whether a leftover from the `small` recheck is real: listen to the
ORIGINAL mix around the same time, with two models, without any prompt.

Times map 1:1 because cutting substitutes the instrumental instead of deleting
audio, so the clean file and the original stay sample-aligned.

  python -m voclean truth                 # every leftover in _recheck_small.json
  python -m voclean truth "Санта Клаус"   # one track

Verdict per spot:
  REAL  - the original also contains a swear here: the clean file must be fixed
  ghost - the original is innocent: whisper only echoed its prompt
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
TMP = os.path.join(WORK, "tmp", "truth")
PAD_A, PAD_B = 1.0, 1.0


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


def clusters(hits, gap=2.5):
    out = []
    for h in sorted(hits, key=lambda h: h["a"]):
        if out and h["a"] - out[-1][-1]["b"] < gap:
            out[-1].append(h)
        else:
            out.append([h])
    return out


def main():
    only = [a.lower() for a in sys.argv[1:] if not a.startswith("-")]
    src_name = "_recheck_small.json"
    if "--src" in sys.argv:
        src_name = sys.argv[sys.argv.index("--src") + 1]
        only = [o for o in only if o != src_name.lower()]
    tag = src_name.replace("_recheck", "").replace(".json", "") or "_main"
    os.makedirs(TMP, exist_ok=True)
    rows = json.load(open(os.path.join(ROOT, src_name), encoding="utf-8"))
    src_map = {}
    for fn in sorted(os.listdir(ROOT)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".mp3", ".wav", ".flac", ".m4a"):
            src_map[stem] = fn
    out = []
    for r in rows:
        if not r["left"]:
            continue
        name = r["file"].replace(" (clean).flac", "")
        if only and not any(o in name.lower() for o in only):
            continue
        src = src_map.get(name)
        if not src:
            print(f"!!! no original for {name}")
            continue
        print(f"\n=== {name}")
        for cl in clusters(r["left"]):
            a = max(0.0, cl[0]["a"] - PAD_A)
            b = cl[-1]["b"] + PAD_B
            x = clip(os.path.join(ROOT, src), a, b)
            verdict = "ghost"
            detail = {}
            for model in ("base", "small"):
                words = ASR.transcribe(x, model=model, device="cpu",
                                       compute_type="int8", beam=1, vad=False)
                heard = [(w["w"], round(a + w["s"], 2), round(a + w["e"], 2),
                          round(w["p"], 2)) for w in words]
                hits = [h for h in heard if is_hit(h[0]) and h[3] >= 0.3]
                detail[model] = {"heard": heard, "hits": hits}
                if hits:
                    verdict = "REAL"
            print(f"  {a:7.2f}-{b:6.2f}  recheck {len(cl)}x "
                  f"[{cl[0]['word'].strip('.,!?')}] exp={cl[0]['exposed']:.2f}  -> {verdict}")
            for model in ("base", "small"):
                print(f"    {model:5s}: {' | '.join('%s@%.2f p=%.2f' % (w, t, p) for w, t, _e, p in detail[model]['heard'])[:200] or '-'}")
            out.append({"file": name, "a": round(a, 2), "b": round(b, 2),
                        "verdict": verdict,
                        "recheck": [(h["word"], h["a"], h["p"], h["exposed"]) for h in cl],
                        "base": detail["base"], "small": detail["small"]})
    dst = os.path.join(WORK, "_truth" + tag + ".json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    real = [r for r in out if r["verdict"] == "REAL"]
    print(f"\n{len(out)} spots, {len(real)} real -> {dst}")


if __name__ == "__main__":
    main()
