"""Listen to the VOCAL STEM of one spot: demucs once per track, then ASR.

Ambiguous spots (a word stretched over two seconds, an "у-у-у" ad-lib) are
resolved on the separated vocal, where the consonant is audible.

  python -m voclean vocstem "Трек" 31.5 35.0
"""
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

from . import asr as ASR
from . import clean_track as CT
from . import paths

ROOT = paths.MUSIC
WORK = paths.WORK
TMP = os.path.join(WORK, "tmp", "vocstem")


def main():
    stem = sys.argv[1]
    a = float(sys.argv[2])
    b = float(sys.argv[3])
    src = next((os.path.join(ROOT, f) for f in os.listdir(ROOT)
                if f.startswith(stem) and f.lower().endswith((".mp3", ".wav", ".flac"))
                and "(clean)" not in f), None)
    if not src:
        raise SystemExit(f"no original for {stem}")
    os.makedirs(TMP, exist_ok=True)

    wav = os.path.join(TMP, "mix.wav")
    CT.decode(src, wav)
    voc, inst = CT.separate(wav, TMP)
    print("stem:", voc)

    x, sr = sf.read(voc, dtype="float32", always_2d=True)
    mono = x.mean(axis=1)
    seg = mono[int(a * sr):int(b * sr)]
    dst = os.path.join(TMP, "seg.wav")
    sf.write(dst, seg, sr, subtype="PCM_16")

    # 16 kHz mono copy for the ASR
    low = os.path.join(TMP, "seg16.wav")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", dst,
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", low], check=True)
    y, _ = sf.read(low, dtype="int16")
    y = y.astype(np.float32) / 32768.0
    print("level %.1f dB" % (20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)))
    for model in ("base", "small"):
        words = ASR.transcribe(y, model=model, device="cpu",
                               compute_type="int8", beam=1, vad=False)
        print("  %-5s" % model, " ".join("%s@%.2f-%.2f(%.2f)"
                                         % (w["w"], a + w["s"], a + w["e"], w["p"])
                                         for w in words) or "-")


if __name__ == "__main__":
    main()
