"""
A/B/C/D demo: keep the beat, blur the vocal inside a given window.

Variants:
  A  mumble      - kill everything above ~450 Hz, keep the vowel body ("mmm")
  B  pad-freeze  - loop the loudest 100 ms grain of the word, slight drift
  C  smear       - STFT magnitude smeared in time + random phase (whisper cloud)
  D  wash        - 100% wet reverb, dry vocal removed, tail rings out

Everything is time-preserving: same length, same sample rate, beat untouched.
"""

import argparse
import json
import os

import numpy as np
import soundfile as sf
from scipy import signal

SR = 44100


# ---------------------------------------------------------------- io helpers
def load(path):
    x, sr = sf.read(path, always_2d=True, dtype="float64")
    if sr != SR:
        raise SystemExit(f"sample rate {sr} != {SR}: {path}")
    return x  # (n, ch)


def save(path, x, bits=24):
    x = np.clip(x, -1.0, 1.0)
    sf.write(path, x, SR, subtype=f"PCM_{bits}")


def db(x):
    return 20.0 * np.log10(max(float(x), 1e-12))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-20))


# --------------------------------------------------------------- dsp pieces
def sos_lp(fc, order=8):
    return signal.butter(order, fc, btype="low", fs=SR, output="sos")


def sos_hp(fc, order=4):
    return signal.butter(order, fc, btype="high", fs=SR, output="sos")


def bandpass(x, lo=None, hi=None, order=4):
    y = x
    if hi is not None:
        y = signal.sosfilt(sos_lp(hi, order * 2), y, axis=0)
    if lo is not None:
        y = signal.sosfilt(sos_hp(lo, order), y, axis=0)
    return y


def fade_edges(x, n):
    """raised-cosine fade in/out, n samples, in place on a copy"""
    y = x.copy()
    n = int(n)
    if n <= 0:
        return y
    w = np.hanning(2 * n)[:n]
    w = np.sqrt(w)  # equal-power-ish
    y[:n] *= w[:, None]
    y[-n:] *= w[::-1, None]
    return y


def xfade_join(orig, proc, a, b, xf):
    """replace orig[a:b] with proc[a:b], crossfading over xf samples"""
    out = orig.copy()
    seg = proc[a:b].copy()
    L = min(xf, (b - a) // 2)
    if L > 0:
        w = np.linspace(0.0, 1.0, L)[:, None]
        seg[:L] = orig[a:a + L] * (1 - w) + seg[:L] * w
        seg[-L:] = seg[-L:] * (1 - w[::-1]) + orig[b - L:b] * w[::-1]
    out[a:b] = seg
    return out


# ------------------------------------------------------------- segmentation
def segments(x, thresh_db=-28.0, min_gap=0.035, min_len=0.045):
    """crude syllable segmentation from the vocal RMS envelope"""
    hop = int(0.010 * SR)
    mono = np.abs(x).mean(axis=1)
    env = np.array([rms(mono[i:i + hop]) for i in range(0, len(mono) - hop, hop)])
    env_db = 20 * np.log10(env + 1e-12)
    peak = env_db.max()
    mask = env_db > (peak + thresh_db)
    segs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            segs.append([start * hop / SR, i * hop / SR])
            start = None
    if start is not None:
        segs.append([start * hop / SR, len(mask) * hop / SR])
    # merge tiny gaps, drop tiny blips
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < min_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [s for s in merged if s[1] - s[0] >= min_len]


# ------------------------------------------------------------------ effects
def fx_mumble(v, a, b, pre, post):
    """A: 300 Hz wall + saturation, no dry signal left"""
    seg = v[a - pre:b + post].copy()
    y = bandpass(seg, lo=105.0, hi=300.0, order=8)
    y = np.tanh(y * 3.0) / np.tanh(3.0)
    # a hint of the 300-800 Hz band so it still reads as a voice, not a hum
    y = y + 0.12 * bandpass(seg, lo=300.0, hi=800.0, order=6)
    return y[pre:pre + (b - a)]


def fx_freeze(v, a, b, grain=0.10):
    """B: loop the loudest grain across the window with random pitch drift"""
    seg = v[a:b]
    n = len(seg)
    hop = max(1, int(0.005 * SR))
    e = np.array([rms(seg[i:i + hop]) for i in range(0, max(1, n - hop), hop)])
    best = int(np.argmax(e)) * hop
    g = int(grain * SR)
    best = int(np.clip(best, 0, max(0, n - g)))
    src = seg[best:best + g]
    # take the grain, cosine window rise/fall
    w = np.ones(g)
    f = int(0.020 * SR)
    w[:f] = np.linspace(0, 1, f) ** 0.5
    w[-f:] = np.linspace(1, 0, f) ** 0.5
    grain_sig = src * w[:, None]

    out = np.zeros_like(seg)
    norm = np.zeros(n)
    step = g // 2  # 50% overlap
    i = 0
    rng = np.random.default_rng(7)
    while i < n:
        k = int(round(step * (1.0 + rng.uniform(-0.04, 0.04))))  # tiny drift
        k = max(1, k)
        # cheap pitch drift inside the grain via linear resample
        idx = np.arange(g) * (1.0 + rng.uniform(-0.02, 0.02))
        idx = np.clip(idx, 0, g - 1)
        gi = np.stack([np.interp(idx, np.arange(g), grain_sig[:, c])
                       for c in range(grain_sig.shape[1])], axis=1)
        m = min(g, n - i)
        out[i:i + m] += gi[:m]
        norm[i:i + m] += w[:m]
        i += k
    out /= np.maximum(norm, 1e-6)[:, None]
    # soften the synth edge
    out = bandpass(out, lo=90.0, hi=6000.0, order=2)
    # follow the original envelope so it still "speaks" in rhythm
    env_o = np.sqrt(np.abs(signal.sosfilt(sos_lp(12.0, 2), seg ** 2, axis=0)) + 1e-12)
    env_p = np.sqrt(np.abs(signal.sosfilt(sos_lp(12.0, 2), out ** 2, axis=0)) + 1e-12)
    gain = np.clip(env_o / np.maximum(env_p, 1e-6), 0.35, 3.0)
    return out * gain


def fx_smear(v, a, b, n_fft=2048, hop=512, smooth_ms=110):
    """C: STFT, smooth magnitude over time, random phase"""
    seg = v[a:b].copy()
    ch = seg.shape[1]
    n = len(seg)
    pad = n_fft
    x = np.pad(seg, ((pad, pad), (0, 0)))
    win = np.hanning(n_fft)
    rng = np.random.default_rng(11)
    frames = 1 + (len(x) - n_fft) // hop
    bins = n_fft // 2 + 1

    S = np.zeros((frames, bins, ch), dtype=np.complex128)
    for i in range(frames):
        s = i * hop
        S[i] = np.fft.rfft(x[s:s + n_fft] * win[:, None], axis=0)

    mags = np.abs(S)
    k = max(1, int(smooth_ms / 1000 * SR / hop))
    ker = np.ones(k) / k
    sm = np.stack([
        np.apply_along_axis(lambda m: np.convolve(m, ker, mode="same"), 0, mags[:, :, c])
        for c in range(ch)
    ], axis=2)

    ph = 0.15 * np.angle(S) + 0.85 * rng.uniform(0, 2 * np.pi, (frames, bins, ch))

    out = np.zeros_like(x)
    norm = np.zeros(len(x))
    for i in range(frames):
        s = i * hop
        fr = np.fft.irfft(sm[i] * np.exp(1j * ph[i]), n=n_fft, axis=0)
        out[s:s + n_fft] += fr * win[:, None]
        norm[s:s + n_fft] += win ** 2
    out /= np.maximum(norm, 1e-9)[:, None]
    out = out[pad:pad + n]
    out = out / (np.abs(out).max() + 1e-9) * (np.abs(seg).max() * 0.9 + 1e-9)
    return bandpass(out, lo=120.0, hi=7000.0, order=2)


def make_ir(tau=0.45, length=2.5, lp=6500.0):
    n = int(length * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(3)
    x = rng.standard_normal((n, 2)) * np.exp(-t / tau)[:, None]
    x = bandpass(x, lo=180.0, hi=lp, order=3)
    # slight pre-delay
    d = int(0.012 * SR)
    x = np.vstack([np.zeros((d, 2)), x])
    x /= np.sqrt((x ** 2).sum() / 2) + 1e-9
    return x


def fx_wash(v, a, b):
    """D: 100% wet reverb, returns (dry_replacement, tail_after_window)"""
    ir = make_ir()
    seg = v[a:b]
    wet = np.stack([signal.fftconvolve(seg[:, c], ir[:, c], mode="full")
                    for c in range(seg.shape[1])], axis=1)
    wet = wet[: len(seg) + int(1.8 * SR)]  # dry replacement + tail
    wet /= (np.abs(wet).max() + 1e-9)
    wet *= np.abs(seg).max() + 1e-9
    dry = wet[: len(seg)]
    tail = wet[len(seg):]
    return dry, tail


# ------------------------------------------------------------------- render
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, help="original decoded wav")
    ap.add_argument("--vocals", required=True)
    ap.add_argument("--inst", required=True)
    ap.add_argument("--center", type=float, default=38.0)
    ap.add_argument("--offset", type=float, default=0.0,
                    help="global time of sample 0 in the given files")
    ap.add_argument("--pre", type=float, default=3.0)
    ap.add_argument("--post", type=float, default=5.0)
    ap.add_argument("--w0", type=float, default=None)
    ap.add_argument("--w1", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    mix = load(args.track)
    voc = load(args.vocals)
    ins = load(args.inst)
    n = min(len(mix), len(voc), len(ins))
    mix, voc, ins = mix[:n], voc[:n], ins[:n]

    t0 = max(0.0, (args.center - args.offset) - args.pre)
    t1 = min(n / SR, (args.center - args.offset) + args.post)
    A, B = int(t0 * SR), int(t1 * SR)
    mix_e, voc_e, ins_e = mix[A:B], voc[A:B], ins[A:B]

    # locate the word
    if args.w0 is None or args.w1 is None:
        segs = segments(voc_e)
        print(json.dumps([[round(t0 + s, 3), round(t0 + e, 3)] for s, e in segs]))
        # choose the segment group closest to center
        cc = args.center - args.offset
        cand = [s for s in segs if abs(t0 + (s[0] + s[1]) / 2 - cc) < 0.6]
        if not cand:
            raise SystemExit("no segment near --center, pass --w0/--w1")
        w0, w1 = t0 + cand[0][0], t0 + cand[-1][1]
    else:
        w0, w1 = args.w0 - args.offset, args.w1 - args.offset
    a = max(0, int((w0 - t0 - 0.040) * SR))
    b = min(len(voc_e), int((w1 - t0 + 0.040) * SR))
    print(f"window {t0 + a / SR:.3f} .. {t0 + b / SR:.3f}")

    base = mix_e          # original decode: bit-exact outside the window
    remix = ins_e + voc_e # demucs re-mix, only for the level check
    save(os.path.join(args.out, "00_original_excerpt.wav"), mix_e)
    save(os.path.join(args.out, "01_demucs_remix.wav"), remix)
    print(f"level check: mix {db(rms(mix_e)):6.2f} dB, inst+vocal {db(rms(remix)):6.2f} dB")

    # quiet reference: what exactly is being removed
    ref = base.copy()
    ref[a:b] = ins_e[a:b]
    ref = xfade_join(base, ref, a, b, int(0.008 * SR))
    save(os.path.join(args.out, "02_REF_mute.wav"), ref)

    xf = int(0.010 * SR)

    def build(proc, extra_tail=0.0):
        p = proc
        g = float(np.clip(db(rms(voc_e[a:b])) - db(rms(p)), -8, 8))
        p = p * (10 ** (g / 20))
        cap = np.abs(base[a:b]).max() * 1.02
        cur = np.abs(ins_e[a:b] + p).max()
        if cur > cap:
            p = p * (cap / cur)
        tmp = base.copy()
        tmp[a:b] = ins_e[a:b] + p
        out = xfade_join(base, tmp, a, b, xf)
        if extra_tail > 0:
            e = min(len(out), b + int(extra_tail * SR))
            out[b:e] += extra_tail_sig[: e - b]
        return out

    extra_tail_sig = None

    save(os.path.join(args.out, "A_mumble.wav"),
         build(fx_mumble(voc_e, a, b, pre=int(0.08 * SR), post=int(0.10 * SR))))
    save(os.path.join(args.out, "B_pad-freeze.wav"), build(fx_freeze(voc_e, a, b)))
    save(os.path.join(args.out, "C_smear.wav"), build(fx_smear(voc_e, a, b)))

    dry, tail = fx_wash(voc_e, a, b)
    extra_tail_sig = tail * 0.55
    save(os.path.join(args.out, "D_wash.wav"), build(dry, extra_tail=len(tail) / SR))

    # peaks
    for f in sorted(os.listdir(args.out)):
        x = load(os.path.join(args.out, f))
        print(f"{f:22s} peak {db(np.abs(x).max()):6.2f} dBFS  rms {db(rms(x)):6.2f} dB  dur {len(x)/SR:.3f}s")


if __name__ == "__main__":
    main()
