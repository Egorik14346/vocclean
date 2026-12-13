"""Forced alignment: nail the known lyrics onto the audio, get word timings.

Unlike ASR this never invents text: it searches for the most likely monotonic
path of the lyric characters through the acoustic frames (CTC forced align).
So a swear word gets a real time even when whisper hears "бездатом".
"""
import os

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly
from transformers import AutoModelForCTC, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor

MODEL_NAME = "jonatasgrosman/wav2vec2-large-xlsr-53-russian"
_CACHE = {}
LAT2CYR = str.maketrans({
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "й", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "и", "z": "з",
})


def load(device="cpu"):
    key = ("model", device)
    if key not in _CACHE:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
        tok = Wav2Vec2CTCTokenizer.from_pretrained(MODEL_NAME)
        m = AutoModelForCTC.from_pretrained(MODEL_NAME).eval().to(device)
        _CACHE[key] = (fe, tok, m, tok.get_vocab())
    return _CACHE[key]


def load16k(path, start=None, end=None):
    x, sr = sf.read(path, always_2d=True, dtype="float32")
    x = x.mean(axis=1)
    if start is not None or end is not None:
        a = int((start or 0) * sr)
        b = int(end * sr) if end else len(x)
        x = x[a:b]
    if sr != 16000:
        from math import gcd
        g = gcd(int(sr), 16000)
        x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(x)


def _char_ids(word, vocab, blank):
    out = []
    for ch in word.lower():
        if ch == "ё" and "ё" not in vocab:
            ch = "е"
        cid = vocab.get(ch)
        if cid is None and ch.isascii():
            cid = vocab.get(ch.translate(LAT2CYR)[:1])
        if cid is not None and cid != blank:
            out.append(cid)
    return out


def _emissions(audio, fe, model, device, chunk_s=60.0, overlap_s=2.0):
    """log probs for the whole file, plus a frame -> time mapper"""
    sr = 16000
    n = len(audio)
    step = int(chunk_s * sr)
    ov = int(overlap_s * sr)
    pieces, meta = [], []
    frames_done = 0
    for start in range(0, n, step):
        a = max(0, start - ov)
        b = min(n, start + step + ov)
        inp = fe(audio[a:b], sampling_rate=sr, return_tensors="pt").input_values.to(device)
        with torch.no_grad():
            logits = model(inp).logits[0]
        logp = logits.log_softmax(-1).cpu()
        fps = logp.shape[0] / ((b - a) / sr)
        keep_a = max(0, start - a) / sr
        keep_b = (min(b, start + step) - a) / sr
        fa = int(round(keep_a * fps))
        fb = int(round(keep_b * fps))
        piece = logp[fa:fb]
        if piece.shape[0] == 0:
            continue
        meta.append({"t0": a / sr + fa / fps, "off": frames_done,
                     "n": piece.shape[0], "fps": fps})
        pieces.append(piece)
        frames_done += piece.shape[0]
    return torch.cat(pieces, dim=0), meta


def _frames_to_time(frames, meta):
    out = np.zeros(len(frames), dtype=np.float64)
    for m in meta:
        sel = (frames >= m["off"]) & (frames < m["off"] + m["n"])
        if sel.any():
            out[sel] = m["t0"] + (frames[sel] - m["off"]) / m["fps"]
    return out


def align(audio, words, device="cpu", chunk_s=None):
    """words (str list) -> [(start,end) or None] in seconds"""
    times, _, _, _, _ = align_ctx(audio, words, device, chunk_s)
    return times


def align_ctx(audio, words, device="cpu", chunk_s=None):
    """like align(), but also returns the emissions for further checks"""
    if chunk_s is None:
        chunk_s = float(os.environ.get("FA_CHUNK", "20" if device == "cuda" else "60"))
    fe, tok, model, vocab = load(device)
    blank = model.config.pad_token_id
    sep = vocab.get("|")

    ids, spans = [], []
    for w in words:
        cids = _char_ids(w, vocab, blank)
        if not cids:
            spans.append(None)
            continue
        if ids and sep is not None:
            ids.append(sep)
        s = len(ids)
        ids.extend(cids)
        spans.append((s, len(ids)))
    if not ids:
        return [None] * len(words), None, None, vocab, blank

    logp, meta = _emissions(audio, fe, model, device, chunk_s)
    fps = logp.shape[0] / (len(audio) / 16000)
    T = logp.shape[0]
    targets = torch.tensor([ids], dtype=torch.int32)
    if targets.shape[1] >= T:
        return [None] * len(words), logp, fps, vocab, blank

    al, _ = torchaudio.functional.forced_align(
        logp.unsqueeze(0), targets, blank=blank)
    # al is frame -> label id (blank for pauses); walk it in order and note
    # the frame where each target character is actually pronounced
    path = al[0].numpy()
    frame_of = np.full(len(ids), -1, dtype=np.int64)
    ptr = 0
    for k, tid in enumerate(ids):
        while ptr < len(path) and path[ptr] != tid:
            ptr += 1
        if ptr >= len(path):
            break
        frame_of[k] = ptr
        ptr += 1

    out = []
    for sp in spans:
        if sp is None:
            out.append(None)
            continue
        s, e = sp
        seg = frame_of[s:e]
        seg = seg[seg >= 0]
        if len(seg) == 0:
            out.append(None)
            continue
        f0, f1 = int(seg.min()), int(seg.max()) + 1
        t0, t1 = _frames_to_time(np.array([f0, f1]), meta)
        out.append((float(t0), float(t1)))
    return out, logp, fps, vocab, blank


def fill_gaps(times, max_gap=2.0):
    """give unaligned words a time from their neighbours, never crash"""
    res = list(times)
    for i, t in enumerate(res):
        if t is not None:
            continue
        left = next((res[j] for j in range(i - 1, -1, -1) if res[j]), None)
        right = next((res[j] for j in range(i + 1, len(res)) if res[j]), None)
        if left and right and right[0] - left[1] <= max_gap:
            res[i] = (left[1], min(right[0], left[1] + 0.3))
        elif left:
            res[i] = (left[1], left[1] + 0.3)
        elif right:
            res[i] = (max(0.0, right[0] - 0.3), right[0])
    return res


def unload():
    """drop the model so demucs gets the whole GPU"""
    _CACHE.clear()
    try:
        import gc

        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


if __name__ == "__main__":
    import sys
    import time

    from . import lyrics as LY
    from .align import lyr_tokens

    wav = sys.argv[1] if len(sys.argv) > 1 else r"stems_full\htdemucs\andy\vocals.wav"
    artist = sys.argv[2] if len(sys.argv) > 2 else "Kai Angel"
    title = sys.argv[3] if len(sys.argv) > 3 else "andy warhol"
    dev = os.environ.get("FA_DEVICE", "cpu")
    text = LY.get(artist, title)
    toks = [t[0] for t in lyr_tokens(text)]
    audio = load16k(wav)
    t0 = time.time()
    times = align(audio, toks, device=dev)
    dt = time.time() - t0
    print(f"aligned {len(toks)} words in {dt:.0f}s "
          f"({len(audio)/16000/dt:.2f}x realtime, device={dev})")
    bad = sum(1 for t in times if t is None)
    print(f"unaligned: {bad}")
    for (raw, _), t in zip(lyr_tokens(text), times):
        if t and any(k in raw.lower() for k in ("пизд", "хуй", "хуя", "хуе", "хуё",
                                                "еб", "ёб", "бля", "сук")):
            print(f"  {t[0]:7.2f}-{t[1]:7.2f}  {raw}")
