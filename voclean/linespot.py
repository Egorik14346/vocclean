"""Locate a lyric line in the audio, and prove it is really there.

Text alignment alone can slide by a whole chorus when the edit does not play
every line from the lyric sheet. Here every claimed line is scored against the
acoustic model, and the cut is only trusted where the sound confirms it.
"""
import numpy as np
import torch
import torchaudio

from . import fa

BLANK = 0


def ids_for(words, vocab, blank=BLANK):
    """token ids for a word list, words separated by '|'"""
    sep = vocab.get("|")
    ids, spans = [], []
    for w in words:
        c = fa._char_ids(w, vocab, blank)
        if not c:
            spans.append(None)
            continue
        if ids and sep is not None:
            ids.append(sep)
        s = len(ids)
        ids.extend(c)
        spans.append((s, len(ids)))
    return ids, spans


def _forward(logp, ids):
    """CTC forward score of `ids` over the whole window (log prob)"""
    if hasattr(logp, "numpy"):
        logp = logp.numpy()
    T = logp.shape[0]
    S = 2 * len(ids) + 1
    ext = np.full(S, BLANK, dtype=np.int64)
    ext[1::2] = ids
    skip = np.array([s for s in range(2, S)
                     if ext[s] != BLANK and ext[s] != ext[s - 2]])
    a = np.full(S, -1e30)
    a[0] = logp[0, BLANK]
    if S > 1:
        a[1] = logp[0, ext[1]]
    for t in range(1, T):
        m = a.copy()
        m[1:] = np.logaddexp(m[1:], a[:-1])
        if len(skip):
            m[skip] = np.logaddexp(m[skip], a[skip - 2])
        a = m + logp[t, ext]
    return float(np.logaddexp(a[-1], a[-2]) if S > 1 else a[-1])


def score(logp, ids, t0, t1, fps=50.0):
    a = max(0, int(t0 * fps))
    b = min(logp.shape[0], int(t1 * fps))
    if b - a < len(ids) + 2:
        return -1e30
    return _forward(logp[a:b], ids)


def scan(logp, ids, t0, t1, win_s, hop_s=0.1, fps=50.0):
    """best placement of the sequence inside [t0, t1] -> (score, centre time)"""
    W = max(len(ids) + 2, int(win_s * fps))
    hop = max(1, int(hop_s * fps))
    T = logp.shape[0]
    a = max(0, int(t0 * fps))
    b = min(T, int(t1 * fps))
    best = (-1e30, None)
    for s in range(a, max(a + 1, b - W + 1), hop):
        seg = logp[s:s + W]
        if seg.shape[0] < W:
            break
        v = _forward(seg, ids)
        if v > best[0]:
            best = (v, (s + W / 2) / fps)
    return best


def path_spans(logp, words, vocab, t0, t1, fps=50.0):
    """force-align these words inside [t0, t1]; returns absolute (start,end)"""
    a = max(0, int(t0 * fps))
    b = min(logp.shape[0], int(t1 * fps))
    if b - a < 10:
        return [None] * len(words)
    ids, spans = ids_for(words, vocab)
    if not ids or len(ids) >= (b - a):
        return [None] * len(words)
    seg = logp[a:b].unsqueeze(0)
    tar = torch.tensor([ids], dtype=torch.int32)
    al, _ = torchaudio.functional.forced_align(seg, tar, blank=BLANK)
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
        f = frame_of[s:e]
        f = f[f >= 0]
        if len(f) == 0:
            out.append(None)
            continue
        out.append(((a + int(f.min())) / fps, (a + int(f.max()) + 1) / fps))
    return out
