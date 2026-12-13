"""Align lyric text to ASR word timings, then locate profanity.

The point: whisper mishears or censors swear words ("пиздато" -> "бездатом"),
but the lyrics have them. We map lyric tokens onto ASR tokens by sequence
alignment, so a swear word still gets a time even if the ASR text is wrong.
"""
import argparse
import difflib
import json
import re

from . import profanity

WORD = re.compile(r"[А-Яа-яЁёA-Za-z0-9][\w'’-]*")


def norm(w):
    w = w.lower().replace("ё", "е")
    w = re.sub(r"[^\w'’-]", "", w)
    return w


def lyr_tokens(text):
    out = []
    for m in WORD.finditer(text):
        raw = m.group(0)
        n = norm(raw)
        if n:
            out.append((raw, n))
    return out


def align(lyr, asr):
    """return list of (start, end, score) per lyric token; None if unknown"""
    a = [t[1] for t in lyr]
    b = [norm(w["w"]) for w in asr]
    res = [None] * len(a)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = asr[j1 + k]
                res[i1 + k] = (w["s"], w["e"], 1.0)
        elif tag == "replace":
            n_l, n_a = i2 - i1, j2 - j1
            if n_a == 0:
                continue
            for k in range(n_l):
                # proportional slot inside the replaced region
                fa = j1 + (k * n_a) // n_l
                fb = j1 + ((k + 1) * n_a) // n_l
                fb = max(fb, fa + 1)
                fb = min(fb, j2)
                s = asr[fa]["s"]
                e = asr[fb - 1]["e"]
                res[i1 + k] = (s, e, 0.5)
        # 'delete' (lyric token missing in ASR) and 'insert' handled below
    # fill gaps (deleted lyric tokens) by interpolation between neighbours
    i = 0
    while i < len(res):
        if res[i] is None:
            j = i
            while j < len(res) and res[j] is None:
                j += 1
            left = res[i - 1] if i > 0 else None
            right = res[j] if j < len(res) else None
            if left and right:
                span = right[0] - left[1]
                n = j - i
                for k in range(n):
                    s = left[1] + span * k / n
                    e = left[1] + span * (k + 1) / n
                    res[i + k] = (s, e, 0.3)
            elif left:
                for k in range(j - i):
                    res[i + k] = (left[1], left[1] + 0.25, 0.2)
            elif right:
                for k in range(j - i):
                    res[i + k] = (max(0.0, right[0] - 0.25), right[0], 0.2)
            i = j
        else:
            i += 1
    return res


def find_swears(text, asr_words, soft=False):
    """-> [{'word','severity','start','end','conf'}]"""
    lyr = lyr_tokens(text)
    times = align(lyr, asr_words)
    occ = []
    for (raw, n), t in zip(lyr, times):
        sev = profanity.classify(raw)
        if sev is None or (sev == "soft" and not soft):
            continue
        if t is None:
            continue
        occ.append({"word": raw, "severity": sev,
                    "start": round(t[0], 3), "end": round(t[1], 3),
                    "conf": t[2]})
    # merge neighbours (same swear repeated / multi-word)
    merged = []
    for o in occ:
        if merged and o["start"] - merged[-1]["end"] < 0.12:
            merged[-1]["end"] = max(merged[-1]["end"], o["end"])
            merged[-1]["word"] += " " + o["word"]
        else:
            merged.append(dict(o))
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lyrics", required=True)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--soft", action="store_true")
    args = ap.parse_args()
    text = open(args.lyrics, encoding="utf-8").read()
    words = json.load(open(args.asr, encoding="utf-8"))["words"]
    occ = find_swears(text, words, args.soft)
    for o in occ:
        print(f"{o['start']:7.2f} - {o['end']:7.2f}  {o['word']:24s} {o['severity']} conf={o['conf']}")
    print(f"total {len(occ)}")


if __name__ == "__main__":
    main()
