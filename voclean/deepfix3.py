"""Deep fix v3: take the cuts that already exist in the clean file, and repair
them instead of rebuilding from the report.

  * every existing cut shorter than 1.2 s is kept untouched;
  * every cut longer than that is re-listened on the isolated vocal: if the
    swear word really sounds inside, the cut is narrowed to it, otherwise the
    line is given back;
  * candidates from the mix-level audit (audit.py) are checked the same way and
    cut only when the vocal really contains the word;
  * user fixes in overrides.json are never touched ("add") and never cut over
    ("keep").

  python -m voclean deepfix "Новая волна" ["8 миля" ...]
"""
import csv
import json
import os
import shutil
import sys
import time

import soundfile as sf

from . import asr as ASR
from . import clean_track as CT
from . import fa as FA
from . import linespot as LS
from . import paths
from . import profanity as PF

ROOT = paths.MUSIC
WORK = paths.WORK
TMP = os.path.join(WORK, "tmp", "deepfix")
REPORT = os.path.join(ROOT, "_clean_report.csv")
OVR_PATH = os.path.join(WORK, "overrides.json")
AUDIT = os.path.join(ROOT, "_audit_asr.json")
STRUCT = os.path.join(ROOT, "_verify_structure.json")
WIDE_MIN = 1.2
AUDIT_P = 0.25
CTC_MARGIN = 8.0
ASR_MODEL = "base"
EXTS = (".mp3", ".wav", ".flac", ".m4a", ".aiff", ".aif", ".opus", ".ogg")

OVR = json.load(open(OVR_PATH, encoding="utf-8")) if os.path.exists(OVR_PATH) else {}


def load_json(path, default):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return default


def structure_regions(clean_name):
    for r in load_json(STRUCT, []):
        if r.get("file") == clean_name:
            return [[float(a), float(b)] for a, b in r.get("reg", [])]
    return []


def report_rows(filename):
    rows = list(csv.DictReader(open(REPORT, encoding="utf-8-sig")))
    out = []
    for r in rows:
        if r.get("file") != filename:
            continue
        try:
            a, b = float(r["cut_from"]), float(r["cut_to"])
        except (TypeError, ValueError):
            continue
        out.append({"a": a, "b": b, "word": r.get("word", ""),
                    "status": r.get("status", "")})
    return out


def audit_misses(filename):
    for r in load_json(AUDIT, []):
        if r["file"] == filename:
            return [m for m in r.get("misses", [])
                    if m.get("p", 0) >= AUDIT_P and m.get("exposed", 0) >= 0.05]
    return []


def hits(a, b, regs):
    return any(a < y and b > x for x, y in regs)


def _key(word):
    """first three letters of a swear word: суки/суку/сука -> сук"""
    import re as _re
    return _re.sub(r"[^а-яa-z]", "", PF.normalise(word))[:3]


def lyrics_text(stem):
    rows = list(csv.DictReader(open(REPORT, encoding="utf-8-sig")))
    for r in rows:
        if r.get("file") == stem and r.get("artist"):
            try:
                from . import lyrics as LY
                p = os.path.join(LY.CACHE, LY._slug(r["artist"], r["title"]))
                if os.path.exists(p):
                    return open(p, encoding="utf-8").read()
            except Exception:
                return ""
            return ""
    return ""


_LK = {}


def lyric_keys(stem):
    """which swear words the printed lyrics of this track contain"""
    if stem not in _LK:
        txt = lyrics_text(stem)
        _LK[stem] = {_key(w) for w, _sev in PF.find(txt, soft=True)} if txt else set()
    return _LK[stem]


def group(segs, gap=0.3):
    segs = sorted(segs, key=lambda s: s[0])
    out = []
    for a, b, pay in segs:
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
            out[-1][2].extend(pay)
        else:
            out.append([a, b, list(pay)])
    return out


def ctc_make(voc_p):
    try:
        fe, tok, model, vocab = FA.load("cuda")
        audio = FA.load16k(voc_p)
        logp, _ = FA._emissions(audio, fe, model, "cuda")
        fps = logp.shape[0] / (len(audio) / 16000)
        return {"logp": logp, "vocab": vocab, "fps": fps, "dur": len(audio) / 16000,
                "cache": {}}
    except Exception as e:
        print("   ctc unavailable:", type(e).__name__, str(e)[:80], flush=True)
        return None


def ctc_score(ctx, word, a, b, hop=0.1):
    if not ctx:
        return None, None
    ids = FA._char_ids(PF.normalise(word), ctx["vocab"], 0)
    if not ids:
        return None, None
    a, b = max(0.0, a), min(ctx["dur"], b)
    if b - a < 0.3:
        return None, None
    return LS.scan(ctx["logp"], ids, a, b,
                   win_s=min(1.0, max(0.45, b - a)), hop_s=hop, fps=ctx["fps"])


def ctc_global(ctx, word):
    key = PF.normalise(word)
    if key not in ctx["cache"]:
        ctx["cache"][key] = ctc_score(ctx, word, 0.0, ctx["dur"], hop=0.2)[0]
    return ctx["cache"][key]


def ctc_peaks(ctx, word, a, b, k=6, sep=0.55, hop=0.08):
    """up to k distinct best matches of the word inside [a,b] (best-first split)"""
    out, stack = [], [[max(0.0, a), min(ctx["dur"], b)]]
    while stack and len(out) < k:
        best = None
        for i, (x, y) in enumerate(stack):
            sc, ctr = ctc_score(ctx, word, x, y, hop=hop)
            if sc is not None and ctr is not None and (best is None or sc > best[0]):
                best = (sc, ctr, i)
        if best is None:
            break
        sc, ctr, i = best
        stack.pop(i)
        out.append((sc, ctr))
        if ctr - sep > a:
            stack.append([a, ctr - sep])
        if ctr + sep < b:
            stack.append([ctr + sep, b])
    return out


def swears_in(voc_p, a, b, dur):
    a, b = max(0.0, a), min(dur, b)
    if b - a < 0.2:
        return [], ""
    x = ASR.load16k(voc_p, a, b)
    words = ASR.transcribe(x, model=ASR_MODEL, device="cpu", compute_type="int8",
                           beam=1, vad=False)
    found, txt = [], []
    for w in words:
        txt.append(w["w"])
        if (PF.classify(w["w"]) or PF.fuzzy(w["w"])) and w.get("p", 0) >= 0.30:
            found.append({"word": w["w"], "a": round(a + w["s"], 3),
                          "b": round(a + w["e"], 3), "p": w["p"]})
    return found, " ".join(txt)


def deepfix(clean_path, src, dry=False):
    os.makedirs(TMP, exist_ok=True)
    clean_name = os.path.basename(clean_path)
    stem = os.path.basename(src)

    regs = structure_regions(clean_name)
    amiss = audit_misses(clean_name)
    if not regs and not amiss:
        return {"file": stem, "skipped": "no structure info"}

    ov = OVR.get(stem, {})
    keep = [(float(a), float(b)) for a, b in ov.get("keep", [])]
    user = [(float(a), float(b)) for a, b, _ in ov.get("add", [])]

    windows = [[a, b] for a, b in regs if (b - a) < WIDE_MIN and not hits(a, b, keep)]
    replace_all = bool(ov.get("replace_all"))
    # replace_all: every cut this track already has stays, without re-listening
    wide = [] if replace_all else [[a, b] for a, b in regs
                                   if (b - a) >= WIDE_MIN and not hits(a, b, keep)]
    # spots you confirmed by hand are always cut, even if the cut that holds
    # them is long enough to be re-examined
    windows += [[a, b] for a, b in user if not hits(a, b, keep)]

    # words to look for inside each wide cut
    rrows = report_rows(stem)
    segs = []
    lk = lyric_keys(stem)
    for a, b in wide:
        words = [r["word"] for r in rrows if r["a"] < b and r["b"] > a]
        words += [m["word"] for m in amiss if a <= m["a"] <= b]
        segs.append([a - 0.3, b + 0.3, [{"kind": "wide", "words": " ".join(words),
                                        "span": [a, b], "exp": 0.0, "lyric": True}]])
    for m in amiss:
        # a word that is only partly covered is the classic "cut too late"
        # case: its beginning is still audible, so it has to be re-checked
        cov = sum(max(0.0, min(m["b"], y) - max(m["a"], x)) for x, y in regs)
        exp = (m["b"] - m["a"]) - cov
        if exp < 0.15:
            continue
        # a cut that simply started too late always has its own cut right
        # behind the word; without that anchor the hit is probably a ghost
        edges = [abs(m["a"] - x) for x, _y in regs] + [abs(m["a"] - y) for _x, y in regs]
        near = bool(edges) and min(edges) <= 1.0
        segs.append([m["a"] - 0.9, m["b"] + 0.9,
                     [{"kind": "cand", "words": m["word"], "span": [m["a"], m["b"]],
                       "exp": exp, "near": near,
                       "lyric": _key(m["word"]) in lk}]])
    groups = group(segs)
    # a spot confirmed by hand that no existing cut covers must still be
    # written, even when there is nothing left to re-listen to
    fresh = [[a, b] for a, b in user
             if not any(a >= x - 0.01 and b <= y + 0.01 for x, y in regs)]
    if not groups and not fresh:
        return {"file": stem, "skipped": "no suspicious spots"}

    # separate only when there is something to re-listen to
    wav = os.path.join(TMP, "src.wav")
    CT.decode(src, wav)
    voc_p, inst_p = CT.separate(wav, os.path.join(TMP, "stems"))
    mix, _ = sf.read(wav, always_2d=True, dtype="float64")
    voc, _ = sf.read(voc_p, always_2d=True, dtype="float64")
    inst, _ = sf.read(inst_p, always_2d=True, dtype="float64")
    n = min(len(mix), len(voc), len(inst))
    mix, voc, inst = mix[:n], voc[:n], inst[:n]
    dur = n / CT.SR
    voc_mono = voc.mean(axis=1)

    ctc = ctc_make(voc_p) if groups else None
    fixes, restored, glog = [], [], []
    for a, b, payload in groups:
        if any(a < y and b > x for x, y in user):
            continue
        found, txt = swears_in(voc_p, a, b, dur)
        picked = [(f["a"], f["b"], f["word"], "asr") for f in found]

        tokens = set()
        for it in payload:
            for t in it["words"].replace("+", " ").split():
                if PF.classify(t) or PF.fuzzy(t):
                    tokens.add(t)
        notes, ctc_res = [], []
        for tok in tokens:
            sc, ctr = ctc_score(ctc, tok, a, b)
            gsc = ctc_global(ctc, tok) if ctc else None
            if sc is None or gsc is None:
                continue
            notes.append(f"{tok}:{sc:.0f}/{gsc:.0f}")
            ctc_res.append((tok, sc, ctr, gsc))
            if sc >= gsc - CTC_MARGIN and ctr is not None:
                if not any(abs(ctr - p[0]) < 0.7 for p in picked):
                    picked.append((float(ctr) - 0.55, float(ctr) + 0.55, tok + "*", "ctc"))

        wide_spans = [it["span"] for it in payload if it["kind"] == "wide"]

        # Two or more heard swear words spread across one old wide cut = a
        # repeated chant ("танцуй, как тупая сука"), so the whole block stays
        # cut. Long cuts are not trusted this way: they can hide a verse.
        stamps = sorted({round(f["a"], 1) for f in found})
        chant = (bool(wide_spans) and len(stamps) >= 2
                 and stamps[-1] - stamps[0] >= 1.5
                 and (wide_spans[-1][1] - wide_spans[0][0]) <= 10.0)

        def add(pa, pb, pword, how):
            if pb - pa < 0.30:            # whisper sometimes returns a point
                pb = pa + 0.45
            s, e = CT.refine(voc_mono, pa, pb, pad=0.05, search=0.12)
            if any(s < y and e > x for x, y in keep):
                return False
            # extend an existing cut instead of dropping the new one: this is
            # how a cut that started late gets its missing word onset back
            for w in windows:
                if s < w[1] + 0.08 and e > w[0] - 0.08:
                    w[0], w[1] = min(w[0], s), max(w[1], e)
                    fixes.append(f"{how} {pword} merge {s:.1f}-{e:.1f}")
                    return True
            windows.append([s, e])
            fixes.append(f"{how} {pword} {s:.1f}-{e:.1f}")
            return True

        if chant:
            for sa, sb in wide_spans:
                windows.append([sa, sb])
            fixes.append(f"chant-keep {wide_spans[0][0]:.1f}-"
                         f"{wide_spans[-1][1]:.1f} ({len(found)} hits)")
        else:
            for pa, pb, pword, how in picked:
                add(pa, pb, pword, how)
            if not picked:
                # The vocal stem often hides a processed word that the printed
                # lyrics do contain ("суки" heard as "детства"). If the lyrics
                # say the word is here and part of it is still audible, cut
                # that part; the position comes from the original mix.
                fb = 0
                for it in payload:
                    if it["kind"] == "cand" and it["lyric"] and it["near"]:
                        a2, b2 = it["span"]
                        pb = max(b2 + 0.12, a2 + 0.45)
                        if add(a2 - 0.06, pb, it["words"] + "~lyric", "lyric"):
                            fb += 1
                if not fb and wide_spans and ctc_res:
                    # ASR failed but the word may still be there: keep the best
                    # acoustic match instead of giving the whole line back
                    weak = sorted([r for r in ctc_res
                                   if r[2] is not None and r[1] >= r[3] - 12.0],
                                  key=lambda r: -r[1])
                    used = 0
                    for tok, sc, ctr, gsc in weak:
                        if used >= 2:
                            break
                        if add(ctr - 0.6, ctr + 0.6,
                               f"{tok}~(weak {sc:.0f}/{gsc:.0f})", "ctc"):
                            used += 1
                    if not used:
                        for sa, sb in wide_spans:
                            restored.append({"window": [round(sa, 2), round(sb, 2)],
                                             "heard": txt[:140], "ctc": notes})
                        fixes.append(f"restore {wide_spans[0][0]:.1f}-"
                                     f"{wide_spans[-1][1]:.1f} ({txt[:40]!r})")
                elif not fb and wide_spans:
                    for sa, sb in wide_spans:
                        restored.append({"window": [round(sa, 2), round(sb, 2)],
                                         "heard": txt[:140], "ctc": notes})
                    fixes.append(f"restore {wide_spans[0][0]:.1f}-"
                                 f"{wide_spans[-1][1]:.1f} ({txt[:40]!r})")
                elif not fb:
                    skipped = [it["words"] for it in payload
                               if it["kind"] == "cand"
                               and not (it["lyric"] and it["near"])]
                    if skipped:
                        fixes.append("left " + ", ".join(skipped) + " (not heard)")
        glog.append({"a": round(a, 2), "b": round(b, 2), "heard": txt[:170],
                     "tokens": sorted(tokens), "ctc": notes,
                     "picked": [[round(p[0], 2), round(p[1], 2), p[2], p[3]]
                                for p in picked],
                     "wide": wide_spans})

    windows.sort()
    merged = []
    for a, b in windows:
        if merged and a <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    out = CT.render(mix, inst, [(a, b) for a, b in merged])
    tmpout = os.path.join(TMP, "out.flac")
    if dry:
        return {"file": stem, "dry": True,
                "cut_before": round(sum(b - a for a, b in regs), 1),
                "cut_after": round(sum(b - a for a, b in merged), 1),
                "wide_before": len(wide),
                "windows": [[round(a, 2), round(b, 2)] for a, b in merged],
                "restored": restored, "fixes": fixes, "groups": glog}
    CT.to_file(out, tmpout, "flac", CT.probe(clean_path))
    shutil.move(tmpout, clean_path)
    shutil.rmtree(os.path.join(TMP, "stems"), ignore_errors=True)
    return {"file": stem,
            "cut_before": round(sum(b - a for a, b in regs), 1),
            "cut_after": round(sum(b - a for a, b in merged), 1),
            "wide_before": len(wide), "windows": [[round(a, 2), round(b, 2)]
                                                  for a, b in merged],
            "restored": restored, "fixes": fixes}


def main():
    dry = "--dry" in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    files = []
    for fn in sorted(os.listdir(ROOT)):
        if fn.endswith(" (clean).flac") and (not only or any(o.lower() in fn.lower() for o in only)):
            files.append(fn)
    print(f"{len(files)} files", flush=True)
    t0 = time.time()
    rows = []
    for i, fn in enumerate(files, 1):
        stem = fn[: -len(" (clean).flac")]
        src = None
        for f2 in os.listdir(ROOT):
            if os.path.splitext(f2)[0] == stem and os.path.splitext(f2)[1].lower() in EXTS:
                src = os.path.join(ROOT, f2)
                break
        if not src:
            print("NO SOURCE", stem, flush=True)
            continue
        try:
            FA.unload()
            row = deepfix(os.path.join(ROOT, fn), src, dry=dry)
            rows.append(row)
            if "skipped" in row:
                print(f"[{i}/{len(files)}] {stem}: SKIP {row['skipped']}", flush=True)
            else:
                print(f"[{i}/{len(files)}] {stem}: cut {row['cut_before']}s -> "
                      f"{row['cut_after']}s, wide {row['wide_before']}, "
                      f"{len(row['restored'])} restored", flush=True)
                for g in row.get("groups", []):
                    print(f"     group {g['a']}-{g['b']} wide={g['wide']} ctc={g['ctc']} "
                          f"picked={g['picked']}\n        heard: {g['heard']}", flush=True)
                for f in row["fixes"]:
                    print("     " + f, flush=True)
        except Exception as e:
            print(f"[{i}/{len(files)}] FAILED {stem}: {type(e).__name__}: {e}", flush=True)
        with open(os.path.join(ROOT, "_deepfix_report.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        el = time.time() - t0
        print(f"    elapsed {el/60:.0f} min, eta {el/i*(len(files)-i)/60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
